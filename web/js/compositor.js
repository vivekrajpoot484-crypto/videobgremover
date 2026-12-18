// compositor.js
// Composites RVM foreground (fgr) and alpha (pha) predictions with the chosen
// background mode: transparent, solid color, custom image, custom video, blur,
// or original background restoration. Uses channel-last [1, H, W, C] float32
// tensors in range 0..1 matching the official RVM TF.js output contract.

function getTf() {
  if (!window.tf) {
    throw new Error('TensorFlow.js runtime did not load.');
  }
  return window.tf;
}

export class Compositor {
  constructor() {
    this.fgCanvas = document.createElement('canvas');
    this.fgCtx = this.fgCanvas.getContext('2d');
    this.blurCanvas = document.createElement('canvas');
    this.blurCtx = this.blurCanvas.getContext('2d');
    this.lastAlpha = null; // Uint8Array [width * height], 0..255 for latest frame
    this.lastOpaqueRgba = null; // Uint8ClampedArray [width * height * 4] unpremultiplied fgr with A=255
    this.lastWidth = 0;
    this.lastHeight = 0;
    this.lastOpaqueRendered = false;

    this._glRes = null; // Lazily compiled WebGL2 shader/FBO resources bound to TF.js GL context
    this._rgbaReadBuf = null;
    this._rgbaClampedBuf = null;
    this._opaqueBuf = null;
    this._alphaBuf = null;
    this._imgData = null;
    this._imgDataW = 0;
    this._imgDataH = 0;
  }

  _ensureReadbackBuffers(width, height) {
    const pixelCount = width * height;
    const rgbaLen = pixelCount * 4;
    if (!this._rgbaReadBuf || this._rgbaReadBuf.length !== rgbaLen) {
      this._rgbaReadBuf = new Uint8Array(rgbaLen);
      this._rgbaClampedBuf = new Uint8ClampedArray(rgbaLen);
      this._opaqueBuf = new Uint8ClampedArray(rgbaLen);
      this._alphaBuf = new Uint8Array(pixelCount);
      this._imgData = null;
    }
    if (!this._imgData || this._imgDataW !== width || this._imgDataH !== height) {
      this._imgData = new ImageData(this._rgbaClampedBuf, width, height);
      this._imgDataW = width;
      this._imgDataH = height;
    }
  }

  _ensureGlResources(gl) {
    if (this._glRes && this._glRes.gl === gl && !gl.isContextLost()) {
      return this._glRes;
    }
    const vsSrc = `#version 300 es
      in vec2 aPos;
      uniform int uFlipY;
      out vec2 vUv;
      void main() {
        float y = uFlipY == 1 ? (aPos.y * 0.5 + 0.5) : (0.5 - aPos.y * 0.5);
        vUv = vec2(aPos.x * 0.5 + 0.5, y);
        gl_Position = vec4(aPos, 0.0, 1.0);
      }`;
    const fsSrc = `#version 300 es
      precision highp float;
      uniform sampler2D uRgba;
      uniform sampler2D uBg;
      uniform int uMode; // 0 = blend over uBg -> opaque, 1 = opaqueBlack, 2 = straight RGBA (FBO)
      in vec2 vUv;
      out vec4 outColor;
      void main() {
        vec4 px = clamp(texture(uRgba, vUv), 0.0, 1.0);
        if (uMode == 1) {
          outColor = vec4(px.rgb * px.a, 1.0);
        } else if (uMode == 2) {
          outColor = px;
        } else {
          vec3 bg = texture(uBg, vUv).rgb;
          outColor = vec4(mix(bg, px.rgb, px.a), 1.0);
        }
      }`;

    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const msg = gl.getShaderInfoLog(sh) || 'WebGL2 shader compile error';
        gl.deleteShader(sh);
        throw new Error(msg);
      }
      return sh;
    };

    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const msg = gl.getProgramInfoLog(prog) || 'WebGL2 program link error';
      gl.deleteProgram(prog);
      throw new Error(msg);
    }

    const prevVao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
    const prevBuf = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPosLoc = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(aPosLoc);
    gl.vertexAttribPointer(aPosLoc, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(prevVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, prevBuf);

    const fbo = gl.createFramebuffer();
    const fboTex = gl.createTexture();
    const bgTex = gl.createTexture();
    const prevAct = gl.getParameter(gl.ACTIVE_TEXTURE);
    const prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.bindTexture(gl.TEXTURE_2D, fboTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, bgTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, prevTex);
    gl.activeTexture(prevAct);

    this._glRes = {
      gl,
      prog,
      vao,
      vbo,
      fbo,
      fboTex,
      bgTex,
      fboW: 0,
      fboH: 0,
      uRgba: gl.getUniformLocation(prog, 'uRgba'),
      uBg: gl.getUniformLocation(prog, 'uBg'),
      uMode: gl.getUniformLocation(prog, 'uMode'),
      uFlipY: gl.getUniformLocation(prog, 'uFlipY')
    };
    return this._glRes;
  }

  _tryWebglComposite(tf, { fgr, pha, bgType, bgColor, bgBlur, bgImage, bgVideo, sourceFrame, dstCtx, width, height, cacheMatte, opaqueBlack }) {
    if (tf.getBackend() !== 'webgl') return false;
    const gl = tf.backend()?.gpgpu?.gl;
    if (!gl || typeof WebGL2RenderingContext === 'undefined' || !(gl instanceof WebGL2RenderingContext) || gl.isContextLost()) {
      return false;
    }

    const res = this._ensureGlResources(gl);

    const prevFb = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevProg = gl.getParameter(gl.CURRENT_PROGRAM);
    const prevVao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);
    const prevVp = gl.getParameter(gl.VIEWPORT);
    const prevAct = gl.getParameter(gl.ACTIVE_TEXTURE);
    gl.activeTexture(gl.TEXTURE0);
    const prevTex0 = gl.getParameter(gl.TEXTURE_BINDING_2D);
    gl.activeTexture(gl.TEXTURE1);
    const prevTex1 = gl.getParameter(gl.TEXTURE_BINDING_2D);
    const prevScissor = gl.isEnabled(gl.SCISSOR_TEST);
    const prevBlend = gl.isEnabled(gl.BLEND);
    const prevCull = gl.isEnabled(gl.CULL_FACE);
    const prevDepth = gl.isEnabled(gl.DEPTH_TEST);
    const prevStencil = gl.isEnabled(gl.STENCIL_TEST);
    const prevMask = gl.getParameter(gl.COLOR_WRITEMASK);
    const prevFlipY = gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL);
    const prevPremult = gl.getParameter(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL);

    // Pack [H, W, 4] so dataToGPU({ customTexShape: [H, W] }) places one (R, G, B, A) pixel per texel.
    const rgbaData = tf.tidy(() =>
      tf.concat([fgr.squeeze([0]), pha.squeeze([0])], -1).dataToGPU({ customTexShape: [height, width] })
    );

    try {
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.STENCIL_TEST);
      gl.colorMask(true, true, true, true);
      gl.useProgram(res.prog);
      gl.bindVertexArray(res.vao);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, rgbaData.texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.uniform1i(res.uRgba, 0);

      // Transparent non-opaque output (PNG sequence / preview) requires alpha preserved via RGBA8 FBO readback.
      const needsCpuMatte = cacheMatte || (bgType === 'transparent' && !opaqueBlack);
      if (needsCpuMatte) {
        this._ensureReadbackBuffers(width, height);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, res.fboTex);
        if (res.fboW !== width || res.fboH !== height) {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
          res.fboW = width;
          res.fboH = height;
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, res.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, res.fboTex, 0);
        gl.viewport(0, 0, width, height);
        gl.uniform1i(res.uFlipY, 1);
        gl.uniform1i(res.uMode, 2); // straight RGBA8 for readback
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, this._rgbaReadBuf);

        const raw = this._rgbaReadBuf;
        const rgbaBytes = this._rgbaClampedBuf;
        const opaqueBytes = this._opaqueBuf;
        const alphaBytes = this._alphaBuf;
        const pixelCount = width * height;
        for (let i = 0; i < pixelCount; i++) {
          const j = i * 4;
          const r = raw[j];
          const g = raw[j + 1];
          const b = raw[j + 2];
          const a = raw[j + 3];
          rgbaBytes[j] = r;
          rgbaBytes[j + 1] = g;
          rgbaBytes[j + 2] = b;
          rgbaBytes[j + 3] = a;
          opaqueBytes[j] = r;
          opaqueBytes[j + 1] = g;
          opaqueBytes[j + 2] = b;
          opaqueBytes[j + 3] = 255;
          alphaBytes[i] = a;
        }
        if (this.fgCanvas.width !== width || this.fgCanvas.height !== height) {
          this.fgCanvas.width = width;
          this.fgCanvas.height = height;
        }
        this.fgCtx.putImageData(this._imgData, 0, 0);
        this.lastAlpha = alphaBytes;
        this.lastOpaqueRgba = opaqueBytes;
        this.lastWidth = width;
        this.lastHeight = height;
        this.lastOpaqueRendered = false;
        this.renderFromCache({ bgType, bgColor, bgBlur, bgImage, bgVideo, sourceFrame, dstCtx, width, height });
        return true;
      }

      if (bgType === 'original' && sourceFrame) {
        dstCtx.save();
        dstCtx.clearRect(0, 0, width, height);
        dstCtx.drawImage(sourceFrame, 0, 0, width, height);
        dstCtx.restore();
        this.lastOpaqueRendered = true;
        return true;
      }

      // GPU-only opaque compositing onto TF.js gl.canvas (zero CPU readback).
      if (gl.canvas.width !== width || gl.canvas.height !== height) {
        gl.canvas.width = width;
        gl.canvas.height = height;
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, width, height);
      gl.uniform1i(res.uFlipY, 0);

      if (bgType === 'transparent') {
        gl.uniform1i(res.uMode, 1); // premult over opaque black
      } else {
        dstCtx.save();
        dstCtx.clearRect(0, 0, width, height);
        this.renderBackgroundOnly({ bgType, bgColor, bgBlur, bgImage, bgVideo, sourceFrame, dstCtx, width, height });
        dstCtx.restore();
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, res.bgTex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, dstCtx.canvas);
        gl.uniform1i(res.uBg, 1);
        gl.uniform1i(res.uMode, 0); // mix(bg, fg, alpha)
      }

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      dstCtx.save();
      dstCtx.drawImage(gl.canvas, 0, 0, width, height);
      dstCtx.restore();
      this.lastOpaqueRendered = true;
      return true;
    } finally {
      rgbaData.tensorRef.dispose();
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFb);
      gl.useProgram(prevProg);
      gl.bindVertexArray(prevVao);
      gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, prevTex0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, prevTex1);
      gl.activeTexture(prevAct);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, prevFlipY);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, prevPremult);
      if (prevScissor) gl.enable(gl.SCISSOR_TEST);
      if (prevBlend) gl.enable(gl.BLEND);
      if (prevCull) gl.enable(gl.CULL_FACE);
      if (prevDepth) gl.enable(gl.DEPTH_TEST);
      if (prevStencil) gl.enable(gl.STENCIL_TEST);
      gl.colorMask(prevMask[0], prevMask[1], prevMask[2], prevMask[3]);
    }
  }

  // Extract [1, H, W, 3] fgr and [1, H, W, 1] pha into fgCanvas + lastAlpha bytes.
  async updateForeground(fgr, pha, width, height) {
    const tf = getTf();
    if (this.fgCanvas.width !== width || this.fgCanvas.height !== height) {
      this.fgCanvas.width = width;
      this.fgCanvas.height = height;
    }

    const rgbaTensor = tf.tidy(() => {
      const rgb = fgr.squeeze([0]).mul(255).clipByValue(0, 255).cast('int32');
      const a = pha.squeeze([0]).mul(255).clipByValue(0, 255).cast('int32');
      return tf.concat([rgb, a], -1);
    });

    let raw;
    try {
      raw = await rgbaTensor.data();
    } finally {
      rgbaTensor.dispose();
    }

    this._ensureReadbackBuffers(width, height);
    const rgbaBytes = this._rgbaClampedBuf;
    const opaqueBytes = this._opaqueBuf;
    const alphaBytes = this._alphaBuf;
    const pixelCount = width * height;

    for (let i = 0; i < pixelCount; i++) {
      const j = i * 4;
      const r = raw[j];
      const g = raw[j + 1];
      const b = raw[j + 2];
      const a = raw[j + 3];
      rgbaBytes[j] = r;
      rgbaBytes[j + 1] = g;
      rgbaBytes[j + 2] = b;
      rgbaBytes[j + 3] = a;
      opaqueBytes[j] = r;
      opaqueBytes[j + 1] = g;
      opaqueBytes[j + 2] = b;
      opaqueBytes[j + 3] = 255;
      alphaBytes[i] = a;
    }

    this.fgCtx.putImageData(this._imgData, 0, 0);
    this.lastAlpha = alphaBytes;
    this.lastOpaqueRgba = opaqueBytes;
    this.lastWidth = width;
    this.lastHeight = height;
  }

  async composite({
    fgr, pha, bgType, bgColor, bgBlur = 20, bgImage, bgVideo, sourceFrame, dstCtx, width, height,
    cacheMatte = true, opaqueBlack = false
  }) {
    const tf = getTf();
    if (this._tryWebglComposite(tf, {
      fgr, pha, bgType, bgColor, bgBlur, bgImage, bgVideo, sourceFrame, dstCtx, width, height,
      cacheMatte, opaqueBlack
    })) {
      return;
    }

    this.lastOpaqueRendered = false;
    await this.updateForeground(fgr, pha, width, height);
    this.renderFromCache({
      bgType, bgColor, bgBlur, bgImage, bgVideo, sourceFrame, dstCtx, width, height
    });
  }

  renderBackgroundOnly({ bgType, bgColor, bgBlur = 20, bgImage, bgVideo, sourceFrame, dstCtx, width, height }) {
    if (bgType === 'solid') {
      dstCtx.fillStyle = bgColor || '#00ff88';
      dstCtx.fillRect(0, 0, width, height);
    } else if (bgType === 'image' && bgImage && (bgImage.complete || bgImage.naturalWidth > 0)) {
      this.drawCover(dstCtx, bgImage, width, height);
    } else if (bgType === 'video' && bgVideo && bgVideo.readyState >= 2) {
      this.drawCover(dstCtx, bgVideo, width, height);
    } else if (bgType === 'blur' && sourceFrame) {
      const radius = Math.max(2, Number(bgBlur) || 20);
      if (this.blurCanvas.width !== width || this.blurCanvas.height !== height) {
        this.blurCanvas.width = width;
        this.blurCanvas.height = height;
      }
      // Base unblurred fill prevents transparent edge halos when CSS blur samples outside bounds.
      dstCtx.drawImage(sourceFrame, 0, 0, width, height);
      this.blurCtx.save();
      this.blurCtx.clearRect(0, 0, width, height);
      this.blurCtx.filter = `blur(${radius}px)`;
      this.blurCtx.drawImage(sourceFrame, 0, 0, width, height);
      this.blurCtx.restore();
      dstCtx.drawImage(this.blurCanvas, 0, 0, width, height);
    }
  }

  // Re-render using the latest frame's foreground matte + source frame (instant UI update).
  renderFromCache({
    bgType, bgColor, bgBlur = 20, bgImage, bgVideo, sourceFrame, dstCtx, width, height
  }) {
    if (this.lastWidth !== width || this.lastHeight !== height || !this.lastAlpha) {
      return false;
    }

    dstCtx.save();
    dstCtx.clearRect(0, 0, width, height);

    if (bgType === 'original' && sourceFrame) {
      dstCtx.drawImage(sourceFrame, 0, 0, width, height);
      dstCtx.restore();
      return true;
    }

    this.renderBackgroundOnly({ bgType, bgColor, bgBlur, bgImage, bgVideo, sourceFrame, dstCtx, width, height });

    // Draw unpremultiplied foreground matte over the background (Porter-Duff source-over).
    dstCtx.drawImage(this.fgCanvas, 0, 0, width, height);
    dstCtx.restore();
    return true;
  }

  drawCover(ctx, media, width, height) {
    const mw = media.videoWidth || media.naturalWidth || media.width;
    const mh = media.videoHeight || media.naturalHeight || media.height;
    if (!mw || !mh) return;
    const scale = Math.max(width / mw, height / mh);
    const dw = mw * scale;
    const dh = mh * scale;
    ctx.drawImage(media, (width - dw) / 2, (height - dh) / 2, dw, dh);
  }
}
