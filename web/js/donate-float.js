// Floating circular mascot button that pops up "donate me?" with a shaky
// animation every 30 seconds across the website and editor.
(() => {
  'use strict';

  const KOFI_URL = 'https://ko-fi.com/mister_viki';
  const POP_INTERVAL_MS = 30000;
  const POP_DURATION_MS = 6000;
  const SHAKE_DURATION_MS = 2300;

  const currentScript = document.currentScript;
  const logoSrc = currentScript && currentScript.src
    ? new URL('../assets/logo.png', currentScript.src).href
    : '/assets/logo.png';

  const init = () => {
    if (!document.body || document.querySelector('.donate-float')) return;

    const root = document.createElement('div');
    root.className = 'donate-float';
    if (document.querySelector('.shell')) {
      root.classList.add('donate-float--app');
    }

    const bubble = document.createElement('a');
    bubble.className = 'donate-float-bubble';
    bubble.href = KOFI_URL;
    bubble.target = '_blank';
    bubble.rel = 'noopener noreferrer';
    bubble.textContent = 'donate me?';

    const btn = document.createElement('a');
    btn.className = 'donate-float-btn';
    btn.href = KOFI_URL;
    btn.target = '_blank';
    btn.rel = 'noopener noreferrer';
    btn.setAttribute('aria-label', 'Support VideoBGRemover on Ko-fi — donate me?');
    btn.title = 'Support on Ko-fi';

    const img = document.createElement('img');
    img.src = logoSrc;
    img.alt = '';
    img.width = 40;
    img.height = 40;
    btn.appendChild(img);

    root.appendChild(bubble);
    root.appendChild(btn);
    document.body.appendChild(root);

    let hideTimer = 0;
    let shakeTimer = 0;
    let interacting = false;

    const clearTimers = () => {
      if (hideTimer) {
        window.clearTimeout(hideTimer);
        hideTimer = 0;
      }
      if (shakeTimer) {
        window.clearTimeout(shakeTimer);
        shakeTimer = 0;
      }
    };

    const scheduleHide = () => {
      if (hideTimer) window.clearTimeout(hideTimer);
      hideTimer = window.setTimeout(() => {
        if (!interacting) {
          root.classList.remove('is-popped');
        }
        hideTimer = 0;
      }, POP_DURATION_MS);
    };

    const triggerPopup = () => {
      if (document.hidden) return;
      clearTimers();
      root.classList.remove('is-shaking');
      void root.offsetWidth;
      root.classList.add('is-popped', 'is-shaking');

      shakeTimer = window.setTimeout(() => {
        root.classList.remove('is-shaking');
        shakeTimer = 0;
      }, SHAKE_DURATION_MS);

      scheduleHide();
    };

    root.addEventListener('mouseenter', () => {
      interacting = true;
      if (hideTimer) {
        window.clearTimeout(hideTimer);
        hideTimer = 0;
      }
    });

    root.addEventListener('mouseleave', () => {
      interacting = false;
      if (root.classList.contains('is-popped')) {
        scheduleHide();
      }
    });

    root.addEventListener('focusin', () => {
      interacting = true;
      if (hideTimer) {
        window.clearTimeout(hideTimer);
        hideTimer = 0;
      }
    });

    root.addEventListener('focusout', (e) => {
      if (!root.contains(e.relatedTarget)) {
        interacting = false;
        if (root.classList.contains('is-popped')) {
          scheduleHide();
        }
      }
    });

    window.setInterval(triggerPopup, POP_INTERVAL_MS);
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
