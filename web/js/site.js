// VideoBGRemover — Progressive Marketing & Editorial UI Script
(() => {
  'use strict';

  // 1. Accessible Mobile Navigation Toggle
  const navToggle = document.getElementById('navToggle');
  const primaryNav = document.getElementById('primaryNav');

  if (navToggle && primaryNav) {
    const closeNav = (restoreFocus = false) => {
      primaryNav.classList.remove('is-open');
      navToggle.setAttribute('aria-expanded', 'false');
      if (restoreFocus) navToggle.focus();
    };

    navToggle.addEventListener('click', () => {
      const expanded = navToggle.getAttribute('aria-expanded') === 'true';
      if (expanded) {
        closeNav(false);
      } else {
        primaryNav.classList.add('is-open');
        navToggle.setAttribute('aria-expanded', 'true');
      }
    });

    primaryNav.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => {
        if (window.matchMedia('(max-width: 860px)').matches) {
          closeNav(false);
        }
      });
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && navToggle.getAttribute('aria-expanded') === 'true') {
        closeNav(true);
      }
    });

    document.addEventListener('click', (e) => {
      if (
        navToggle.getAttribute('aria-expanded') === 'true' &&
        !primaryNav.contains(e.target) &&
        !navToggle.contains(e.target)
      ) {
        closeNav(false);
      }
    });

    window.addEventListener('resize', () => {
      if (!window.matchMedia('(max-width: 860px)').matches && primaryNav.classList.contains('is-open')) {
        closeNav(false);
      }
    }, { passive: true });
  }

  // 1b. Responsive Header Active Indicator & Scroll-Spy
  const siteHeader = document.querySelector('.site-header');
  const navList = primaryNav ? primaryNav.querySelector('.nav-list') : null;

  if (navList) {
    const navLinks = Array.from(navList.querySelectorAll('.nav-link'));
    const indicator = document.createElement('span');
    indicator.className = 'nav-indicator';
    indicator.setAttribute('aria-hidden', 'true');
    navList.appendChild(indicator);
    navList.classList.add('has-nav-indicator');

    const getHeaderHeight = () => (siteHeader ? siteHeader.getBoundingClientRect().height : 64);

    const positionIndicator = (activeLink) => {
      if (!activeLink || window.matchMedia('(max-width: 860px)').matches) {
        indicator.classList.remove('is-visible');
        return;
      }
      const listRect = navList.getBoundingClientRect();
      const linkRect = activeLink.getBoundingClientRect();
      if (linkRect.width <= 0 || listRect.width <= 0) return;
      const offsetX = linkRect.left - listRect.left;
      indicator.style.width = `${linkRect.width}px`;
      indicator.style.transform = `translate3d(${offsetX}px, 0, 0)`;
      indicator.classList.add('is-visible');
    };

    const setActiveNavLink = (targetLink, currentMode = 'location') => {
      navLinks.forEach((link) => {
        const active = link === targetLink;
        link.classList.toggle('is-active', active);
        if (active) {
          link.setAttribute('aria-current', currentMode);
        } else {
          link.removeAttribute('aria-current');
        }
      });
      positionIndicator(targetLink);
    };

    const sectionSpecs = [
      { id: 'top', href: '#top', mode: 'page' },
      { id: 'overview', href: '#top', mode: 'page' },
      { id: 'features', href: '#features', mode: 'location' },
      { id: 'examples', href: '#examples', mode: 'location' },
      { id: 'how-it-works', href: '#how-it-works', mode: 'location' },
      { id: 'use-cases', href: '#examples', mode: 'location' },
      { id: 'tutorials', href: 'blog/', mode: 'location' },
      { id: 'why-videobgremover', href: '#about', mode: 'location' },
      { id: 'about', href: '#about', mode: 'location' }
    ];

    const trackedSections = sectionSpecs
      .map((spec) => ({
        el: document.getElementById(spec.id),
        link: navLinks.find((a) => a.getAttribute('href') === spec.href),
        mode: spec.mode
      }))
      .filter((item) => item.el && item.link);

    const hasHomepageScrollSpy =
      trackedSections.some((s) => s.el.id === 'features') &&
      trackedSections.some((s) => s.el.id === 'about');

    if (hasHomepageScrollSpy) {
      let currentActiveLink = null;

      const updateScrollSpy = () => {
        const headerH = getHeaderHeight();
        const triggerY = headerH + Math.min(180, Math.round(window.innerHeight * 0.22));
        const scrollTop = window.scrollY || window.pageYOffset || 0;
        const maxScroll = document.documentElement.scrollHeight - window.innerHeight;

        const ordered = trackedSections
          .map((item) => ({ item, top: item.el.getBoundingClientRect().top }))
          .sort((a, b) => a.top - b.top);

        let chosen = ordered[0].item;

        if (maxScroll > 0 && scrollTop >= maxScroll - 6) {
          chosen = ordered[ordered.length - 1].item;
        } else if (scrollTop > 16) {
          for (const entry of ordered) {
            if (entry.item.el.id === 'top') continue;
            if (entry.top <= triggerY) {
              chosen = entry.item;
            }
          }
        }

        if (chosen && chosen.link !== currentActiveLink) {
          currentActiveLink = chosen.link;
          setActiveNavLink(chosen.link, chosen.mode);
        } else if (chosen) {
          positionIndicator(chosen.link);
        }
      };

      let spyRaf = 0;
      const scheduleScrollSpy = () => {
        if (spyRaf) return;
        spyRaf = window.requestAnimationFrame(() => {
          spyRaf = 0;
          updateScrollSpy();
        });
      };

      window.addEventListener('scroll', scheduleScrollSpy, { passive: true });
      window.addEventListener('resize', scheduleScrollSpy, { passive: true });
      window.addEventListener('hashchange', scheduleScrollSpy);
      if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(scheduleScrollSpy).catch(() => {});
      }
      updateScrollSpy();
    } else {
      const staticActive =
        navLinks.find((a) => a.hasAttribute('aria-current')) || navLinks[0] || null;
      if (staticActive) {
        staticActive.classList.add('is-active');
        positionIndicator(staticActive);
        const syncStatic = () => positionIndicator(staticActive);
        window.addEventListener('resize', syncStatic, { passive: true });
        if (document.fonts && document.fonts.ready) {
          document.fonts.ready.then(syncStatic).catch(() => {});
        }
      }
    }
  }

  // 2. Hero Studio Monitor Mode Switcher
  const heroViewport = document.getElementById('heroViewport');
  const heroTabs = document.querySelectorAll('[data-hero-tab]');

  if (heroViewport && heroTabs.length > 0) {
    heroTabs.forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.getAttribute('data-hero-tab');
        heroViewport.setAttribute('data-hero-mode', mode);
        heroTabs.forEach((tab) => {
          tab.setAttribute('aria-pressed', tab === btn ? 'true' : 'false');
        });
      });
    });
  }

  // 3. Interactive Before / After Comparison Slider & Background Preview Switcher
  const baStage = document.getElementById('baStage');
  const baRange = document.getElementById('baRange');
  const baBgLayer = document.getElementById('baBgLayer');
  const baModeLabel = document.getElementById('baModeLabel');
  const baSplitReadout = document.getElementById('baSplitReadout');
  const bgButtons = document.querySelectorAll('[data-bg-mode]');

  if (baStage && baRange) {
    const updateSplit = (value) => {
      const pct = Math.max(0, Math.min(100, Number(value)));
      baStage.style.setProperty('--split', `${pct}%`);
      baRange.value = String(pct);
      baRange.setAttribute('aria-valuetext', `${Math.round(pct)}% original frame`);
      if (baSplitReadout) {
        baSplitReadout.textContent = `${Math.round(pct)}%`;
      }
    };

    baRange.addEventListener('input', (e) => {
      updateSplit(e.target.value);
    });

    baRange.addEventListener('change', (e) => {
      updateSplit(e.target.value);
    });

    updateSplit(baRange.value || 50);
  }

  if (baBgLayer && bgButtons.length > 0) {
    const modeDescriptions = {
      checker: 'Transparent RGBA · Alpha Checkerboard',
      green: 'Solid Green (#00C864) · Chroma Key Preview',
      slate: 'Studio Slate · Virtual Studio Backdrop',
      blur: 'Soft Blur · Depth-of-Field Background Blur'
    };

    bgButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.getAttribute('data-bg-mode');
        baBgLayer.className = `ba-bg-layer bg-${mode}`;
        bgButtons.forEach((other) => {
          other.setAttribute('aria-pressed', other === btn ? 'true' : 'false');
        });
        if (baModeLabel && modeDescriptions[mode]) {
          baModeLabel.textContent = modeDescriptions[mode];
        }
      });
    });
  }

  // 4. Blog Index Category Filter
  const filterButtons = document.querySelectorAll('[data-filter]');
  const tutorialCards = document.querySelectorAll('[data-category]');
  const filterCount = document.getElementById('filterCount');

  if (filterButtons.length > 0 && tutorialCards.length > 0) {
    filterButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const filter = btn.getAttribute('data-filter');
        let visibleCount = 0;

        filterButtons.forEach((other) => {
          other.setAttribute('aria-pressed', other === btn ? 'true' : 'false');
        });

        tutorialCards.forEach((card) => {
          const cat = card.getAttribute('data-category');
          const matches = filter === 'all' || cat === filter;
          card.classList.toggle('hidden', !matches);
          if (matches) visibleCount += 1;
        });

        if (filterCount) {
          filterCount.textContent =
            visibleCount === 1 ? 'Showing 1 tutorial' : `Showing ${visibleCount} tutorials`;
        }
      });
    });
  }

  // 5. Register Offline App-Shell Service Worker at domain root
  if (
    'serviceWorker' in navigator &&
    (location.protocol === 'https:' ||
      location.hostname === 'localhost' ||
      location.hostname === '127.0.0.1')
  ) {
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  }
})();
