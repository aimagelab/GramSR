/* ---------- Copy buttons (BibTeX + code) ---------- */
(function () {
  function fallbackCopy(text) {
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;top:-1000px;left:0';
    document.body.appendChild(ta);
    ta.select();
    var ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    document.body.removeChild(ta);
    return ok;
  }

  document.querySelectorAll('.copy-btn[data-copy]').forEach(function (btn) {
    var src = document.getElementById(btn.getAttribute('data-copy'));
    if (!src) return;
    btn.addEventListener('click', function () {
      var text = src.textContent;
      var done = function () {
        btn.textContent = 'Copied!';
        btn.classList.add('copied');
        setTimeout(function () { btn.textContent = 'Copy'; btn.classList.remove('copied'); }, 1500);
      };
      var fail = function () {
        btn.textContent = 'Press Ctrl+C';
        setTimeout(function () { btn.textContent = 'Copy'; }, 1800);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(done).catch(function () { fallbackCopy(text) ? done() : fail(); });
      } else {
        fallbackCopy(text) ? done() : fail();
      }
    });
  });
})();

/* ---------- Tabs ---------- */
(function () {
  document.querySelectorAll('[data-tabs]').forEach(function (group) {
    var tabs = group.querySelectorAll('.tab');
    tabs.forEach(function (tab) {
      tab.addEventListener('click', function () {
        tabs.forEach(function (t) {
          t.classList.toggle('active', t === tab);
          var panel = document.getElementById(t.getAttribute('data-target'));
          if (panel) panel.classList.toggle('active', t === tab);
        });
      });
    });
  });
})();

/* ---------- Before / after comparison slider ---------- */
(function () {
  var box = document.getElementById('compare');
  if (!box) return;
  var left = document.getElementById('cmp-left');
  var right = document.getElementById('cmp-right');
  var handle = document.getElementById('cmp-handle');
  var leftLabel = document.getElementById('cmp-left-label');
  var base = 'static/images/compare/';
  var state = { scene: '1', method: 'lr', pos: 50 };

  box.setAttribute('tabindex', '0');
  box.setAttribute('role', 'slider');
  box.setAttribute('aria-label', 'Comparison slider');
  box.setAttribute('aria-valuemin', '0');
  box.setAttribute('aria-valuemax', '100');

  function setPos(p) {
    state.pos = Math.max(0, Math.min(100, p));
    right.style.clipPath = 'inset(0 0 0 ' + state.pos + '%)';
    handle.style.left = state.pos + '%';
    box.setAttribute('aria-valuenow', Math.round(state.pos));
  }

  function render() {
    left.src = base + 's' + state.scene + '_' + state.method + '.jpg';
    right.src = base + 's' + state.scene + '_gramsr.jpg';
  }

  function fromEvent(e) {
    var rect = box.getBoundingClientRect();
    var x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
    setPos((x / rect.width) * 100);
  }

  var dragging = false;
  box.addEventListener('pointerdown', function (e) {
    dragging = true;
    box.setPointerCapture && box.setPointerCapture(e.pointerId);
    fromEvent(e);
  });
  box.addEventListener('pointermove', function (e) { if (dragging) fromEvent(e); });
  ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (ev) {
    box.addEventListener(ev, function () { dragging = false; });
  });
  box.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowLeft') { setPos(state.pos - 5); e.preventDefault(); }
    if (e.key === 'ArrowRight') { setPos(state.pos + 5); e.preventDefault(); }
  });

  document.querySelectorAll('#cmp-scenes .thumb').forEach(function (btn, _, all) {
    btn.addEventListener('click', function () {
      all.forEach(function (b) { b.classList.toggle('active', b === btn); });
      state.scene = btn.getAttribute('data-scene');
      render();
    });
  });

  document.querySelectorAll('#cmp-methods .chip').forEach(function (btn, _, all) {
    btn.addEventListener('click', function () {
      all.forEach(function (b) { b.classList.toggle('active', b === btn); });
      state.method = btn.getAttribute('data-method');
      leftLabel.textContent = btn.getAttribute('data-label');
      render();
    });
  });

  /* preload all tiles so switching is instant */
  ['1', '2', '3'].forEach(function (s) {
    ['lr', 'sinsr', 'osediff', 'pisasr', 'gramsr', 'gt'].forEach(function (m) {
      var img = new Image();
      img.src = base + 's' + s + '_' + m + '.jpg';
    });
  });

  setPos(50);
})();

/* ---------- Scroll reveal ---------- */
(function () {
  var revealEls = document.querySelectorAll('[data-reveal]');
  if (!('IntersectionObserver' in window)) {
    revealEls.forEach(function (el) { el.classList.add('is-visible'); });
    return;
  }
  var observer = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (entry.isIntersecting) {
        entry.target.classList.add('is-visible');
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.08, rootMargin: '0px 0px -40px 0px' });
  revealEls.forEach(function (el) { observer.observe(el); });
})();

/* ---------- Navbar: shadow + active section ---------- */
(function () {
  var nav = document.getElementById('topnav');
  var navLinks = document.querySelectorAll('.nav-link');
  var sections = Array.prototype.map.call(navLinks, function (l) {
    return document.getElementById(l.getAttribute('href').slice(1));
  }).filter(Boolean);

  function updateActive() {
    var y = window.scrollY + 90;
    var current = '';
    sections.forEach(function (sec) { if (sec.offsetTop <= y) current = sec.id; });
    navLinks.forEach(function (link) {
      link.classList.toggle('active', link.getAttribute('href') === '#' + current);
    });
  }

  window.addEventListener('scroll', function () {
    nav.classList.toggle('scrolled', window.scrollY > 10);
    updateActive();
  }, { passive: true });

  updateActive();
})();
