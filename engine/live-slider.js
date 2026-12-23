/* Aperture World Portrait HD — Unified Live Slider Binder (Phase A)
 *
 * Single standard lifecycle for ALL adjustment range sliders:
 *   pointerdown -> enter fast-drag proxy mode + single checkpoint() per gesture
 *   input       -> immediate UI label/fill sync + 1-per-rAF coalesced pipeline render
 *   pointerup / pointercancel / blur / change
 *               -> exit fast-drag + full-res commit + schedule autosave
 *
 * Also stays 100% compatible with programmatic updates (Playwright .fill() / synthetic input events).
 *
 * Exposes globalThis.AWEngine.LiveSlider
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const _handlers = []; // registered { match(el), onStart, onInput, onCommit, stage }
  let _active = false;
  let _activeEl = null;
  let _activeId = '';
  let _rafId = 0;
  let _pendingPaint = false;
  let _pendingEvent = null;
  let _pendingHandler = null;
  let _installed = false;
  let _hooks = {
    enterDrag: () => {},
    exitDrag: () => {},
    paintDrag: () => {},
    paintCommit: () => {},
    onDirtyStage: () => {},
    onCommitDone: () => {}
  };
  let _checkpointedKey = '';

  const _metrics = {
    inputEvents: 0,
    rafRenders: 0,
    commits: 0
  };

  function configure(hooks) {
    if (hooks && typeof hooks === 'object') {
      _hooks = Object.assign(_hooks, hooks);
    }
  }

  function register(spec) {
    if (!spec || typeof spec.match !== 'function' || typeof spec.onInput !== 'function') return;
    _handlers.push(spec);
  }

  function _findHandler(el) {
    if (!el || el.tagName !== 'INPUT' || el.type !== 'range') return null;
    for (let i = _handlers.length - 1; i >= 0; i--) {
      if (_handlers[i].match(el)) return _handlers[i];
    }
    return null;
  }

  function _flushRaf() {
    _rafId = 0;
    const ev = _pendingEvent;
    const h = _pendingHandler;
    const needPaint = _pendingPaint;
    _pendingEvent = null;
    _pendingHandler = null;
    _pendingPaint = false;
    if (h && ev && typeof h.onDeferredInput === 'function') {
      try { h.onDeferredInput(ev, ev.target); } catch (err) { console.warn('LiveSlider deferred error', err); }
    }
    if (needPaint) {
      _metrics.rafRenders++;
      _hooks.paintDrag();
    }
  }

  function _scheduleRaf(ev, handler, needPaint) {
    if (ev && handler) {
      _pendingEvent = ev;
      _pendingHandler = handler;
    }
    if (needPaint) _pendingPaint = true;
    if (!_rafId) {
      _rafId = (typeof requestAnimationFrame === 'function')
        ? requestAnimationFrame(_flushRaf)
        : setTimeout(_flushRaf, 0);
    }
  }

  function _onPointerDown(e) {
    const el = e.target;
    if (!el || el.tagName !== 'INPUT' || el.type !== 'range') return;
    const h = _findHandler(el);
    _active = true;
    _activeEl = el;
    _activeId = el.id || el.dataset?.bind || el.dataset?.adj || '';
    _checkpointedKey = '';
    _hooks.enterDrag(_activeId, el, h);
    if (h && typeof h.onStart === 'function') {
      try { h.onStart(e, el); } catch (err) { console.warn('LiveSlider onStart error', err); }
    }
  }

  function _onInput(e) {
    const el = e.target;
    if (!el || el.tagName !== 'INPUT' || el.type !== 'range') return;
    const h = _findHandler(el);
    if (!h) return;
    _metrics.inputEvents++;
    const sliderKey = el.id || el.dataset?.bind || el.dataset?.adj || 'range';
    let dirtyStage = typeof h.stage === 'function' ? h.stage(el) : (h.stage ?? 2);
    const shouldPaint = h.paint !== false;
    // Run lightweight synchronous value/UI label update immediately
    const res = h.onInput(e, el, {
      isDragging: _active,
      firstInDrag: _active && _checkpointedKey !== sliderKey
    });
    if (_active && _checkpointedKey !== sliderKey) _checkpointedKey = sliderKey;
    if (typeof res === 'number') dirtyStage = res;
    if (res === false) return; // handler opted out of pipeline invalidation/paint

    if (dirtyStage >= 0 && dirtyStage <= 3) {
      _hooks.onDirtyStage(dirtyStage, sliderKey, _active);
    }
    if (shouldPaint) {
      if (_active) {
        _scheduleRaf(e, h, true);
      } else {
        // Programmatic input event (e.g. .fill() / keyboard): render cleanly without waiting for pointerup
        _metrics.rafRenders++;
        _hooks.paintDrag(false);
        if (typeof h.onCommit === 'function') {
          try { h.onCommit(e, el); } catch {}
        }
        _hooks.onCommitDone(sliderKey, el, false);
      }
    }
  }

  function _commitActive(e) {
    if (!_active) return;
    const el = _activeEl;
    const id = _activeId;
    const h = _findHandler(el);
    _active = false;
    _activeEl = null;
    _activeId = '';
    _checkpointedKey = '';

    if (_rafId) {
      if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(_rafId);
      else clearTimeout(_rafId);
      _rafId = 0;
    }
    // Flush any last deferred update before final full-res commit
    if (_pendingHandler && _pendingEvent && typeof _pendingHandler.onDeferredInput === 'function') {
      try { _pendingHandler.onDeferredInput(_pendingEvent, _pendingEvent.target); } catch {}
    }
    _pendingEvent = null;
    _pendingHandler = null;
    _pendingPaint = false;

    _metrics.commits++;
    _hooks.exitDrag(id, el, h);
    if (h && typeof h.onCommit === 'function') {
      try { h.onCommit(e, el); } catch (err) { console.warn('LiveSlider onCommit error', err); }
    }
    _hooks.paintCommit(id, el, h);
    _hooks.onCommitDone(id, el, true);
  }

  function install() {
    if (_installed || typeof document === 'undefined') return;
    _installed = true;
    document.addEventListener('pointerdown', _onPointerDown, true);
    document.addEventListener('input', _onInput, false);
    window.addEventListener('pointerup', _commitActive, true);
    window.addEventListener('pointercancel', _commitActive, true);
    window.addEventListener('blur', _commitActive);
    document.addEventListener('change', e => {
      if (e.target?.tagName === 'INPUT' && e.target.type === 'range') {
        if (_active) _commitActive(e);
        else {
          const h = _findHandler(e.target);
          if (h && typeof h.onCommit === 'function') {
            try { h.onCommit(e, e.target); } catch {}
          }
          _hooks.onCommitDone(e.target.id || e.target.dataset?.bind || '', e.target, false);
        }
      }
    }, true);
  }

  function stats() {
    return Object.assign({ active: _active, activeId: _activeId, handlers: _handlers.length }, _metrics);
  }

  AW.LiveSlider = {
    configure,
    register,
    install,
    isDragging: () => _active,
    activeId: () => _activeId,
    stats
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.LiveSlider;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
