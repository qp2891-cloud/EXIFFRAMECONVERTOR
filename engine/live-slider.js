/* Aperture World Portrait HD — Unified Live Slider Binder (Phase A + Mobile Touch Guard)
 *
 * Single standard lifecycle for ALL adjustment range sliders:
 *   pointerdown -> enter fast-drag proxy mode + single checkpoint() per gesture
 *   input       -> immediate UI label/fill sync + 1-per-rAF coalesced pipeline render
 *   pointerup / pointercancel / blur / change
 *               -> exit fast-drag + full-res commit + schedule autosave
 *
 * Mobile Touch Scroll-vs-Drag Guard (pointerType === 'touch' & TouchEvent-only):
 *   - Never jumps to tap position on pointerdown/touchstart (preserves startValue).
 *   - First 8px movement intent gate:
 *       |dx| >= 8 && |dx| > |dy| * 1.15 -> horizontal slider drag (smooth delta from startValue)
 *       |dy| >= 8 && |dy| > |dx| * 1.1  -> vertical scroll (restores startValue, zero render/history)
 *       hypot(dx, dy) >= 10 (fallback)  -> vertical scroll
 *       |dx| < 8 && |dy| < 8 (short tap)-> ignored (double-tap resets to default value)
 *   - Non-touch (mouse/pen/synthetic empty pointerType) and programmatic .fill() stay on the
 *     zero-allocation fast path.
 *
 * Exposes globalThis.AWEngine.LiveSlider
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const TOUCH_DRAG_MIN_DX = 8;
  const TOUCH_DRAG_RATIO = 1.15;
  const TOUCH_SCROLL_MIN_DY = 8;
  const TOUCH_SCROLL_RATIO = 1.1;
  const TOUCH_FALLBACK_MOVE = 10;
  const TAP_MAX_MOVE = 8;
  const TAP_MAX_MS = 300;
  const DBLTAP_MAX_MS = 320;
  const DBLTAP_MAX_DIST = 28;
  const POST_TOUCH_SUPPRESS_MS = 350;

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

  // Touch scroll-vs-drag guard state
  let _touchGuard = null;
  let _suppressedEl = null;
  let _suppressedValue = '';
  let _suppressUntil = 0;
  let _lastTouchTap = null;
  let _lastTouchResetTime = 0;
  let _dispatchingSyntheticInput = false;
  let _dispatchingSyntheticChange = false;
  let _skipLiveSliderChange = false;
  let _touchListenersAttached = false;

  const _metrics = {
    inputEvents: 0,
    rafRenders: 0,
    commits: 0,
    touchBlocked: 0,
    touchDrags: 0,
    touchDoubleTapResets: 0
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

  function _isRangeInput(el) {
    return !!(el && el.tagName === 'INPUT' && el.type === 'range');
  }

  function _findHandler(el) {
    if (!_isRangeInput(el)) return null;
    for (let i = _handlers.length - 1; i >= 0; i--) {
      if (_handlers[i].match(el)) return _handlers[i];
    }
    return null;
  }

  function _getSliderDefaultValue(el) {
    if (el && el.dataset && el.dataset.default !== undefined && el.dataset.default !== '') {
      const d = Number(el.dataset.default);
      if (Number.isFinite(d)) return d;
    }
    const min = Number(!el || el.min === '' ? 0 : el.min);
    const max = Number(!el || el.max === '' ? 100 : el.max);
    return (min < 0 && max > 0) ? 0 : min;
  }

  function _syncTrackVars(el) {
    if (!_isRangeInput(el)) return;
    const min = Number(el.min === '' ? 0 : el.min);
    const max = Number(el.max === '' ? 100 : el.max);
    const val = Number(el.value === '' ? 0 : el.value);
    const span = max - min || 1;
    let pct = ((val - min) / span) * 100;
    if (pct < 0) pct = 0;
    else if (pct > 100) pct = 100;
    el.style.setProperty('--fill', pct + '%');
    if (el.classList && el.classList.contains('bipolar')) {
      let zPct = ((0 - min) / span) * 100;
      if (zPct < 0) zPct = 0;
      else if (zPct > 100) zPct = 100;
      el.style.setProperty('--fill-a', Math.min(zPct, pct) + '%');
      el.style.setProperty('--fill-b', Math.max(zPct, pct) + '%');
    }
  }

  function _quantizeValue(el, raw) {
    const min = Number(el.min === '' ? 0 : el.min);
    const max = Number(el.max === '' ? 100 : el.max);
    let v = raw < min ? min : (raw > max ? max : raw);
    const stepStr = el.step;
    const step = (stepStr && stepStr !== 'any') ? Number(stepStr) : 1;
    if (Number.isFinite(step) && step > 0) {
      const snapped = min + Math.round((v - min) / step) * step;
      const decMatch = String(step).match(/\.(\d+)/);
      const dec = decMatch ? Math.min(6, decMatch[1].length) : 0;
      v = Number(snapped.toFixed(dec));
      if (v < min) v = min;
      else if (v > max) v = max;
    }
    return v;
  }

  function _computeDeltaValue(g, clientX) {
    const rect = g.el.getBoundingClientRect();
    const trackW = Math.max(24, (rect.width || 160) - 18);
    const min = Number(g.el.min === '' ? 0 : g.el.min);
    const max = Number(g.el.max === '' ? 100 : g.el.max);
    const raw = g.startNumeric + ((clientX - g.startX) / trackW) * (max - min);
    return _quantizeValue(g.el, raw);
  }

  function _dispatchSynthetic(el, type, skipLiveChange) {
    if (!el) return;
    if (type === 'input') {
      const prev = _dispatchingSyntheticInput;
      _dispatchingSyntheticInput = true;
      try {
        el.dispatchEvent(new Event('input', { bubbles: true }));
      } finally {
        _dispatchingSyntheticInput = prev;
      }
    } else if (type === 'change') {
      const prevCh = _dispatchingSyntheticChange;
      const prevSkip = _skipLiveSliderChange;
      _dispatchingSyntheticChange = true;
      if (skipLiveChange) _skipLiveSliderChange = true;
      try {
        el.dispatchEvent(new Event('change', { bubbles: true }));
      } finally {
        _dispatchingSyntheticChange = prevCh;
        _skipLiveSliderChange = prevSkip;
      }
    }
  }

  function _applyTouchDragValue(g, clientX) {
    const nextNum = _computeDeltaValue(g, clientX);
    const nextStr = String(nextNum);
    if (nextStr === g.lastAppliedValue && g.el.value === nextStr) return;
    g.lastAppliedValue = nextStr;
    g.el.value = nextStr;
    _syncTrackVars(g.el);
    _dispatchSynthetic(g.el, 'input', false);
  }

  function _detachTouchMoveListener() {
    window.removeEventListener('touchmove', _onTouchMove, true);
  }

  function _detachAllTouchListeners() {
    if (!_touchListenersAttached) return;
    _touchListenersAttached = false;
    window.removeEventListener('pointermove', _onTouchPointerMove, true);
    window.removeEventListener('touchmove', _onTouchMove, true);
    window.removeEventListener('touchend', _onTouchEnd, true);
    window.removeEventListener('touchcancel', _onTouchCancel, true);
  }

  function _attachTouchListeners() {
    if (_touchListenersAttached) return;
    _touchListenersAttached = true;
    window.addEventListener('pointermove', _onTouchPointerMove, true);
    window.addEventListener('touchmove', _onTouchMove, { passive: false, capture: true });
    window.addEventListener('touchend', _onTouchEnd, { passive: false, capture: true });
    window.addEventListener('touchcancel', _onTouchCancel, true);
  }

  function _findTouch(touchList, touchId) {
    if (!touchList || !touchList.length) return null;
    if (touchId === null || touchId === undefined) return touchList[0];
    for (let i = 0; i < touchList.length; i++) {
      if (touchList[i].identifier === touchId) return touchList[i];
    }
    return null;
  }

  function _guardNativeInput(e) {
    if (_dispatchingSyntheticInput) return;
    const el = e.target;
    if (!_isRangeInput(el)) return;
    if (_touchGuard && _touchGuard.el === el) {
      if (el.value !== _touchGuard.lastAppliedValue) {
        el.value = _touchGuard.lastAppliedValue;
        _syncTrackVars(el);
      }
      e.stopImmediatePropagation();
      _metrics.touchBlocked++;
      return;
    }
    if (_suppressedEl === el && performance.now() < _suppressUntil && e.isTrusted) {
      if (el.value !== _suppressedValue) {
        el.value = _suppressedValue;
        _syncTrackVars(el);
      }
      e.stopImmediatePropagation();
      _metrics.touchBlocked++;
    }
  }

  function _guardNativeChange(e) {
    if (_dispatchingSyntheticChange) return;
    const el = e.target;
    if (!_isRangeInput(el)) return;
    if (_touchGuard && _touchGuard.el === el) {
      if (el.value !== _touchGuard.lastAppliedValue) {
        el.value = _touchGuard.lastAppliedValue;
        _syncTrackVars(el);
      }
      e.stopImmediatePropagation();
      _metrics.touchBlocked++;
      return;
    }
    if (_suppressedEl === el && performance.now() < _suppressUntil && e.isTrusted) {
      if (el.value !== _suppressedValue) {
        el.value = _suppressedValue;
        _syncTrackVars(el);
      }
      e.stopImmediatePropagation();
      _metrics.touchBlocked++;
    }
  }

  function _enterActiveDrag(el, e) {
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

  function _startTouchGuard(el, pointerId, touchId, clientX, clientY) {
    const startValue = el.value;
    const parsed = parseFloat(startValue);
    _touchGuard = {
      el,
      pointerId: pointerId === undefined ? null : pointerId,
      touchId: touchId === undefined ? null : touchId,
      startX: clientX,
      startY: clientY,
      lastX: clientX,
      lastY: clientY,
      startTime: performance.now(),
      startValue,
      startNumeric: Number.isFinite(parsed) ? parsed : 0,
      lastAppliedValue: startValue,
      mode: 'pending',
      maxAbsDx: 0,
      maxAbsDy: 0
    };
    _attachTouchListeners();
    if (typeof queueMicrotask === 'function') {
      queueMicrotask(() => {
        if (_touchGuard && _touchGuard.el === el && _touchGuard.mode !== 'drag' && el.value !== _touchGuard.startValue) {
          el.value = _touchGuard.startValue;
          _syncTrackVars(el);
        }
      });
    }
  }

  function _switchGuardToScroll(g) {
    if (!g || g.mode === 'scroll') return;
    g.mode = 'scroll';
    _lastTouchTap = null;
    if (g.el.value !== g.startValue) {
      g.el.value = g.startValue;
      _syncTrackVars(g.el);
    }
    g.lastAppliedValue = g.startValue;
    _detachTouchMoveListener();
  }

  function _processTouchMove(clientX, clientY, rawEv) {
    const g = _touchGuard;
    if (!g) return;
    const dx = clientX - g.startX;
    const dy = clientY - g.startY;
    const adx = Math.abs(dx);
    const ady = Math.abs(dy);
    if (adx > g.maxAbsDx) g.maxAbsDx = adx;
    if (ady > g.maxAbsDy) g.maxAbsDy = ady;
    g.lastX = clientX;
    g.lastY = clientY;

    if (g.mode === 'pending') {
      if (g.el.value !== g.startValue) {
        g.el.value = g.startValue;
        _syncTrackVars(g.el);
      }
      if (adx >= TOUCH_DRAG_MIN_DX && adx > ady * TOUCH_DRAG_RATIO) {
        g.mode = 'drag';
        _metrics.touchDrags++;
        _lastTouchTap = null;
        g.el.classList.add('aw-touch-dragging');
        if (g.pointerId != null) {
          try { g.el.setPointerCapture(g.pointerId); } catch {}
        }
        _enterActiveDrag(g.el, rawEv);
        _applyTouchDragValue(g, clientX);
      } else if ((ady >= TOUCH_SCROLL_MIN_DY && ady > adx * TOUCH_SCROLL_RATIO) || Math.hypot(dx, dy) >= TOUCH_FALLBACK_MOVE) {
        _switchGuardToScroll(g);
      }
    } else if (g.mode === 'drag') {
      _applyTouchDragValue(g, clientX);
    }
  }

  function _onTouchStart(e) {
    const el = e.target;
    if (!_isRangeInput(el)) return;
    if (e.touches && e.touches.length > 1) {
      if (_touchGuard && _touchGuard.mode === 'pending') {
        _switchGuardToScroll(_touchGuard);
      }
      return;
    }
    const t = e.touches && e.touches[0];
    if (!t) return;
    if (_touchGuard && _touchGuard.el === el && _touchGuard.touchId === null) {
      _touchGuard.touchId = t.identifier;
      return;
    }
    if (!_touchGuard) {
      _startTouchGuard(el, null, t.identifier, t.clientX, t.clientY);
    }
  }

  function _onTouchPointerMove(e) {
    const g = _touchGuard;
    if (!g || e.pointerType !== 'touch') return;
    if (g.pointerId !== null && e.pointerId !== g.pointerId) return;
    if (g.pointerId === null) g.pointerId = e.pointerId;
    _processTouchMove(e.clientX, e.clientY, e);
  }

  function _onTouchMove(e) {
    const g = _touchGuard;
    if (!g) return;
    if (e.touches && e.touches.length > 1) {
      if (g.mode === 'pending') _switchGuardToScroll(g);
      return;
    }
    const t = _findTouch(e.touches, g.touchId);
    if (!t) return;
    _processTouchMove(t.clientX, t.clientY, e);
    if (_touchGuard && _touchGuard.mode === 'drag' && e.cancelable) {
      e.preventDefault();
    }
  }

  function _finishTouchGuard(e, isCancel) {
    const g = _touchGuard;
    if (!g) return;
    _touchGuard = null;
    _detachAllTouchListeners();
    g.el.classList.remove('aw-touch-dragging');

    const now = performance.now();
    if (g.mode === 'drag') {
      if (_active) _commitActive(e);
      if (g.el.value !== g.startValue) {
        _dispatchSynthetic(g.el, 'change', true);
      }
      _suppressedEl = g.el;
      _suppressedValue = g.el.value;
      _suppressUntil = now + POST_TOUCH_SUPPRESS_MS;
      return;
    }

    if (g.el.value !== g.startValue) {
      g.el.value = g.startValue;
      _syncTrackVars(g.el);
    }

    if (g.mode === 'pending' && !isCancel) {
      const elapsed = now - g.startTime;
      const isShortTap = g.maxAbsDx < TAP_MAX_MOVE && g.maxAbsDy < TAP_MAX_MOVE && elapsed <= TAP_MAX_MS;
      if (isShortTap) {
        const upX = g.lastX;
        const upY = g.lastY;
        if (
          _lastTouchTap &&
          _lastTouchTap.el === g.el &&
          (now - _lastTouchTap.time) <= DBLTAP_MAX_MS &&
          Math.hypot(upX - _lastTouchTap.x, upY - _lastTouchTap.y) <= DBLTAP_MAX_DIST
        ) {
          _lastTouchTap = null;
          _lastTouchResetTime = now;
          const defVal = _getSliderDefaultValue(g.el);
          if (parseFloat(g.el.value) !== defVal) {
            g.el.value = String(defVal);
            _syncTrackVars(g.el);
            _metrics.touchDoubleTapResets++;
            _dispatchSynthetic(g.el, 'input', false);
            _dispatchSynthetic(g.el, 'change', true);
          }
          _suppressedEl = g.el;
          _suppressedValue = g.el.value;
          _suppressUntil = now + POST_TOUCH_SUPPRESS_MS;
          return;
        }
        _lastTouchTap = { el: g.el, x: upX, y: upY, time: now };
        _suppressedEl = g.el;
        _suppressedValue = g.startValue;
        _suppressUntil = now + POST_TOUCH_SUPPRESS_MS;
        return;
      }
    }

    _lastTouchTap = null;
    if (_active && _activeEl === g.el) {
      _commitActive(e);
    }
    _suppressedEl = g.el;
    _suppressedValue = g.startValue;
    _suppressUntil = now + POST_TOUCH_SUPPRESS_MS;
  }

  function _onTouchEnd(e) {
    const g = _touchGuard;
    if (!g) return;
    const t = _findTouch(e.changedTouches, g.touchId);
    if (!t && e.target !== g.el) return;
    if (t) {
      g.lastX = t.clientX;
      g.lastY = t.clientY;
    }
    if (e.target === g.el && e.cancelable) {
      e.preventDefault();
    }
    _finishTouchGuard(e, false);
  }

  function _onTouchCancel(e) {
    const g = _touchGuard;
    if (!g) return;
    if (g.touchId !== null && !_findTouch(e.changedTouches, g.touchId) && e.target !== g.el) return;
    _finishTouchGuard(e, true);
  }

  function _onPointerUpGlobal(e) {
    if (_touchGuard && e.pointerType === 'touch') {
      if (_touchGuard.pointerId === null || e.pointerId === _touchGuard.pointerId) {
        _touchGuard.lastX = e.clientX;
        _touchGuard.lastY = e.clientY;
        _finishTouchGuard(e, false);
      }
      return;
    }
    _commitActive(e);
  }

  function _onPointerCancelGlobal(e) {
    if (_touchGuard && e.pointerType === 'touch') {
      if (_touchGuard.pointerId === null || e.pointerId === _touchGuard.pointerId) {
        _finishTouchGuard(e, true);
      }
      return;
    }
    _commitActive(e);
  }

  function _onWindowBlur(e) {
    if (_touchGuard) _finishTouchGuard(e, true);
    _commitActive(e);
  }

  function _onDblClick(e) {
    const el = e.target;
    if (!_isRangeInput(el)) return;
    if (performance.now() - _lastTouchResetTime <= 450) return;
    const defVal = _getSliderDefaultValue(el);
    if (parseFloat(el.value) === defVal) return;
    el.value = String(defVal);
    _syncTrackVars(el);
    _dispatchSynthetic(el, 'input', false);
    _dispatchSynthetic(el, 'change', true);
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
    if (!_isRangeInput(el)) return;
    if (e.pointerType !== 'touch') {
      _suppressedEl = null;
      _suppressUntil = 0;
      _enterActiveDrag(el, e);
      return;
    }
    if (_touchGuard && _touchGuard.el === el && _touchGuard.pointerId === null) {
      _touchGuard.pointerId = e.pointerId;
      return;
    }
    if (_touchGuard) {
      _finishTouchGuard(e, true);
    }
    _startTouchGuard(el, e.pointerId, null, e.clientX, e.clientY);
  }

  function _onInput(e) {
    const el = e.target;
    if (!_isRangeInput(el)) return;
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
    // Register native input/change guards FIRST in capture phase on window
    window.addEventListener('input', _guardNativeInput, true);
    window.addEventListener('change', _guardNativeChange, true);
    document.addEventListener('pointerdown', _onPointerDown, true);
    document.addEventListener('touchstart', _onTouchStart, { passive: true, capture: true });
    document.addEventListener('dblclick', _onDblClick, true);
    document.addEventListener('input', _onInput, false);
    window.addEventListener('pointerup', _onPointerUpGlobal, true);
    window.addEventListener('pointercancel', _onPointerCancelGlobal, true);
    window.addEventListener('blur', _onWindowBlur);
    document.addEventListener('change', e => {
      if (_skipLiveSliderChange) return;
      if (_isRangeInput(e.target)) {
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
    return Object.assign({
      active: _active,
      activeId: _activeId,
      handlers: _handlers.length,
      touchMode: _touchGuard ? _touchGuard.mode : 'idle'
    }, _metrics);
  }

  AW.LiveSlider = {
    configure,
    register,
    install,
    isDragging: () => _active,
    activeId: () => _activeId,
    getSliderDefaultValue: _getSliderDefaultValue,
    stats
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.LiveSlider;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
