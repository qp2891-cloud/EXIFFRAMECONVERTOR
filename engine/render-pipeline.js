/* Aperture World Portrait HD — Hierarchical 4-Stage Render Pipeline (Phase A · Option B)
 *
 * Strict Option B stage ordering (100% existing preset & pixel parity):
 *   Stage 0: Source / Drag Proxy (external input canvas/ImageBitmap)
 *   Stage 1: Heavy AI & preprocessing (AI NR/HD fusion, faceShadowLift, stageLight,
 *            skinRetouch, redEyes, bokeh, generative ROI patches)
 *   Stage 2: Global tone, color & detail (exp..sat, 8-color HSL, Tone Curve, 3D LUT/preset,
 *            AI Style, regional color match, detail/vignette, 11-part portrait detail)
 *   Stage 3: Masked local adjustments (FG/BG split layers, radial/brush adjMasks,
 *            privacy masks; Phase B F1-F6 will mount here)
 *
 * Features:
 *  - Separate 'full' and 'proxy' persistent stage caches so dragging NEVER evicts full-res Stage 1!
 *  - Monotonic markDirty(stage) invalidation: dirtying Stage 2 keeps Stage 1 cached!
 *  - Stage 1 fast-drag alpha-blend snapshot: {sliderId, baseCanvas, effectCanvas} so dragging
 *    faceLightIn / srAmtIn / slStrIn / aiNrStrIn / aiHdStrIn composites at 60fps with ZERO recompute!
 *  - Reuses backing canvases via BufferPool/in-place resize (zero allocation on steady drags).
 *
 * Exposes globalThis.AWEngine.RenderPipeline
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  function _makeSlot() {
    return {
      key: '',
      srcRef: null,
      w: 0,
      h: 0,
      canvas: null,
      dirty: true
    };
  }

  function _makeTier() {
    return {
      s1: _makeSlot(),
      s2: _makeSlot(),
      s3: _makeSlot()
    };
  }

  const _tiers = {
    full: _makeTier(),
    proxy: _makeTier()
  };

  // Alpha-blend snapshot for ultra-fast Stage 1 strength drags (zero pixel loop per frame!)
  const _blendSnap = {
    active: false,
    tier: 'proxy',
    sliderId: '',
    photoId: null,
    w: 0,
    h: 0,
    baseCanvas: null,
    effectCanvas: null
  };

  const _counters = {
    s1Hits: 0, s1Misses: 0,
    s2Hits: 0, s2Misses: 0,
    s3Hits: 0, s3Misses: 0,
    dirtyCalls: [0, 0, 0, 0]
  };

  function _ensureCanvas(slot, w, h) {
    if (!slot.canvas) {
      if (AW.BufferPool?.acquireCanvas) {
        slot.canvas = AW.BufferPool.acquireCanvas(w, h);
      } else if (typeof document !== 'undefined') {
        const c = document.createElement('canvas');
        c.width = w; c.height = h;
        slot.canvas = c;
      }
    } else if (slot.canvas.width !== w || slot.canvas.height !== h) {
      slot.canvas.width = w;
      slot.canvas.height = h;
    }
    slot.w = w;
    slot.h = h;
    return slot.canvas;
  }

  function _freeCanvas(c) {
    if (!c) return;
    if (AW.BufferPool?.releaseCanvas) {
      AW.BufferPool.releaseCanvas(c);
    } else {
      try { c.width = c.height = 1; } catch {}
    }
  }

  function _resetSlot(slot, release) {
    slot.key = '';
    slot.srcRef = null;
    slot.dirty = true;
    if (release && slot.canvas) {
      _freeCanvas(slot.canvas);
      slot.canvas = null;
      slot.w = 0;
      slot.h = 0;
    }
  }

  function markDirty(stage, opts) {
    const st = Math.max(0, Math.min(3, stage | 0));
    _counters.dirtyCalls[st]++;
    const targetTier = opts?.tier || 'both';
    const release = !!opts?.release;
    const keys = targetTier === 'both' ? ['full', 'proxy'] : [targetTier];
    for (const tk of keys) {
      const t = _tiers[tk];
      if (!t) continue;
      if (st <= 1) _resetSlot(t.s1, release);
      if (st <= 2) _resetSlot(t.s2, release);
      if (st <= 3) _resetSlot(t.s3, release);
    }
    if (st <= 1 && !opts?.keepBlendSnap) {
      clearBlendSnapshot();
    }
  }

  function clearAll(release) {
    markDirty(0, { tier: 'both', release: release !== false });
    clearBlendSnapshot();
  }

  function getSlot(tier, stage) {
    const t = _tiers[tier === 'proxy' ? 'proxy' : 'full'];
    if (stage === 1) return t.s1;
    if (stage === 2) return t.s2;
    return t.s3;
  }

  function isValid(tier, stage, key, srcRef, w, h) {
    const slot = getSlot(tier, stage);
    if (!slot || slot.dirty || !slot.canvas) return false;
    if (slot.key !== key) return false;
    if (w && h && (slot.w !== w || slot.h !== h)) return false;
    if (srcRef !== undefined && slot.srcRef !== srcRef) return false;
    return true;
  }

  /**
   * Ensures a stage canvas is populated & cached.
   * Returns { canvas, hit }.
   */
  function runStage(tier, stage, key, srcRef, w, h, computeFn, maxPixels) {
    const slot = getSlot(tier, stage);
    if (isValid(tier, stage, key, srcRef, w, h)) {
      if (stage === 1) _counters.s1Hits++;
      else if (stage === 2) _counters.s2Hits++;
      else _counters.s3Hits++;
      return { canvas: slot.canvas, hit: true };
    }
    if (stage === 1) _counters.s1Misses++;
    else if (stage === 2) _counters.s2Misses++;
    else _counters.s3Misses++;

    const cap = maxPixels || (tier === 'proxy' ? 1200000 : 6500000);
    if (w * h > cap) {
      const c = AW.BufferPool?.acquireCanvas
        ? AW.BufferPool.acquireCanvas(w, h)
        : Object.assign(document.createElement('canvas'), { width: w, height: h });
      computeFn(c, w, h);
      return { canvas: c, hit: false, ephemeral: true };
    }

    const c = _ensureCanvas(slot, w, h);
    computeFn(c, w, h);
    slot.key = key;
    slot.srcRef = srcRef;
    slot.dirty = false;
    return { canvas: c, hit: false, ephemeral: false };
  }

  // --- Stage 1 Fast-Drag Alpha-Blend Snapshot API ---
  function beginBlendSnapshot(tier, sliderId, photoId, w, h, renderBaseFn, renderEffectFn) {
    _blendSnap.tier = tier === 'proxy' ? 'proxy' : 'full';
    _blendSnap.sliderId = sliderId || '';
    _blendSnap.photoId = photoId;
    _blendSnap.w = w;
    _blendSnap.h = h;
    if (!_blendSnap.baseCanvas) {
      _blendSnap.baseCanvas = AW.BufferPool?.acquireCanvas
        ? AW.BufferPool.acquireCanvas(w, h)
        : Object.assign(document.createElement('canvas'), { width: w, height: h });
    } else if (_blendSnap.baseCanvas.width !== w || _blendSnap.baseCanvas.height !== h) {
      _blendSnap.baseCanvas.width = w;
      _blendSnap.baseCanvas.height = h;
    }
    if (!_blendSnap.effectCanvas) {
      _blendSnap.effectCanvas = AW.BufferPool?.acquireCanvas
        ? AW.BufferPool.acquireCanvas(w, h)
        : Object.assign(document.createElement('canvas'), { width: w, height: h });
    } else if (_blendSnap.effectCanvas.width !== w || _blendSnap.effectCanvas.height !== h) {
      _blendSnap.effectCanvas.width = w;
      _blendSnap.effectCanvas.height = h;
    }
    renderBaseFn(_blendSnap.baseCanvas, w, h);
    renderEffectFn(_blendSnap.effectCanvas, w, h);
    _blendSnap.active = true;
    return _blendSnap;
  }

  function hasBlendSnapshot(sliderId, photoId, w, h) {
    if (!_blendSnap.active || !_blendSnap.baseCanvas || !_blendSnap.effectCanvas) return false;
    if (sliderId && _blendSnap.sliderId !== sliderId) return false;
    if (photoId != null && _blendSnap.photoId !== photoId) return false;
    if (w && h && (_blendSnap.w !== w || _blendSnap.h !== h)) return false;
    return true;
  }

  function drawBlendSnapshot(ctx, alpha01, w, h) {
    if (!_blendSnap.active || !ctx) return false;
    const a = alpha01 < 0 ? 0 : alpha01 > 1 ? 1 : alpha01;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(_blendSnap.baseCanvas, 0, 0, w, h);
    if (a > 0.001) {
      ctx.save();
      ctx.globalAlpha = a;
      ctx.drawImage(_blendSnap.effectCanvas, 0, 0, w, h);
      ctx.restore();
    }
    return true;
  }

  function clearBlendSnapshot() {
    _blendSnap.active = false;
    _blendSnap.sliderId = '';
    _blendSnap.photoId = null;
  }

  function releaseBlendSnapshot() {
    clearBlendSnapshot();
    if (_blendSnap.baseCanvas) { _freeCanvas(_blendSnap.baseCanvas); _blendSnap.baseCanvas = null; }
    if (_blendSnap.effectCanvas) { _freeCanvas(_blendSnap.effectCanvas); _blendSnap.effectCanvas = null; }
    _blendSnap.w = 0; _blendSnap.h = 0;
  }

  function stats() {
    return {
      s1Hits: _counters.s1Hits, s1Misses: _counters.s1Misses,
      s2Hits: _counters.s2Hits, s2Misses: _counters.s2Misses,
      s3Hits: _counters.s3Hits, s3Misses: _counters.s3Misses,
      dirtyCalls: _counters.dirtyCalls.slice(),
      blendActive: _blendSnap.active,
      blendSlider: _blendSnap.sliderId,
      full: {
        s1: _tiers.full.s1.dirty ? 'dirty' : (_tiers.full.s1.w + 'x' + _tiers.full.s1.h),
        s2: _tiers.full.s2.dirty ? 'dirty' : (_tiers.full.s2.w + 'x' + _tiers.full.s2.h),
        s3: _tiers.full.s3.dirty ? 'dirty' : (_tiers.full.s3.w + 'x' + _tiers.full.s3.h)
      },
      proxy: {
        s1: _tiers.proxy.s1.dirty ? 'dirty' : (_tiers.proxy.s1.w + 'x' + _tiers.proxy.s1.h),
        s2: _tiers.proxy.s2.dirty ? 'dirty' : (_tiers.proxy.s2.w + 'x' + _tiers.proxy.s2.h),
        s3: _tiers.proxy.s3.dirty ? 'dirty' : (_tiers.proxy.s3.w + 'x' + _tiers.proxy.s3.h)
      }
    };
  }

  AW.RenderPipeline = {
    STAGE_SRC: 0,
    STAGE_AI_BASE: 1,
    STAGE_TONE_COLOR: 2,
    STAGE_LOCAL_MASK: 3,
    markDirty,
    clearAll,
    getSlot,
    isValid,
    runStage,
    beginBlendSnapshot,
    hasBlendSnapshot,
    drawBlendSnapshot,
    clearBlendSnapshot,
    releaseBlendSnapshot,
    stats
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.RenderPipeline;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
