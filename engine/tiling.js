/* Aperture World Portrait HD — Adaptive Overlap-Weighted Tiling Engine
 * Works in browser main thread (<script>), Web Worker (importScripts), and Node.
 * Exposes globalThis.AWEngine.Tiling
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  /**
   * Symmetric mirror reflection index matching PyTorch reflect padding.
   */
  function mirrorIdx(i, len) {
    if (len <= 1) return 0;
    let v = i;
    while (v < 0 || v >= len) {
      if (v < 0) v = -v;
      if (v >= len) v = 2 * len - 2 - v;
    }
    return v;
  }

  /**
   * Builds a 2D raised-cosine (Hann-ramp) blend window of size tw x th.
   * Interior pixels have weight 1.0; overlap borders ramp smoothly from eps..1.0.
   * Using small eps > 0 guarantees zero division-by-zero even on solitary edge pixels.
   */
  function createHannWindow2D(tw, th, overlapX, overlapY, edgeFlags) {
    const ox = Math.max(0, Math.min(Math.floor(tw / 2) - 1, Math.round(overlapX || 0)));
    const oy = Math.max(0, Math.min(Math.floor(th / 2) - 1, Math.round(overlapY || 0)));
    const ef = edgeFlags || {};
    const wx = new Float32Array(tw);
    const wy = new Float32Array(th);
    const eps = 1e-4;
    // Discard outermost CNN padding margin on interior (non-image-border) tile edges
    // so zero/reflect padding bias dips never bleed into adjacent tiles as periodic seams.
    const padX = ox >= 16 ? Math.min(12, Math.floor(ox / 4)) : 0;
    const padY = oy >= 16 ? Math.min(12, Math.floor(oy / 4)) : 0;
    const rampX = Math.max(1, ox - padX);
    const rampY = Math.max(1, oy - padY);

    for (let x = 0; x < tw; x++) {
      let w = 1.0;
      if (ox > 0) {
        if (!ef.left && x < ox) {
          w = x < padX ? eps : Math.min(w, Math.max(eps, 0.5 * (1 - Math.cos(Math.PI * ((x - padX + 0.5) / rampX)))));
        }
        if (!ef.right && x >= tw - ox) {
          const rx = tw - 1 - x;
          w = rx < padX ? eps : Math.min(w, Math.max(eps, 0.5 * (1 - Math.cos(Math.PI * ((rx - padX + 0.5) / rampX)))));
        }
      }
      wx[x] = w;
    }

    for (let y = 0; y < th; y++) {
      let w = 1.0;
      if (oy > 0) {
        if (!ef.top && y < oy) {
          w = y < padY ? eps : Math.min(w, Math.max(eps, 0.5 * (1 - Math.cos(Math.PI * ((y - padY + 0.5) / rampY)))));
        }
        if (!ef.bottom && y >= th - oy) {
          const ry = th - 1 - y;
          w = ry < padY ? eps : Math.min(w, Math.max(eps, 0.5 * (1 - Math.cos(Math.PI * ((ry - padY + 0.5) / rampY)))));
        }
      }
      wy[y] = w;
    }

    const win = new Float32Array(tw * th);
    for (let y = 0; y < th; y++) {
      const wyv = wy[y];
      const row = y * tw;
      for (let x = 0; x < tw; x++) {
        win[row + x] = wx[x] * wyv;
      }
    }
    return win;
  }

  /**
   * Computes non-destructive working dimensions keeping preview and final export distinct.
   * mode:
   *  - '1x' / 'restore': preserve original resolution up to cap (NO 768px pre-downscale!)
   *  - '2x' / 'sr2x'   : if photo is already large (>= 2048), run at up to cap2x (keeps fine detail)
   *  - '4x' / 'sr4x'   : 4x super-resolution (caps input to keep GPU/memory safe while preserving far more detail than v1.3.7 768px)
   */
  function computeWorkingDimensions(rawW, rawH, mode, isMob, maxCapOverride, policy) {
    const rw = Math.max(16, Math.round(rawW || 16));
    const rh = Math.max(16, Math.round(rawH || 16));
    const longSide = Math.max(rw, rh);
    const pol = policy || AW.AdaptivePerf?.getPolicy?.() || null;
    let maxIn;

    if (maxCapOverride && maxCapOverride > 0) {
      maxIn = Math.round(maxCapOverride);
    } else if (mode === '1x' || mode === 'restore' || mode === 'denoise' || mode === 'deblur' || mode === 'dejpeg') {
      maxIn = (pol?.workCaps?.['1x']) || (isMob ? 2048 : 4096);
    } else if (mode === '2x' || mode === 'sr2x') {
      // For 2x SR models (e.g. 2x SPAN): allow up to 1920px desktop / 1280px mobile input (outputs up to 3840px / 2560px)
      maxIn = (pol?.workCaps?.['2x']) || (isMob ? 1280 : 1920);
    } else {
      // 4x SR: allow up to 1024px standard / 1536px hiRes on desktop, 640-896px on mobile
      maxIn = (pol?.workCaps?.['4x']) || (isMob ? 768 : 1280);
    }

    const sc0 = Math.min(1, maxIn / longSide);
    let w = Math.max(16, Math.round(rw * sc0));
    let h = Math.max(16, Math.round(rh * sc0));

    // Hard output-pixel ceiling prevents 24-33MP photos from OOMing WeightedTileAccumulator
    const outScale = (mode === '4x' || mode === 'sr4x') ? 4 : ((mode === '2x' || mode === 'sr2x') ? 2 : 1);
    const defaultMaxOutPx = outScale >= 2 ? (isMob ? 10000000 : 18000000) : (isMob ? 6500000 : 16777216);
    const maxOutPx = (pol?.maxOutPixels && pol.maxOutPixels > 0) ? Math.min(defaultMaxOutPx, pol.maxOutPixels) : defaultMaxOutPx;
    const outPx = (w * outScale) * (h * outScale);
    let outCapped = false;
    if (outPx > maxOutPx) {
      const capFactor = Math.sqrt(maxOutPx / outPx);
      w = Math.max(16, Math.floor(w * capFactor));
      h = Math.max(16, Math.floor(h * capFactor));
      outCapped = true;
    }

    const sc = Math.min(w / rw, h / rh);
    return { w, h, scaleFromOrig: sc, wasDownscaled: sc < 0.999, outCapped };
  }

  /**
   * Computes an adaptive tile plan tailored to model scale, memory budget, and GPU TDR safety.
   * Each tile specifies its input origin (tx0, ty0), input tile size (tileSize),
   * and edge flags so Hann ramps stay at 1.0 along real image borders.
   */
  function computeAdaptiveTilePlan(w, h, scale, opts) {
    const o = opts || {};
    const pol = o.policy || AW.AdaptivePerf?.getPolicy?.() || null;
    const isMob = !!o.isMob;
    const heavy = !!o.heavy;
    const provider = o.provider || 'webgpu';
    const maxBufferBytes = o.maxBufferBytes || pol?.maxBufferBytes || (isMob ? 128 * 1024 * 1024 : 256 * 1024 * 1024);
    const s = Math.max(1, Math.round(scale || 1));

    let tileSize;
    let overlap;

    if (o.tileSizeOverride && o.tileSizeOverride >= 32) {
      tileSize = Math.round(o.tileSizeOverride);
      overlap = Math.max(8, Math.round(o.overlapOverride || tileSize * 0.125));
    } else if (pol?.tileSizes?.[s]) {
      tileSize = pol.tileSizes[s];
      overlap = o.overlapOverride || pol.overlaps?.[s] || Math.round(tileSize * 0.125);
      if (heavy && tileSize > 128) tileSize = Math.max(96, tileSize - (s === 1 ? 64 : 32));
      if (provider === 'wasm' && !isMob && s === 1) {
        tileSize = Math.min(tileSize, 320);
        overlap = Math.min(overlap, 48);
      }
    } else if (s === 1) {
      // 1x restoration (NAFNet, FBCNN, 1x RealPLKSR)
      tileSize = isMob ? 256 : (heavy ? 384 : 512);
      overlap = isMob ? 32 : 64;
      if (provider === 'wasm' && !isMob) {
        tileSize = Math.min(tileSize, 384);
        overlap = 48;
      }
    } else if (s === 2) {
      // 2x SR (SPAN 2x, NomosUni 2x)
      tileSize = isMob ? 192 : (heavy ? 256 : 320);
      overlap = isMob ? 24 : 32;
    } else {
      // 4x SR (Real-ESRGAN general/x4plus, NomosWebPhoto 4x)
      tileSize = isMob ? (heavy ? 96 : 128) : (heavy ? 160 : 224);
      overlap = isMob ? 16 : 24;
    }

    // Clamp tileSize so output tensor fits comfortably in maxBufferBytes (float32 NCHW = 4 * 3 * (tile*s)^2 bytes)
    while (tileSize > 64) {
      const estOutBytes = 12 * (tileSize * s) * (tileSize * s);
      if (estOutBytes * 4 <= maxBufferBytes) break;
      tileSize = Math.max(64, tileSize - 32);
      overlap = Math.max(8, Math.min(overlap, Math.floor(tileSize / 6)));
    }

    // Align tileSize to multiple of 16 (safe for UNet/NAFNet 4-stage downsampling)
    if (o.alignTo) {
      const al = o.alignTo;
      tileSize = Math.max(al, Math.floor(tileSize / al) * al);
    }

    // Ensure overlap leaves sufficient stride
    overlap = Math.max(8, Math.min(overlap, Math.floor(tileSize * 0.35)));
    const stride = Math.max(16, tileSize - overlap);

    // Build tile coordinate grid covering [0..w) x [0..h)
    const startsX = [];
    if (w <= tileSize) {
      startsX.push(0);
    } else {
      for (let x = 0; x + tileSize < w; x += stride) startsX.push(x);
      const lastX = w - tileSize;
      if (startsX[startsX.length - 1] !== lastX) startsX.push(lastX);
    }

    const startsY = [];
    if (h <= tileSize) {
      startsY.push(0);
    } else {
      for (let y = 0; y + tileSize < h; y += stride) startsY.push(y);
      const lastY = h - tileSize;
      if (startsY[startsY.length - 1] !== lastY) startsY.push(lastY);
    }

    // When image is smaller than tileSize in either dimension, we still pad symmetrically to tileSize
    const tiles = [];
    for (let ry = 0; ry < startsY.length; ry++) {
      const y0 = startsY[ry];
      const isTop = ry === 0;
      const isBottom = ry === startsY.length - 1;
      for (let rx = 0; rx < startsX.length; rx++) {
        const x0 = startsX[rx];
        const isLeft = rx === 0;
        const isRight = rx === startsX.length - 1;
        tiles.push({
          row: ry,
          col: rx,
          tx0: x0,
          ty0: y0,
          validW: Math.min(tileSize, w - x0),
          validH: Math.min(tileSize, h - y0),
          edgeFlags: { left: isLeft, right: isRight, top: isTop, bottom: isBottom }
        });
      }
    }

    return {
      w,
      h,
      scale: s,
      outW: w * s,
      outH: h * s,
      tileSize,
      overlap,
      stride,
      rows: startsY.length,
      cols: startsX.length,
      total: tiles.length,
      tiles
    };
  }

  /**
   * Float32 overlap-weighted tile accumulator (eliminates hard-crop grid seams).
   * Accumulates RGB in [0..1] (or [0..255] depending on caller) weighted by 2D Hann window.
   */
  function WeightedTileAccumulator(outW, outH) {
    this.outW = outW;
    this.outH = outH;
    const n = outW * outH;
    this.r = new Float32Array(n);
    this.g = new Float32Array(n);
    this.b = new Float32Array(n);
    this.w = new Float32Array(n);
    this._winCache = new Map();
  }

  WeightedTileAccumulator.prototype.getWindow = function (tw, th, ox, oy, ef) {
    const key = tw + 'x' + th + ':' + ox + ':' + oy + ':' + (ef.left ? 1 : 0) + (ef.right ? 1 : 0) + (ef.top ? 1 : 0) + (ef.bottom ? 1 : 0);
    let win = this._winCache.get(key);
    if (!win) {
      win = createHannWindow2D(tw, th, ox, oy, ef);
      if (this._winCache.size > 32) this._winCache.clear();
      this._winCache.set(key, win);
    }
    return win;
  };

  /**
   * Adds an NCHW planar float32 tile output [1,3,oTile,oTile] into the accumulator.
   * Accepts optional lutFn(val) or invLut (Uint8Array[1025] -> normalized 0..1).
   */
  WeightedTileAccumulator.prototype.addTileNCHW = function (od, oTile, dstX0, dstY0, validOutW, validOutH, oOverlap, edgeFlags, invLut) {
    const plane = oTile * oTile;
    const ow = this.outW;
    const oh = this.outH;
    const cw = Math.min(validOutW, ow - dstX0);
    const ch = Math.min(validOutH, oh - dstY0);
    if (cw <= 0 || ch <= 0) return;

    const win = this.getWindow(cw, ch, oOverlap, oOverlap, edgeFlags || {});
    const accR = this.r;
    const accG = this.g;
    const accB = this.b;
    const accW = this.w;

    for (let y = 0; y < ch; y++) {
      const sRow = y * oTile;
      const dRow = (dstY0 + y) * ow + dstX0;
      const wRow = y * cw;
      for (let x = 0; x < cw; x++) {
        const si = sRow + x;
        const di = dRow + x;
        const wt = win[wRow + x];
        let rv = od[si];
        let gv = od[plane + si];
        let bv = od[2 * plane + si];
        if (invLut) {
          const ri = clamp(Math.round((Number.isFinite(rv) ? rv : 0) * 1024), 0, 1024);
          const gi = clamp(Math.round((Number.isFinite(gv) ? gv : 0) * 1024), 0, 1024);
          const bi = clamp(Math.round((Number.isFinite(bv) ? bv : 0) * 1024), 0, 1024);
          rv = invLut[ri] / 255;
          gv = invLut[gi] / 255;
          bv = invLut[bi] / 255;
        } else {
          rv = clamp(Number.isFinite(rv) ? rv : 0, 0, 1);
          gv = clamp(Number.isFinite(gv) ? gv : 0, 0, 1);
          bv = clamp(Number.isFinite(bv) ? bv : 0, 0, 1);
        }
        accR[di] += rv * wt;
        accG[di] += gv * wt;
        accB[di] += bv * wt;
        accW[di] += wt;
      }
    }
  };

  /**
   * Adds an RGBA uint8 fallback tile (when inference fails for a tile) with smooth blending.
   */
  WeightedTileAccumulator.prototype.addTileRGBAFallback = function (srcData, srcW, srcH, srcX0, srcY0, scale, dstX0, dstY0, validOutW, validOutH, oOverlap, edgeFlags) {
    const ow = this.outW;
    const oh = this.outH;
    const cw = Math.min(validOutW, ow - dstX0);
    const ch = Math.min(validOutH, oh - dstY0);
    if (cw <= 0 || ch <= 0) return;

    const win = this.getWindow(cw, ch, oOverlap, oOverlap, edgeFlags || {});
    const accR = this.r;
    const accG = this.g;
    const accB = this.b;
    const accW = this.w;

    for (let y = 0; y < ch; y++) {
      const sy = clamp(srcY0 + Math.floor(y / scale), 0, srcH - 1);
      const dRow = (dstY0 + y) * ow + dstX0;
      const wRow = y * cw;
      for (let x = 0; x < cw; x++) {
        const sx = clamp(srcX0 + Math.floor(x / scale), 0, srcW - 1);
        const si = (sy * srcW + sx) * 4;
        const di = dRow + x;
        const wt = win[wRow + x];
        accR[di] += (srcData[si] / 255) * wt;
        accG[di] += (srcData[si + 1] / 255) * wt;
        accB[di] += (srcData[si + 2] / 255) * wt;
        accW[di] += wt;
      }
    }
  };

  /**
   * Finalizes accumulated RGB values into a Uint8ClampedArray RGBA buffer (length = outW * outH * 4).
   */
  WeightedTileAccumulator.prototype.finalizeToRGBA = function (target) {
    const n = this.outW * this.outH;
    const out = target || new Uint8ClampedArray(n * 4);
    const accR = this.r;
    const accG = this.g;
    const accB = this.b;
    const accW = this.w;
    for (let i = 0; i < n; i++) {
      const z = i * 4;
      const wt = accW[i];
      if (wt > 1e-6) {
        const inv = 255 / wt;
        out[z] = clamp(Math.round(accR[i] * inv), 0, 255);
        out[z + 1] = clamp(Math.round(accG[i] * inv), 0, 255);
        out[z + 2] = clamp(Math.round(accB[i] * inv), 0, 255);
      } else {
        out[z] = out[z + 1] = out[z + 2] = 0;
      }
      out[z + 3] = 255;
    }
    return out;
  };

  WeightedTileAccumulator.prototype.release = function () {
    this.r = null;
    this.g = null;
    this.b = null;
    this.w = null;
    this._winCache.clear();
  };

  AW.Tiling = {
    mirrorIdx,
    createHannWindow2D,
    computeWorkingDimensions,
    computeAdaptiveTilePlan,
    WeightedTileAccumulator
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.Tiling;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
