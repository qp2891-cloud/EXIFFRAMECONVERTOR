/* Aperture World Portrait HD — Clean-Room Portrait Retouch Engine (Phase B · F1–F6)
 *
 * 100% browser-local, 0MB extra AI model downloads. Reuses existing:
 *  - MediaPipe 478-pt Face Landmarker + 10 iris points (photo.cmLms / photo.cmLm)
 *  - Multi-class selfie masks (photo.cmMc: faceSkin/skin/glasses/others/lips/eyes)
 *  - MODNet person alpha (photo.segMask.canvas)
 *  - AWEngine.PortraitMasks.sampleBilinear (ZERO nearest-neighbor map upsampling)
 *  - AWEngine.BufferPool (zero steady-drag allocations)
 *
 * Features (mounted at Stage 3 of AWEngine.RenderPipeline · Option B):
 *  - F1: deShine      — Specular glare / oiliness attenuation with pore HF preservation
 *  - F2: redness      — Healthy-baseline OKLab redness reduction & tone evening (lips/eyes protected)
 *  - F3: darkCircle   — Under-eye shadow lift + blue/purple cast neutralization (eyes/lashes excluded)
 *        nasolabial   — Nasolabial fold shadow-crease softening (lips excluded, HF pores intact)
 *  - F4: teeth        — Inner-mouth-only yellow teeth whitening with gum/lip/cavity guards
 *  - F5: eyeClarity   — Iris radial micro-contrast & subtle limbal ring (catchlight/pupil protected)
 *        sclera       — Red-vein calming & soft sclera brightening (highlight capped)
 *  - F6: subjectPop   — Foreground micro-contrast/midtone pop + gentle background dimming/calm
 *
 * Exposes globalThis.AWEngine.PortraitRetouch
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  // Exact MediaPipe 478+10 landmark indices
  const IDX_FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
  const IDX_L_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
  const IDX_R_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
  const IDX_L_LOWER_LID = [33, 7, 163, 144, 145, 153, 154, 155, 133];
  const IDX_R_LOWER_LID = [263, 249, 390, 373, 374, 380, 381, 382, 362];
  const IDX_L_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
  const IDX_R_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];
  const IDX_LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
  const IDX_LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];
  const IDX_IRIS_L = [468, 469, 470, 471, 472];
  const IDX_IRIS_R = [473, 474, 475, 476, 477];
  const IDX_NL_L = [98, 203, 206, 216, 57];
  const IDX_NL_R = [327, 423, 426, 436, 287];
  const IDX_CHEEK_L = [116, 123, 147, 187, 205, 36];
  const IDX_CHEEK_R = [345, 352, 376, 411, 425, 266];

  const RETOUCH_KEYS = ['deShine', 'redness', 'darkCircle', 'nasolabial', 'teeth', 'eyeClarity', 'sclera', 'subjectPop'];

  // Reusable zero-alloc scalar outputs & histograms for OKLab conversion
  const _lab = new Float32Array(3);
  const _rgb = new Float32Array(3);
  const _histA = new Float32Array(32);
  const _sumB = new Float32Array(32);
  // Precomputed sRGB->Linear and Linear->sRGB LUTs (zero Math.pow inside pixel loops!)
  const _srgbToLin = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const v = i / 255;
    _srgbToLin[i] = v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  }
  const _linToSrgbLut = new Uint8Array(4096);
  for (let i = 0; i < 4096; i++) {
    const v = i / 4095;
    const s = v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
    const c = s <= 0 ? 0 : s >= 1 ? 255 : Math.round(s * 255);
    _linToSrgbLut[i] = c;
  }

  // Per-tier LRU cache of compact ROI face mask packs (max 2 entries per tier)
  const _maskCache = {
    proxy: [],
    full: []
  };

  // Dedicated reusable scratch workspaces (eliminates BufferPool 4-per-bucket eviction on steady drags!)
  const _faceWS = {
    cap: 0,
    pL: null, pA: null, pB: null,
    baseL: null, baseA: null, baseB: null,
    lfL: null, irisLocalL: null,
    num: null, den: null, tmp: null, alt: null, denOut: null
  };
  const _popWS = {
    cap: 0,
    lum: null, lfY: null, tmp: null
  };
  const _segCache = {
    proxy: { key: '', w: 0, h: 0, fg: null },
    full: { key: '', w: 0, h: 0, fg: null }
  };

  function _ensureFaceWS(n) {
    if (_faceWS.cap < n) {
      _faceWS.cap = n;
      _faceWS.pL = new Float32Array(n);
      _faceWS.pA = new Float32Array(n);
      _faceWS.pB = new Float32Array(n);
      _faceWS.baseL = new Float32Array(n);
      _faceWS.baseA = new Float32Array(n);
      _faceWS.baseB = new Float32Array(n);
      _faceWS.lfL = new Float32Array(n);
      _faceWS.irisLocalL = new Float32Array(n);
      _faceWS.num = new Float32Array(n);
      _faceWS.den = new Float32Array(n);
      _faceWS.tmp = new Float32Array(n);
      _faceWS.alt = new Float32Array(n);
      _faceWS.denOut = new Float32Array(n);
    }
    return _faceWS;
  }

  function _ensurePopWS(n) {
    if (_popWS.cap < n) {
      _popWS.cap = n;
      _popWS.lum = new Float32Array(n);
      _popWS.lfY = new Float32Array(n);
      _popWS.tmp = new Float32Array(n);
    }
    return _popWS;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / ((edge1 - edge0) || 1e-6), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function acqF32(len, zeroFill) {
    if (AW.BufferPool?.acquireFloat32) return AW.BufferPool.acquireFloat32(len, zeroFill);
    return new Float32Array(len);
  }

  function relTyped(arr) {
    if (arr && AW.BufferPool?.releaseTyped) AW.BufferPool.releaseTyped(arr);
  }

  function acqCanvas(w, h) {
    if (AW.BufferPool?.acquireCanvas) return AW.BufferPool.acquireCanvas(w, h);
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    return c;
  }

  function relCanvas(c) {
    if (!c) return;
    if (AW.BufferPool?.releaseCanvas) AW.BufferPool.releaseCanvas(c);
    else try { c.width = c.height = 1; } catch {}
  }

  function _sampleMaskBilinear(arr, mw, mh, px, py, w, h) {
    if (!arr || !mw || !mh) return 0;
    if (AW.PortraitMasks?.sampleBilinear) {
      return AW.PortraitMasks.sampleBilinear(arr, mw, mh, px, py, w, h);
    }
    const fx = clamp((px + 0.5) * mw / w - 0.5, 0, mw - 1);
    const fy = clamp((py + 0.5) * mh / h - 0.5, 0, mh - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = x0 + 1 < mw ? x0 + 1 : x0;
    const y1 = y0 + 1 < mh ? y0 + 1 : y0;
    const tx = fx - x0;
    const ty = fy - y0;
    const r0 = y0 * mw;
    const r1 = y1 * mw;
    const v00 = arr[r0 + x0] || 0;
    const v10 = arr[r0 + x1] || 0;
    const v01 = arr[r1 + x0] || 0;
    const v11 = arr[r1 + x1] || 0;
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
  }

  function _rgb255ToOklab(r, g, b, out) {
    const lr = _srgbToLin[r & 255];
    const lg = _srgbToLin[g & 255];
    const lb = _srgbToLin[b & 255];
    const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
    const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
    const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
    out[0] = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    out[1] = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    out[2] = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
  }

  function _oklabToRgb255(L, a, b, out) {
    const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
    const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
    const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
    const l = l_ * l_ * l_;
    const m = m_ * m_ * m_;
    const s = s_ * s_ * s_;
    const lr = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    const lg = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    const lb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
    out[0] = _linToSrgbLut[lr <= 0 ? 0 : lr >= 1 ? 4095 : Math.round(lr * 4095)];
    out[1] = _linToSrgbLut[lg <= 0 ? 0 : lg >= 1 ? 4095 : Math.round(lg * 4095)];
    out[2] = _linToSrgbLut[lb <= 0 ? 0 : lb >= 1 ? 4095 : Math.round(lb * 4095)];
  }

  function defaultRetouch() {
    return {
      deShine: 0,
      redness: 0,
      darkCircle: 0,
      nasolabial: 0,
      teeth: 0,
      eyeClarity: 0,
      sclera: 0,
      subjectPop: 0
    };
  }

  function hasActiveRetouch(pr) {
    if (!pr || typeof pr !== 'object') return false;
    for (let i = 0; i < RETOUCH_KEYS.length; i++) {
      if ((pr[RETOUCH_KEYS[i]] || 0) > 0.05) return true;
    }
    return false;
  }

  function retouchKey(pr) {
    if (!hasActiveRetouch(pr)) return '';
    return 'pr:' +
      (pr.deShine || 0) + ',' +
      (pr.redness || 0) + ',' +
      (pr.darkCircle || 0) + ',' +
      (pr.nasolabial || 0) + ',' +
      (pr.teeth || 0) + ',' +
      (pr.eyeClarity || 0) + ',' +
      (pr.sclera || 0) + ',' +
      (pr.subjectPop || 0);
  }

  function invalidateCache(photoId) {
    for (const tier of ['proxy', 'full']) {
      if (photoId == null) {
        _maskCache[tier].length = 0;
      } else {
        _maskCache[tier] = _maskCache[tier].filter(e => e.pid !== photoId);
      }
    }
  }

  function _releaseWorkspaces() {
    _faceWS.cap = 0;
    _faceWS.pL = _faceWS.pA = _faceWS.pB = null;
    _faceWS.baseL = _faceWS.baseA = _faceWS.baseB = null;
    _faceWS.lfL = _faceWS.irisLocalL = null;
    _faceWS.num = _faceWS.den = _faceWS.tmp = _faceWS.alt = _faceWS.denOut = null;
    _popWS.cap = 0;
    _popWS.lum = _popWS.lfY = _popWS.tmp = null;
  }

  function clearCache() {
    _maskCache.proxy.length = 0;
    _maskCache.full.length = 0;
    _segCache.proxy.key = ''; _segCache.proxy.fg = null;
    _segCache.full.key = ''; _segCache.full.fg = null;
    _releaseWorkspaces();
  }

  // --- Geometry helpers (pure CPU, zero canvas allocations) ---
  function _toPoly(lm, idxs, w, h, ox, oy) {
    const out = new Array(idxs.length);
    for (let i = 0; i < idxs.length; i++) {
      const pt = lm[idxs[i]] || lm[0];
      out[i] = [pt.x * w - ox, pt.y * h - oy];
    }
    return out;
  }

  function _polyBounds(poly) {
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let i = 0; i < poly.length; i++) {
      const px = poly[i][0], py = poly[i][1];
      if (px < x0) x0 = px;
      if (py < y0) y0 = py;
      if (px > x1) x1 = px;
      if (py > y1) y1 = py;
    }
    return [x0, y0, x1, y1];
  }

  function _scalePoly(poly, factor) {
    let cx = 0, cy = 0;
    for (let i = 0; i < poly.length; i++) { cx += poly[i][0]; cy += poly[i][1]; }
    cx /= poly.length || 1;
    cy /= poly.length || 1;
    const out = new Array(poly.length);
    for (let i = 0; i < poly.length; i++) {
      out[i] = [cx + (poly[i][0] - cx) * factor, cy + (poly[i][1] - cy) * factor];
    }
    return out;
  }

  function _rasterPoly(buf, rw, rh, poly, val, modeMax) {
    if (!poly || poly.length < 3) return;
    const b = _polyBounds(poly);
    const y0 = Math.max(0, Math.floor(b[1]));
    const y1 = Math.min(rh - 1, Math.ceil(b[3]));
    const n = poly.length;
    const xs = [];
    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5;
      xs.length = 0;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const yi = poly[i][1], yj = poly[j][1];
        if ((yi > py) !== (yj > py)) {
          const xi = poly[i][0], xj = poly[j][0];
          xs.push(xi + ((py - yi) * (xj - xi)) / ((yj - yi) || 1e-9));
        }
      }
      if (xs.length < 2) continue;
      xs.sort((a, c) => a - c);
      const row = y * rw;
      for (let k = 0; k + 1 < xs.length; k += 2) {
        const sx = Math.max(0, Math.ceil(xs[k] - 0.5));
        const ex = Math.min(rw - 1, Math.floor(xs[k + 1] - 0.5));
        for (let x = sx; x <= ex; x++) {
          if (modeMax) {
            if (val > buf[row + x]) buf[row + x] = val;
          } else {
            buf[row + x] = val;
          }
        }
      }
    }
  }

  function _rasterPolylineCapsule(buf, rw, rh, pts, halfW, val) {
    if (!pts || pts.length < 2) return;
    const hw = Math.max(1.2, halfW);
    for (let s = 0; s < pts.length - 1; s++) {
      const ax = pts[s][0], ay = pts[s][1];
      const bx = pts[s + 1][0], by = pts[s + 1][1];
      const abx = bx - ax, aby = by - ay;
      const abLen2 = abx * abx + aby * aby + 1e-6;
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - hw - 1));
      const x1 = Math.min(rw - 1, Math.ceil(Math.max(ax, bx) + hw + 1));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by) - hw - 1));
      const y1 = Math.min(rh - 1, Math.ceil(Math.max(ay, by) + hw + 1));
      for (let y = y0; y <= y1; y++) {
        const row = y * rw;
        const py = y + 0.5;
        for (let x = x0; x <= x1; x++) {
          const px = x + 0.5;
          const t = clamp(((px - ax) * abx + (py - ay) * aby) / abLen2, 0, 1);
          const dx = px - (ax + abx * t);
          const dy = py - (ay + aby * t);
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < hw) {
            const w = (1 - smoothstep(hw * 0.25, hw, dist)) * val;
            if (w > buf[row + x]) buf[row + x] = w;
          }
        }
      }
    }
  }

  function _boxBlurSeparable(src, dst, tmp, w, h, radius) {
    const r = Math.max(0, radius | 0);
    if (r === 0) {
      if (dst !== src) dst.set(src);
      return;
    }
    const win = r * 2 + 1;
    const inv = 1 / win;
    // Horizontal
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let dx = -r; dx <= r; dx++) {
        acc += src[row + (dx < 0 ? 0 : dx >= w ? w - 1 : dx)];
      }
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc * inv;
        const xr = x + r + 1;
        const xl = x - r;
        acc += src[row + (xr >= w ? w - 1 : xr)] - src[row + (xl < 0 ? 0 : xl)];
      }
    }
    // Vertical
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let dy = -r; dy <= r; dy++) {
        acc += tmp[(dy < 0 ? 0 : dy >= h ? h - 1 : dy) * w + x];
      }
      for (let y = 0; y < h; y++) {
        dst[y * w + x] = acc * inv;
        const yd = y + r + 1;
        const yu = y - r;
        acc += tmp[(yd >= h ? h - 1 : yd) * w + x] - tmp[(yu < 0 ? 0 : yu) * w + x];
      }
    }
  }

  function _blurFloatInPlace(buf, w, h, radius, passes) {
    const r = Math.max(0, radius | 0);
    if (r === 0 || passes <= 0) return;
    const n = w * h;
    const tmp = acqF32(n);
    const alt = acqF32(n);
    try {
      let s = buf, d = alt;
      for (let p = 0; p < passes; p++) {
        _boxBlurSeparable(s, d, tmp, w, h, r);
        const swap = s; s = d; d = swap;
      }
      if (s !== buf) buf.set(s);
    } finally {
      relTyped(tmp);
      relTyped(alt);
    }
  }

  function _computeIris(lm, idxs, iw, ih, ox, oy) {
    if (!lm || lm.length < 478) return null;
    const cx = lm[idxs[0]].x * iw - ox;
    const cy = lm[idxs[0]].y * ih - oy;
    let rSum = 0;
    for (let k = 1; k < idxs.length; k++) {
      rSum += Math.hypot(lm[idxs[k]].x * iw - ox - cx, lm[idxs[k]].y * ih - oy - cy);
    }
    return { cx, cy, r: Math.max(1.5, rSum / (idxs.length - 1)) };
  }

  function _buildFaceMaskPack(lm, mc, iw, ih) {
    const ovalFull = _toPoly(lm, IDX_FACE_OVAL, iw, ih, 0, 0);
    const ob = _polyBounds(ovalFull);
    const fw = Math.max(12, ob[2] - ob[0]);
    const fh = Math.max(12, ob[3] - ob[1]);
    const padX = Math.max(4, Math.ceil(fw * 0.08));
    const padY = Math.max(4, Math.ceil(fh * 0.08));
    const rx = Math.max(0, Math.floor(ob[0] - padX));
    const ry = Math.max(0, Math.floor(ob[1] - padY));
    const rx2 = Math.min(iw, Math.ceil(ob[2] + padX));
    const ry2 = Math.min(ih, Math.ceil(ob[3] + padY));
    const rw = Math.max(4, rx2 - rx);
    const rh = Math.max(4, ry2 - ry);
    const n = rw * rh;

    const oval = _toPoly(lm, IDX_FACE_OVAL, iw, ih, rx, ry);
    const eyeL = _toPoly(lm, IDX_L_EYE, iw, ih, rx, ry);
    const eyeR = _toPoly(lm, IDX_R_EYE, iw, ih, rx, ry);
    const browL = _toPoly(lm, IDX_L_BROW, iw, ih, rx, ry);
    const browR = _toPoly(lm, IDX_R_BROW, iw, ih, rx, ry);
    const lipsOuter = _toPoly(lm, IDX_LIPS_OUTER, iw, ih, rx, ry);
    const lipsInner = _toPoly(lm, IDX_LIPS_INNER, iw, ih, rx, ry);
    const irisL = _computeIris(lm, IDX_IRIS_L, iw, ih, rx, ry);
    const irisR = _computeIris(lm, IDX_IRIS_R, iw, ih, rx, ry);

    // Compact persistent Uint8Array masks (4 bytes/px total per face ROI instead of 36)
    const skinU8 = new Uint8Array(n);
    const ueU8 = new Uint8Array(n);
    const nlU8 = new Uint8Array(n);
    const mouthU8 = new Uint8Array(n);
    const eyeLU8 = new Uint8Array(n);
    const eyeRU8 = new Uint8Array(n);

    const fOval = acqF32(n, true);
    const fExcl = acqF32(n, true);
    const fLips = acqF32(n, true);
    const fEyeL = acqF32(n, true);
    const fEyeR = acqF32(n, true);
    const fUE = acqF32(n, true);
    const fNL = acqF32(n, true);
    const fMouth = acqF32(n, true);

    try {
      // 1. Face oval & exclusion masks (eyes, eyebrows, outer lips)
      _rasterPoly(fOval, rw, rh, oval, 1, false);
      const ovalFeather = clamp(Math.round(fw * 0.025), 1, 6);
      _blurFloatInPlace(fOval, rw, rh, ovalFeather, 2);

      _rasterPoly(fEyeL, rw, rh, eyeL, 1, false);
      _rasterPoly(fEyeR, rw, rh, eyeR, 1, false);
      // Slight 1px AA feather for eye polygon
      const eyeFeather = Math.max(0, Math.min(2, Math.round(fw * 0.005)));
      if (eyeFeather > 0) {
        _blurFloatInPlace(fEyeL, rw, rh, eyeFeather, 1);
        _blurFloatInPlace(fEyeR, rw, rh, eyeFeather, 1);
      }

      // Tightly exclude expanded eyes, eyebrows, and lips from skin mask
      _rasterPoly(fExcl, rw, rh, _scalePoly(eyeL, 1.18), 1, true);
      _rasterPoly(fExcl, rw, rh, _scalePoly(eyeR, 1.18), 1, true);
      _rasterPoly(fExcl, rw, rh, _scalePoly(browL, 1.10), 1, true);
      _rasterPoly(fExcl, rw, rh, _scalePoly(browR, 1.10), 1, true);
      _rasterPoly(fLips, rw, rh, _scalePoly(lipsOuter, 1.08), 1, true);
      const exclBlur = clamp(Math.round(fw * 0.012), 1, 4);
      _blurFloatInPlace(fExcl, rw, rh, exclBlur, 2);
      _blurFloatInPlace(fLips, rw, rh, exclBlur, 2);

      const mcSkinArr = mc ? (mc.faceSkin || mc.skin) : null;
      const mcAccArr = mc ? (mc.glasses || mc.others) : null;
      for (let y = 0; y < rh; y++) {
        const py = ry + y;
        const row = y * rw;
        for (let x = 0; x < rw; x++) {
          const i = row + x;
          let ws = fOval[i];
          if (ws <= 0.004) continue;
          if (mcSkinArr && mc.w && mc.h) {
            const ms = _sampleMaskBilinear(mcSkinArr, mc.w, mc.h, rx + x, py, iw, ih);
            // Blend gently so sparse/missing MC masks still keep valid face coverage while respecting hair/bg edges
            ws *= clamp(ms * 1.15, 0, 1);
          }
          if (mcAccArr && mc.w && mc.h) {
            const ma = _sampleMaskBilinear(mcAccArr, mc.w, mc.h, rx + x, py, iw, ih);
            ws *= (1 - clamp(ma * 0.85, 0, 1));
          }
          const excl = Math.max(fExcl[i], fLips[i]);
          ws = clamp(ws * (1 - excl), 0, 1);
          skinU8[i] = Math.round(ws * 255);
        }
      }

      // 2. Under-eye crescents (F3a): strictly below lower eyelid, zero eye/lash overlap
      const buildCrescent = (lidIdxs, eyePoly) => {
        const eb = _polyBounds(eyePoly);
        const eh = Math.max(4, eb[3] - eb[1]);
        const upper = _toPoly(lm, lidIdxs, iw, ih, rx, ry);
        const crescent = [];
        for (let k = 0; k < upper.length; k++) {
          crescent.push([upper[k][0], upper[k][1] + eh * 0.28]);
        }
        for (let k = upper.length - 1; k >= 0; k--) {
          const t = k / Math.max(1, upper.length - 1);
          const arch = 0.72 + 0.56 * Math.sin(t * Math.PI);
          crescent.push([upper[k][0], upper[k][1] + eh * 1.48 * arch]);
        }
        return crescent;
      };
      _rasterPoly(fUE, rw, rh, buildCrescent(IDX_L_LOWER_LID, eyeL), 1, true);
      _rasterPoly(fUE, rw, rh, buildCrescent(IDX_R_LOWER_LID, eyeR), 1, true);
      const ueBlur = clamp(Math.round(fw * 0.025), 2, 8);
      _blurFloatInPlace(fUE, rw, rh, ueBlur, 2);
      for (let i = 0; i < n; i++) {
        // Strictly exclude eye/lash & stay inside skin mask
        const eyeExcl = Math.max(fEyeL[i], fEyeR[i], fExcl[i] * 0.7);
        const v = clamp(fUE[i] * (1 - eyeExcl) * (skinU8[i] / 255 > 0.05 ? 1 : fOval[i]), 0, 1);
        ueU8[i] = Math.round(v * 255);
      }

      // 3. Nasolabial fold ribbons (F3b): nostril wing -> mouth corner, lips excluded
      const nlHalfW = Math.max(2, Math.round(fw * 0.048));
      _rasterPolylineCapsule(fNL, rw, rh, _toPoly(lm, IDX_NL_L, iw, ih, rx, ry), nlHalfW, 1);
      _rasterPolylineCapsule(fNL, rw, rh, _toPoly(lm, IDX_NL_R, iw, ih, rx, ry), nlHalfW, 1);
      const nlBlur = clamp(Math.round(fw * 0.018), 1, 6);
      _blurFloatInPlace(fNL, rw, rh, nlBlur, 2);
      for (let i = 0; i < n; i++) {
        const v = clamp(fNL[i] * (1 - fLips[i]) * (fOval[i] > 0.2 ? 1 : 0), 0, 1);
        nlU8[i] = Math.round(v * 255);
      }

      // 4. Inner-mouth cavity mask (F4 teeth whitening): shrunk 8% away from red lip border
      const innerShrunk = _scalePoly(lipsInner, 0.92);
      _rasterPoly(fMouth, rw, rh, innerShrunk, 1, false);
      const mouthBlur = Math.max(0, Math.min(2, Math.round(fw * 0.004)));
      if (mouthBlur > 0) _blurFloatInPlace(fMouth, rw, rh, mouthBlur, 1);
      for (let i = 0; i < n; i++) {
        mouthU8[i] = Math.round(clamp(fMouth[i], 0, 1) * 255);
        eyeLU8[i] = Math.round(clamp(fEyeL[i], 0, 1) * 255);
        eyeRU8[i] = Math.round(clamp(fEyeR[i], 0, 1) * 255);
      }

      // Cheek reference bounding boxes (for F3a dark circle lift target)
      const cheekBoxes = [
        _polyBounds(_toPoly(lm, IDX_CHEEK_L, iw, ih, rx, ry)),
        _polyBounds(_toPoly(lm, IDX_CHEEK_R, iw, ih, rx, ry))
      ];
      const eyeLBox = _polyBounds(eyeL);
      const eyeRBox = _polyBounds(eyeR);

      return {
        rx, ry, rw, rh, fw, fh,
        skinU8, ueU8, nlU8, mouthU8, eyeLU8, eyeRU8,
        eyeLBox, eyeRBox,
        irisL, irisR,
        cheekBoxes
      };
    } finally {
      relTyped(fOval);
      relTyped(fExcl);
      relTyped(fLips);
      relTyped(fEyeL);
      relTyped(fEyeR);
      relTyped(fUE);
      relTyped(fNL);
      relTyped(fMouth);
    }
  }

  function _getFacePackEntry(photo, activeLms, iw, ih, fastDrag) {
    const tier = fastDrag ? 'proxy' : 'full';
    const mc = photo?.cmMc || null;
    const fIdx = photo?.selectedFaceIdx ?? -1;
    const pid = photo?.id ?? 'anon';
    const mcTag = mc ? (mc.w + 'x' + mc.h + (mc.pro ? 'p' : 's') + (photo?.pdMaskId || 0)) : 'nomc';
    const key = pid + ':f' + fIdx + ':' + iw + 'x' + ih + ':' + mcTag + ':n' + activeLms.length + ':' + (activeLms[0]?.[1]?.x?.toFixed?.(3) || '0');
    const list = _maskCache[tier];
    for (let i = 0; i < list.length; i++) {
      if (list[i].key === key) {
        const hit = list.splice(i, 1)[0];
        list.unshift(hit);
        return hit;
      }
    }
    const faces = [];
    for (let f = 0; f < Math.min(activeLms.length, 4); f++) {
      const lm = activeLms[f];
      if (!lm || lm.length < 468) continue;
      faces.push(_buildFaceMaskPack(lm, mc, iw, ih));
    }
    const entry = { key, pid, faces };
    list.unshift(entry);
    if (list.length > 2) list.length = 2;
    return entry;
  }

  function _computeMaskWeightedBlurInto(ch, maskU8, dst, ws, w, h, radius) {
    const n = w * h;
    const num = ws.num;
    const den = ws.den;
    const tmp = ws.tmp;
    const denOut = ws.denOut;
    for (let i = 0; i < n; i++) {
      const m = maskU8[i] * (1 / 255);
      den[i] = m;
      num[i] = ch[i] * m;
    }
    _boxBlurSeparable(num, dst, tmp, w, h, radius);
    _boxBlurSeparable(den, denOut, tmp, w, h, radius);
    for (let i = 0; i < n; i++) {
      dst[i] = denOut[i] > 0.02 ? dst[i] / denOut[i] : ch[i];
    }
  }

  function _processFaceROI(ctx, face, pr) {
    const { rx, ry, rw, rh, fw, skinU8, ueU8, nlU8, mouthU8, eyeLU8, eyeRU8, eyeLBox, eyeRBox, irisL, irisR, cheekBoxes } = face;
    const n = rw * rh;

    const sDeShine = clamp((pr.deShine || 0) / 100, 0, 1);
    const sRedness = clamp((pr.redness || 0) / 100, 0, 1);
    const sDark = clamp((pr.darkCircle || 0) / 100, 0, 1);
    const sNaso = clamp((pr.nasolabial || 0) / 100, 0, 1);
    const sTeeth = clamp((pr.teeth || 0) / 100, 0, 1);
    const sEyeCl = clamp((pr.eyeClarity || 0) / 100, 0, 1);
    const sSclera = clamp((pr.sclera || 0) / 100, 0, 1);

    if (sDeShine + sRedness + sDark + sNaso + sTeeth + sEyeCl + sSclera <= 0.001) return;

    const imgData = ctx.getImageData(rx, ry, rw, rh);
    const d = imgData.data;

    const ws = _ensureFaceWS(n);
    const pL = ws.pL;
    const pA = ws.pA;
    const pB = ws.pB;
    const baseL = ws.baseL;
    const baseA = ws.baseA;
    const baseB = ws.baseB;
    const lfL = ws.lfL;
    const irisLocalL = ws.irisLocalL;

    for (let i = 0, k = 0; i < n; i++, k += 4) {
      _rgb255ToOklab(d[k], d[k + 1], d[k + 2], _lab);
      pL[i] = _lab[0];
      pA[i] = _lab[1];
      pB[i] = _lab[2];
    }

    const needWide = sDeShine > 0 || sRedness > 0 || sNaso > 0;
    const needSmall = sDeShine > 0 || sDark > 0 || sNaso > 0;

    if (needWide) {
      const rWide = clamp(Math.round(fw * 0.14), 6, 32);
      _computeMaskWeightedBlurInto(pL, skinU8, baseL, ws, rw, rh, rWide);
      _computeMaskWeightedBlurInto(pA, skinU8, baseA, ws, rw, rh, rWide);
      _computeMaskWeightedBlurInto(pB, skinU8, baseB, ws, rw, rh, rWide);
    }
    if (needSmall) {
      const rSmall = clamp(Math.round(fw * 0.028), 2, 8);
      _boxBlurSeparable(pL, lfL, ws.tmp, rw, rh, rSmall);
    }

    // Robust non-glare skin luminance baseline for F1 (detects broad glossy forehead hotspots too!)
    let skinBaseL = 0.72, skinBaseA = 0.05, skinBaseB = 0.07, skinBaseChroma = 0.08;
    if (sDeShine > 0) {
      let sL = 0, sA = 0, sB = 0, sW = 0;
      for (let i = 0; i < n; i++) {
        const w = skinU8[i] * (1 / 255);
        if (w < 0.45) continue;
        const L = pL[i];
        // Exclude bright specular glare itself & deep shadows from the matte skin baseline
        if (L < 0.30 || L > 0.86) continue;
        sL += L * w; sA += pA[i] * w; sB += pB[i] * w; sW += w;
      }
      if (sW > 2) {
        skinBaseL = sL / sW;
        skinBaseA = sA / sW;
        skinBaseB = sB / sW;
        skinBaseChroma = Math.sqrt(skinBaseA * skinBaseA + skinBaseB * skinBaseB) + 1e-4;
      }
    }

    // Compute healthy baseline skin OKLab A/B (F2) via 32-bin weighted histogram (~40th pct)
    let refA = 0.045, refB = 0.065;
    if (sRedness > 0) {
      _histA.fill(0);
      _sumB.fill(0);
      let wTot = 0;
      for (let i = 0; i < n; i++) {
        const w = skinU8[i] * (1 / 255);
        if (w < 0.45) continue;
        const L = pL[i];
        if (L < 0.22 || L > 0.90) continue;
        const bin = clamp(Math.floor(((pA[i] + 0.05) / 0.25) * 32), 0, 31);
        _histA[bin] += w;
        _sumB[bin] += pB[i] * w;
        wTot += w;
      }
      if (wTot > 2) {
        let acc = 0, target = wTot * 0.40;
        for (let b = 0; b < 32; b++) {
          acc += _histA[b];
          if (acc >= target) {
            refA = (b + 0.5) * (0.25 / 32) - 0.05;
            refB = _histA[b] > 0 ? _sumB[b] / _histA[b] : 0.065;
            break;
          }
        }
        refA = clamp(refA, 0.02, 0.11);
      }
    }

    // Cheek reference OKLab (for F3a dark circles)
    let cheekL = 0.65, cheekA = 0.05, cheekB = 0.07;
    if (sDark > 0) {
      let cL = 0, cA = 0, cB = 0, cW = 0;
      for (let bi = 0; bi < cheekBoxes.length; bi++) {
        const cb = cheekBoxes[bi];
        const x0 = Math.max(0, Math.floor(cb[0]));
        const y0 = Math.max(0, Math.floor(cb[1]));
        const x1 = Math.min(rw - 1, Math.ceil(cb[2]));
        const y1 = Math.min(rh - 1, Math.ceil(cb[3]));
        for (let y = y0; y <= y1; y++) {
          const row = y * rw;
          for (let x = x0; x <= x1; x++) {
            const i = row + x;
            const w = skinU8[i] * (1 / 255);
            if (w < 0.35 || ueU8[i] > 40) continue;
            const L = pL[i];
            if (L < 0.25 || L > 0.92) continue;
            cL += L * w; cA += pA[i] * w; cB += pB[i] * w; cW += w;
          }
        }
      }
      if (cW > 1) {
        cheekL = cL / cW;
        cheekA = cA / cW;
        cheekB = cB / cW;
      }
    }

    // Tiny local luminance average for iris micro-contrast (F5a)
    if (sEyeCl > 0) {
      const ir = Math.max(1, Math.round(Math.max(irisL?.r || 2, irisR?.r || 2) * 0.28));
      _boxBlurSeparable(pL, irisLocalL, ws.tmp, rw, rh, ir);
    }

    // Apply F1, F2, F3a, F3b, F4 in one unified pass over the face ROI
    for (let i = 0, k = 0; i < n; i++, k += 4) {
      let L = pL[i], A = pA[i], B = pB[i];
      let changed = false;

      const wSkin = skinU8[i] * (1 / 255);
      if (wSkin > 0.015) {
        // F1: De-shine (handles both tight oily beads & broad glossy forehead hotspots; keeps pore HF)
        if (sDeShine > 0) {
          const useGlobal = skinBaseL < baseL[i];
          const bL = useGlobal ? skinBaseL : baseL[i];
          const bA = useGlobal ? skinBaseA : baseA[i];
          const bB = useGlobal ? skinBaseB : baseB[i];
          const cBase = useGlobal ? skinBaseChroma : (Math.sqrt(bA * bA + bB * bB) + 1e-4);
          const lExcess = L - (bL + 0.035);
          if (lExcess > 0.008) {
            const cCur = Math.sqrt(A * A + B * B);
            const wLowChr = 1 - smoothstep(0.65, 1.15, cCur / cBase);
            const wBright = smoothstep(0.72, 0.90, L);
            const wExc = smoothstep(0.01, 0.14, lExcess);
            const wSpec = clamp(wSkin * wBright * wExc * (0.45 + 0.55 * wLowChr), 0, 1);
            if (wSpec > 0.002) {
              const hf = L - lfL[i];
              const dL = Math.min(0.18 * sDeShine, lExcess * 0.78 * sDeShine) * wSpec;
              // Keep micro-pore HF so skin never looks plastic/matte-flat
              L = clamp(L - dL + hf * 0.15 * wSpec * sDeShine, 0, 1);
              const cBlend = clamp(0.72 * sDeShine * wSpec, 0, 0.85);
              A += (bA - A) * cBlend;
              B += (bB - B) * cBlend;
              changed = true;
            }
          }
        }

        // F2: Redness reduction & healthy tone evening (strictly zero on lips/eyes)
        if (sRedness > 0) {
          const wTone = smoothstep(0.18, 0.34, L) * (1 - smoothstep(0.86, 0.96, L));
          const rw_ = wSkin * wTone;
          if (rw_ > 0.005) {
            const redThresh = Math.max(refA, 0.042);
            const redExcess = Math.max(0, A - redThresh);
            const skew = Math.max(0, (A - B * 0.78) - 0.015);
            const dA = Math.min(0.085 * sRedness, (redExcess * 0.72 + skew * 0.28) * sRedness) * rw_;
            const floorA = Math.max(0.014, refA * 0.62);
            const nextA = Math.max(floorA, A - dA);
            const appliedDA = A - nextA;
            A = nextA;
            // Slight warmth lift so calming redness doesn't look sallow/gray-green
            B += appliedDA * 0.14;
            // Mild spatial evening toward local neighborhood
            const ev = 0.20 * sRedness * rw_;
            A += (baseA[i] - A) * ev;
            B += (baseB[i] - B) * ev;
            changed = true;
          }
        }
      }

      // F3a: Under-eye dark circles (eyes & lashes strictly excluded)
      if (sDark > 0) {
        const wUE = ueU8[i] * (1 / 255);
        if (wUE > 0.015) {
          const defL = cheekL - lfL[i];
          if (defL > 0.002) {
            const lift = Math.min(0.14 * sDark, defL * 0.66 * sDark) * wUE;
            L = Math.min(cheekL + 0.015, L + lift);
            changed = true;
          }
          // Neutralize bluish/purplish trough cast gently toward cheek baseline
          const cShift = clamp(0.50 * sDark * wUE, 0, 0.75);
          if (cShift > 0.002) {
            A += (cheekA - A) * cShift;
            B += (cheekB - B) * cShift;
            changed = true;
          }
        }
      }

      // F3b: Nasolabial fold crease softening (lips excluded, HF pores preserved)
      if (sNaso > 0) {
        const wNL = nlU8[i] * (1 / 255);
        if (wNL > 0.015) {
          const foldDef = baseL[i] - lfL[i];
          if (foldDef > 0.002) {
            const lift = Math.min(0.13 * sNaso, foldDef * 0.68 * sNaso) * wNL;
            L = clamp(L + lift, 0, 1);
            const cm = clamp(0.32 * sNaso * wNL, 0, 0.55);
            A += (baseA[i] - A) * cm;
            B += (baseB[i] - B) * cm;
            changed = true;
          }
        }
      }

      // F4: Teeth whitening (strictly inner-mouth + non-red tooth color gate)
      if (sTeeth > 0) {
        const wM = mouthU8[i] * (1 / 255);
        if (wM > 0.015) {
          const r = d[k], g = d[k + 1];
          const wLum = smoothstep(0.28, 0.52, L);
          const wNotRedA = 1 - smoothstep(0.032, 0.072, A);
          const wNotRedRG = 1 - smoothstep(0.12, 0.25, (r - g) / 255);
          const wt = wM * wLum * wNotRedA * wNotRedRG;
          if (wt > 0.01) {
            if (B > 0.004) B -= (B - 0.004) * 0.80 * sTeeth * wt;
            if (A > 0.004) A -= (A - 0.004) * 0.45 * sTeeth * wt;
            L += Math.max(0, 0.94 - L) * 0.36 * sTeeth * wt;
            changed = true;
          }
        }
      }

      if (changed) {
        pL[i] = L; pA[i] = A; pB[i] = B;
        _oklabToRgb255(clamp(L, 0, 1), A, B, _rgb);
        d[k] = _rgb[0];
        d[k + 1] = _rgb[1];
        d[k + 2] = _rgb[2];
      }
    }

    // F5: Iris clarity (F5a) + Sclera brighten/vein calm (F5b) inside each eye bbox
    if (sEyeCl > 0 || sSclera > 0) {
      const eyes = [
        { mask: eyeLU8, box: eyeLBox, iris: irisL },
        { mask: eyeRU8, box: eyeRBox, iris: irisR }
      ];
      for (let ei = 0; ei < 2; ei++) {
        const { mask, box, iris } = eyes[ei];
        if (!iris) continue;
        const x0 = Math.max(0, Math.floor(box[0] - 1));
        const y0 = Math.max(0, Math.floor(box[1] - 1));
        const x1 = Math.min(rw - 1, Math.ceil(box[2] + 1));
        const y1 = Math.min(rh - 1, Math.ceil(box[3] + 1));
        const invR = 1 / Math.max(1.5, iris.r);
        for (let y = y0; y <= y1; y++) {
          const row = y * rw;
          for (let x = x0; x <= x1; x++) {
            const i = row + x;
            const wEye = mask[i] * (1 / 255);
            if (wEye < 0.02) continue;
            const k = i * 4;
            let L = pL[i], A = pA[i], B = pB[i];
            let changed = false;
            const dist = Math.hypot(x + 0.5 - iris.cx, y + 0.5 - iris.cy) * invR;

            // F5a: Iris radial micro-contrast & subtle limbus (catchlight & pupil protected!)
            if (sEyeCl > 0 && dist <= 1.15) {
              const wNoGlint = 1 - smoothstep(0.76, 0.89, L);
              const wRing = wEye * smoothstep(0.26, 0.42, dist) * (1 - smoothstep(0.88, 1.06, dist)) * wNoGlint;
              const dl = (dist - 0.96) / 0.12;
              const wLimbus = wEye * Math.exp(-dl * dl) * wNoGlint;
              if (wRing > 0.01 || wLimbus > 0.02) {
                const detail = L - irisLocalL[i];
                let dL = detail * 0.85 * sEyeCl * wRing;
                dL += 0.062 * sEyeCl * wRing * smoothstep(0.08, 0.46, L);
                dL -= 0.032 * sEyeCl * wLimbus;
                L = clamp(L + clamp(dL, -0.08, 0.11), 0, 1);
                const cBoost = 1 + 0.24 * sEyeCl * wRing;
                A *= cBoost;
                B *= cBoost;
                changed = true;
              }
            }

            // F5b: Sclera brighten & red-vein/yellow calm (outside iris, capped <= 0.93)
            if (sSclera > 0 && dist > 0.94) {
              const wScl = wEye * smoothstep(0.96, 1.14, dist) * smoothstep(0.18, 0.40, L);
              if (wScl > 0.01) {
                if (A > 0.005) A -= (A - 0.005) * 0.76 * sSclera * wScl;
                if (B > 0.006) B -= (B - 0.006) * 0.66 * sSclera * wScl;
                if (L < 0.93) L = Math.min(0.93, L + (0.93 - L) * 0.30 * sSclera * wScl);
                changed = true;
              }
            }

            if (changed) {
              _oklabToRgb255(clamp(L, 0, 1), A, B, _rgb);
              d[k] = _rgb[0];
              d[k + 1] = _rgb[1];
              d[k + 2] = _rgb[2];
            }
          }
        }
      }
    }

    ctx.putImageData(imgData, rx, ry);
    if (rw * rh > 2500000) {
      _faceWS.cap = 0;
      _faceWS.pL = _faceWS.pA = _faceWS.pB = null;
      _faceWS.baseL = _faceWS.baseA = _faceWS.baseB = null;
      _faceWS.lfL = _faceWS.irisLocalL = null;
      _faceWS.num = _faceWS.den = _faceWS.tmp = _faceWS.alt = _faceWS.denOut = null;
    }
  }

  // F6: One-Click Subject Pop using cached feathered MODNet person alpha (zero alloc on steady drags!)
  function _getFeatheredSegAlpha(segMaskObj, iw, ih, fastDrag) {
    const tier = fastDrag ? 'proxy' : 'full';
    const sc = _segCache[tier];
    const segCanvas = segMaskObj.canvas;
    const key = (segMaskObj.id || 0) + ':' + segCanvas.width + 'x' + segCanvas.height + ':' + iw + 'x' + ih;
    if (sc.key === key && sc.fg && sc.w === iw && sc.h === ih) return sc.fg;
    const n = iw * ih;
    const fg = sc.fg && sc.fg.length >= n ? sc.fg : new Float32Array(n);
    const ws = _ensurePopWS(n);
    const mCv = acqCanvas(iw, ih);
    try {
      const mg = mCv.getContext('2d', { willReadFrequently: true });
      mg.clearRect(0, 0, iw, ih);
      mg.imageSmoothingEnabled = true;
      mg.imageSmoothingQuality = 'high';
      mg.drawImage(segCanvas, 0, 0, segCanvas.width, segCanvas.height, 0, 0, iw, ih);
      const md = mg.getImageData(0, 0, iw, ih).data;
      for (let i = 0; i < n; i++) fg[i] = md[i * 4 + 3] * (1 / 255);
      // Slight feather to eliminate halos along fine hair contours
      const alphaBlur = clamp(Math.round(Math.min(iw, ih) * 0.006), 1, 5);
      _boxBlurSeparable(fg, ws.lfY, ws.tmp, iw, ih, alphaBlur);
      for (let i = 0; i < n; i++) fg[i] = ws.lfY[i];
    } finally {
      relCanvas(mCv);
    }
    sc.key = key; sc.w = iw; sc.h = ih; sc.fg = fg;
    return fg;
  }

  function _applySubjectPop(ctx, iw, ih, segMaskObj, popPct, fastDrag) {
    const str = clamp((popPct || 0) / 100, 0, 1);
    if (str <= 0.005 || !segMaskObj?.canvas) return;
    const n = iw * ih;
    const fg = _getFeatheredSegAlpha(segMaskObj, iw, ih, fastDrag);
    const ws = _ensurePopWS(n);
    const lum = ws.lum;
    const lfY = ws.lfY;
    const tmp = ws.tmp;

    const imgData = ctx.getImageData(0, 0, iw, ih);
    const d = imgData.data;
    for (let i = 0, k = 0; i < n; i++, k += 4) {
      lum[i] = (0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2]) * (1 / 255);
    }
    const rPop = clamp(Math.round(Math.min(iw, ih) * 0.026), 3, 24);
    _boxBlurSeparable(lum, lfY, tmp, iw, ih, rPop);

    for (let i = 0, k = 0; i < n; i++, k += 4) {
      const y = lum[i];
      const f = fg[i];
      const bg = 1 - f;
      const r = d[k] * (1 / 255);
      const g = d[k + 1] * (1 / 255);
      const b = d[k + 2] * (1 / 255);

      const midMask = 4 * y * (1 - y);
      const dYFg = ((y - lfY[i]) * 0.54 + 0.036) * str * midMask * f;
      const dYBg = -y * 0.17 * str * bg;
      const newY = clamp(y + dYFg + dYBg, 0, 1);
      const satScale = 1 + 0.14 * str * f * midMask - 0.22 * str * bg;

      const nr = newY + (r - y) * satScale;
      const ng = newY + (g - y) * satScale;
      const nb = newY + (b - y) * satScale;
      d[k] = nr <= 0 ? 0 : nr >= 1 ? 255 : Math.round(nr * 255);
      d[k + 1] = ng <= 0 ? 0 : ng >= 1 ? 255 : Math.round(ng * 255);
      d[k + 2] = nb <= 0 ? 0 : nb >= 1 ? 255 : Math.round(nb * 255);
    }
    ctx.putImageData(imgData, 0, 0);
    if (n > 4000000) {
      _popWS.cap = 0;
      _popWS.lum = _popWS.lfY = _popWS.tmp = null;
      if (_segCache.full.w * _segCache.full.h > 4000000) {
        _segCache.full.key = ''; _segCache.full.w = 0; _segCache.full.h = 0; _segCache.full.fg = null;
      }
    }
  }

  function applyPortraitRetouch(ctx, iw, ih, pr, photo, opts) {
    if (!ctx || !pr || !hasActiveRetouch(pr)) return false;
    const fastDrag = !!opts?.fastDrag;
    let applied = false;

    // F6 runs first on full frame if person alpha exists (so face refinements stay crisp on top)
    if ((pr.subjectPop || 0) > 0.05 && photo?.segMask?.canvas) {
      _applySubjectPop(ctx, iw, ih, photo.segMask, pr.subjectPop, fastDrag);
      applied = true;
    }

    // F1–F5 run strictly inside active face ROIs (honoring multi-face selectedFaceIdx!)
    const hasFaceOps =
      (pr.deShine || 0) > 0.05 ||
      (pr.redness || 0) > 0.05 ||
      (pr.darkCircle || 0) > 0.05 ||
      (pr.nasolabial || 0) > 0.05 ||
      (pr.teeth || 0) > 0.05 ||
      (pr.eyeClarity || 0) > 0.05 ||
      (pr.sclera || 0) > 0.05;

    if (hasFaceOps) {
      const normFn = AW.PhotoAnalysisCache?.normalizeFaceList || (raw => {
        if (!Array.isArray(raw) || !raw.length) return null;
        if (Array.isArray(raw[0])) {
          const list = raw.filter(f => Array.isArray(f) && f.length > 0 && typeof f[0]?.x === 'number' && typeof f[0]?.y === 'number').slice(0, 24);
          return list.length ? list : null;
        }
        if (typeof raw[0]?.x === 'number' && typeof raw[0]?.y === 'number') return [raw];
        return null;
      });
      const baseLms = opts?.activeLandmarks
        ? normFn(opts.activeLandmarks)
        : (normFn(photo?.cmLms) || normFn(photo?.cmLm));
      const sel = typeof photo?.selectedFaceIdx === 'number' ? photo.selectedFaceIdx : -1;
      const lms = opts?.activeLandmarks
        ? baseLms
        : (baseLms && sel >= 0 && sel < baseLms.length ? [baseLms[sel]] : baseLms);
      if (lms && lms.length) {
        const entry = _getFacePackEntry(photo, lms, iw, ih, fastDrag);
        for (let f = 0; f < entry.faces.length; f++) {
          _processFaceROI(ctx, entry.faces[f], pr);
          applied = true;
        }
      }
    }
    return applied;
  }

  AW.PortraitRetouch = {
    RETOUCH_KEYS,
    defaultRetouch,
    hasActiveRetouch,
    retouchKey,
    invalidateCache,
    clearCache,
    releaseWorkspaces: _releaseWorkspaces,
    applyPortraitRetouch,
    _stats: () => ({
      proxyEntries: _maskCache.proxy.length,
      fullEntries: _maskCache.full.length
    })
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.PortraitRetouch;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
