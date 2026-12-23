/* Aperture World — Color Tools Engine (8-Color HSL + Monotonic Cubic Tone Curve)
 * Pure, deterministic pixel math for browser (window.AWEngine.ColorTools) & Node unit tests.
 * Zero drift when untouched: hasHsl() / hasCurve() return false for default states.
 */
(function (root) {
  'use strict';

  const HSL_BANDS = [
    { id: 'red', label: '빨강', center: 0, color: '#ef4444' },
    { id: 'orange', label: '주황', center: 30, color: '#f97316' },
    { id: 'yellow', label: '노랑', center: 60, color: '#eab308' },
    { id: 'green', label: '초록', center: 120, color: '#22c55e' },
    { id: 'aqua', label: '아쿠아', center: 180, color: '#06b6d4' },
    { id: 'blue', label: '파랑', center: 240, color: '#3b82f6' },
    { id: 'purple', label: '보라', center: 275, color: '#8b5cf6' },
    { id: 'magenta', label: '마젠타', center: 320, color: '#ec4899' }
  ];

  const EPS = 1e-4;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function defaultHsl() {
    return {
      h: [0, 0, 0, 0, 0, 0, 0, 0],
      s: [0, 0, 0, 0, 0, 0, 0, 0],
      l: [0, 0, 0, 0, 0, 0, 0, 0]
    };
  }

  function normalizeHsl(hsl) {
    const out = defaultHsl();
    if (!hsl || typeof hsl !== 'object') return out;
    for (const k of ['h', 's', 'l']) {
      if (Array.isArray(hsl[k])) {
        for (let i = 0; i < 8; i++) {
          const n = Number(hsl[k][i]);
          out[k][i] = Number.isFinite(n) ? clamp(n, -100, 100) : 0;
        }
      }
    }
    return out;
  }

  function hasHsl(hsl) {
    if (!hsl) return false;
    for (const k of ['h', 's', 'l']) {
      const arr = hsl[k];
      if (!arr) continue;
      for (let i = 0; i < arr.length && i < 8; i++) {
        if (Math.abs(arr[i] || 0) > EPS) return true;
      }
    }
    return false;
  }

  function hslKey(hsl) {
    if (!hasHsl(hsl)) return '';
    const r = v => Math.round((v || 0) * 10) / 10;
    return [
      hsl.h.slice(0, 8).map(r).join(','),
      hsl.s.slice(0, 8).map(r).join(','),
      hsl.l.slice(0, 8).map(r).join(',')
    ].join('|');
  }

  function rgbToHsl(r, g, b) {
    const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const l = (mx + mn) * 0.5;
    const d = mx - mn;
    if (d <= 1e-6) return [0, 0, l];
    const s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
    let h;
    if (mx === r) h = ((g - b) / d + (g < b ? 6 : 0));
    else if (mx === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    return [h * 60, s, l];
  }

  function hueToRgb(p, q, t) {
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  }

  function applyHslPixel(r, g, b, hsl, out3) {
    if (!out3) out3 = new Float32Array(3);
    const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const d = mx - mn;
    const l = (mx + mn) * 0.5;
    const s = d <= 1e-6 ? 0 : (l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn));
    if (s < 0.006 || d <= 1e-6) {
      out3[0] = r; out3[1] = g; out3[2] = b;
      return out3;
    }

    let hSeg;
    if (mx === r) hSeg = (g - b) / d + (g < b ? 6 : 0);
    else if (mx === g) hSeg = (b - r) / d + 2;
    else hSeg = (r - g) / d + 4;
    const hDeg = (hSeg * 60 + 360) % 360;

    const sTap = s >= 0.08 ? 1 : s / 0.08;

    // Locate enclosing adjacent bands along the 360-degree circle
    const n = HSL_BANDS.length;
    let iA = n - 1, iB = 0;
    let span = 360 - HSL_BANDS[n - 1].center + HSL_BANDS[0].center;
    let dist = hDeg >= HSL_BANDS[n - 1].center ? hDeg - HSL_BANDS[n - 1].center : hDeg + (360 - HSL_BANDS[n - 1].center);
    for (let i = 0; i < n - 1; i++) {
      const c0 = HSL_BANDS[i].center;
      const c1 = HSL_BANDS[i + 1].center;
      if (hDeg >= c0 && hDeg < c1) {
        iA = i; iB = i + 1;
        span = c1 - c0;
        dist = hDeg - c0;
        break;
      }
    }
    const t = span > 0 ? clamp(dist / span, 0, 1) : 0;
    // Raised-cosine feather so wA + wB === 1 everywhere (zero hue banding)
    const wB = 0.5 * (1 - Math.cos(Math.PI * t));
    const wA = 1 - wB;

    const dh = (wA * (hsl.h[iA] || 0) + wB * (hsl.h[iB] || 0)) * 0.30;
    const ds = (wA * (hsl.s[iA] || 0) + wB * (hsl.s[iB] || 0)) / 100;
    const dl = (wA * (hsl.l[iA] || 0) + wB * (hsl.l[iB] || 0)) / 100;

    if (Math.abs(dh) <= EPS && Math.abs(ds) <= EPS && Math.abs(dl) <= EPS) {
      out3[0] = r; out3[1] = g; out3[2] = b;
      return out3;
    }

    const h2 = (hDeg + dh + 360) % 360;
    const s2 = clamp(ds >= 0 ? s + (1 - s) * ds * 0.85 * sTap : s * (1 + ds), 0, 1);
    const l2 = clamp(l + dl * 0.42 * (1 - Math.abs(2 * l - 1) * 0.65) * sTap, 0, 1);

    if (s2 <= 1e-6) {
      out3[0] = l2; out3[1] = l2; out3[2] = l2;
      return out3;
    }
    const q = l2 < 0.5 ? l2 * (1 + s2) : l2 + s2 - l2 * s2;
    const p = 2 * l2 - q;
    const hn = h2 / 360;
    out3[0] = clamp(hueToRgb(p, q, hn + 1 / 3), 0, 1);
    out3[1] = clamp(hueToRgb(p, q, hn), 0, 1);
    out3[2] = clamp(hueToRgb(p, q, hn - 1 / 3), 0, 1);
    return out3;
  }

  // Precomputed 720-entry (0.5 deg step) zero-alloc HSL LUT for 10x+ faster tone pass
  const _hslLutH = new Float32Array(720);
  const _hslLutS = new Float32Array(720);
  const _hslLutL = new Float32Array(720);
  const _hslLutPacked = new Float32Array(720 * 3); // interleaved [dh/360, ds, dl*0.42]
  const _hslLutObj = { h: _hslLutH, s: _hslLutS, l: _hslLutL, p: _hslLutPacked };
  const INV_360 = 1 / 360;
  const EPS_H_TURN = EPS * INV_360;
  const EPS_L_SCALED = EPS * 0.42;

  function buildHslLut(hsl) {
    if (!hasHsl(hsl)) return null;
    const n = HSL_BANDS.length;
    for (let k = 0; k < 720; k++) {
      const hDeg = k * 0.5;
      let iA = n - 1, iB = 0;
      let span = 360 - HSL_BANDS[n - 1].center + HSL_BANDS[0].center;
      let dist = hDeg >= HSL_BANDS[n - 1].center ? hDeg - HSL_BANDS[n - 1].center : hDeg + (360 - HSL_BANDS[n - 1].center);
      for (let i = 0; i < n - 1; i++) {
        const c0 = HSL_BANDS[i].center;
        const c1 = HSL_BANDS[i + 1].center;
        if (hDeg >= c0 && hDeg < c1) {
          iA = i; iB = i + 1;
          span = c1 - c0;
          dist = hDeg - c0;
          break;
        }
      }
      const t = span > 0 ? clamp(dist / span, 0, 1) : 0;
      const wB = 0.5 * (1 - Math.cos(Math.PI * t));
      const wA = 1 - wB;
      const dh = (wA * (hsl.h[iA] || 0) + wB * (hsl.h[iB] || 0)) * 0.30;
      const ds = (wA * (hsl.s[iA] || 0) + wB * (hsl.s[iB] || 0)) / 100;
      const dl = (wA * (hsl.l[iA] || 0) + wB * (hsl.l[iB] || 0)) / 100;
      _hslLutH[k] = dh;
      _hslLutS[k] = ds;
      _hslLutL[k] = dl;
      const k3 = k * 3;
      _hslLutPacked[k3] = dh * INV_360;
      _hslLutPacked[k3 + 1] = ds;
      _hslLutPacked[k3 + 2] = dl * 0.42;
    }
    return _hslLutObj;
  }

  function applyHslPixelFast(r, g, b, hslLut, out3) {
    const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const d = mx - mn;
    if (d <= 1e-6) {
      out3[0] = r; out3[1] = g; out3[2] = b;
      return out3;
    }
    const l = (mx + mn) * 0.5;
    const s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
    if (s < 0.006) {
      out3[0] = r; out3[1] = g; out3[2] = b;
      return out3;
    }
    let hSeg;
    if (mx === r) hSeg = (g - b) / d + (g < b ? 6 : 0);
    else if (mx === g) hSeg = (b - r) / d + 2;
    else hSeg = (r - g) / d + 4;
    let k = (hSeg * 120) | 0;
    if (k >= 720) k = 719;
    else if (k < 0) k = 0;

    let dhTurn, ds, dlScaled;
    const pArr = hslLut.p;
    if (pArr) {
      const k3 = k * 3;
      dhTurn = pArr[k3];
      ds = pArr[k3 + 1];
      dlScaled = pArr[k3 + 2];
    } else {
      dhTurn = hslLut.h[k] * INV_360;
      ds = hslLut.s[k];
      dlScaled = hslLut.l[k] * 0.42;
    }
    if (
      dhTurn > -EPS_H_TURN && dhTurn < EPS_H_TURN &&
      ds > -EPS && ds < EPS &&
      dlScaled > -EPS_L_SCALED && dlScaled < EPS_L_SCALED
    ) {
      out3[0] = r; out3[1] = g; out3[2] = b;
      return out3;
    }
    const sTap = s >= 0.08 ? 1 : s * 12.5;
    let hn = hSeg * 0.16666666666666666 + dhTurn;
    if (hn < 0) hn += 1;
    else if (hn >= 1) hn -= 1;
    let s2 = ds >= 0 ? s + (1 - s) * ds * 0.85 * sTap : s * (1 + ds);
    if (s2 < 0) s2 = 0;
    else if (s2 > 1) s2 = 1;
    const lDist = l >= 0.5 ? (2 * l - 1) : (1 - 2 * l);
    let l2 = l + dlScaled * (1 - lDist * 0.65) * sTap;
    if (l2 < 0) l2 = 0;
    else if (l2 > 1) l2 = 1;
    if (s2 <= 1e-6) {
      out3[0] = l2; out3[1] = l2; out3[2] = l2;
      return out3;
    }
    const q = l2 < 0.5 ? l2 * (1 + s2) : l2 + s2 - l2 * s2;
    const p = 2 * l2 - q;
    const qp6 = (q - p) * 6;

    let tr = hn + 0.3333333333333333;
    if (tr > 1) tr -= 1;
    let rr = tr < 0.16666666666666666 ? p + qp6 * tr
      : tr < 0.5 ? q
      : tr < 0.6666666666666666 ? p + qp6 * (0.6666666666666666 - tr)
      : p;
    let gg = hn < 0.16666666666666666 ? p + qp6 * hn
      : hn < 0.5 ? q
      : hn < 0.6666666666666666 ? p + qp6 * (0.6666666666666666 - hn)
      : p;
    let tb = hn - 0.3333333333333333;
    if (tb < 0) tb += 1;
    let bb = tb < 0.16666666666666666 ? p + qp6 * tb
      : tb < 0.5 ? q
      : tb < 0.6666666666666666 ? p + qp6 * (0.6666666666666666 - tb)
      : p;

    out3[0] = rr < 0 ? 0 : rr > 1 ? 1 : rr;
    out3[1] = gg < 0 ? 0 : gg > 1 ? 1 : gg;
    out3[2] = bb < 0 ? 0 : bb > 1 ? 1 : bb;
    return out3;
  }

  function applyHslBuffer(rgba, hsl) {
    if (!hasHsl(hsl)) return rgba;
    const out = new Float32Array(3);
    for (let i = 0; i < rgba.length; i += 4) {
      applyHslPixel(rgba[i] / 255, rgba[i + 1] / 255, rgba[i + 2] / 255, hsl, out);
      rgba[i] = clamp(Math.round(out[0] * 255), 0, 255);
      rgba[i + 1] = clamp(Math.round(out[1] * 255), 0, 255);
      rgba[i + 2] = clamp(Math.round(out[2] * 255), 0, 255);
    }
    return rgba;
  }

  // ---- Monotonic Cubic Hermite Tone Curve (Fritsch-Carlson) ----

  function defaultCurve() {
    return {
      rgb: [[0, 0], [1, 1]],
      r: [[0, 0], [1, 1]],
      g: [[0, 0], [1, 1]],
      b: [[0, 0], [1, 1]],
      hl: 0,
      lt: 0,
      dk: 0
    };
  }

  function sanitizePts(pts) {
    if (!Array.isArray(pts) || pts.length < 2) return [[0, 0], [1, 1]];
    const clean = [];
    for (let i = 0; i < pts.length; i++) {
      const pt = pts[i];
      if (!Array.isArray(pt) || pt.length < 2) continue;
      const x = Number(pt[0]), y = Number(pt[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      clean.push([clamp(x, 0, 1), clamp(y, 0, 1)]);
    }
    if (clean.length < 2) return [[0, 0], [1, 1]];
    clean.sort((a, b) => a[0] - b[0]);
    const out = [clean[0]];
    for (let i = 1; i < clean.length; i++) {
      if (clean[i][0] - out[out.length - 1][0] >= 1e-3) out.push(clean[i]);
      else out[out.length - 1] = clean[i];
    }
    if (out.length < 2) return [[0, 0], [1, 1]];
    return out;
  }

  function normalizeCurve(curve) {
    const out = defaultCurve();
    if (!curve || typeof curve !== 'object') return out;
    for (const ch of ['rgb', 'r', 'g', 'b']) {
      out[ch] = sanitizePts(curve[ch]);
    }
    for (const k of ['hl', 'lt', 'dk']) {
      const n = Number(curve[k]);
      out[k] = Number.isFinite(n) ? clamp(n, -100, 100) : 0;
    }
    return out;
  }

  function isIdentityPts(pts) {
    if (!Array.isArray(pts) || pts.length < 2) return true;
    return (
      pts.length === 2 &&
      Math.abs(pts[0][0]) < EPS &&
      Math.abs(pts[0][1]) < EPS &&
      Math.abs(pts[1][0] - 1) < EPS &&
      Math.abs(pts[1][1] - 1) < EPS
    );
  }

  function hasCurve(curve) {
    if (!curve || typeof curve !== 'object') return false;
    if (Math.abs(curve.hl || 0) > EPS || Math.abs(curve.lt || 0) > EPS || Math.abs(curve.dk || 0) > EPS) return true;
    for (const ch of ['rgb', 'r', 'g', 'b']) {
      if (!isIdentityPts(curve[ch])) return true;
    }
    return false;
  }

  function curveKey(curve) {
    if (!hasCurve(curve)) return '';
    const r3 = v => Math.round((v || 0) * 1000) / 1000;
    const parts = [];
    for (const ch of ['rgb', 'r', 'g', 'b']) {
      if (!isIdentityPts(curve[ch])) {
        parts.push(ch + ':' + curve[ch].map(p => r3(p[0]) + ',' + r3(p[1])).join(';'));
      }
    }
    const hl = r3(curve.hl), lt = r3(curve.lt), dk = r3(curve.dk);
    if (hl || lt || dk) parts.push('p:' + hl + ',' + lt + ',' + dk);
    return parts.join('|');
  }

  function bell(u, center, radius) {
    const d = Math.abs(u - center);
    return d >= radius ? 0 : 0.5 * (1 + Math.cos(Math.PI * d / radius));
  }

  function buildTangents(pts) {
    const n = pts.length;
    const m = new Float64Array(n);
    if (n === 2) {
      const s = (pts[1][1] - pts[0][1]) / Math.max(1e-6, pts[1][0] - pts[0][0]);
      m[0] = s; m[1] = s;
      return m;
    }
    const dx = new Float64Array(n - 1);
    const dy = new Float64Array(n - 1);
    const d = new Float64Array(n - 1);
    for (let i = 0; i < n - 1; i++) {
      dx[i] = Math.max(1e-6, pts[i + 1][0] - pts[i][0]);
      dy[i] = pts[i + 1][1] - pts[i][1];
      d[i] = dy[i] / dx[i];
    }
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for (let i = 1; i < n - 1; i++) {
      if (d[i - 1] * d[i] <= 0) m[i] = 0;
      else m[i] = (d[i - 1] + d[i]) * 0.5;
    }
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(d[i]) < 1e-8) {
        m[i] = 0;
        m[i + 1] = 0;
      } else {
        const a = m[i] / d[i];
        const b = m[i + 1] / d[i];
        const h2 = a * a + b * b;
        if (h2 > 9) {
          const tau = 3 / Math.sqrt(h2);
          m[i] = tau * a * d[i];
          m[i + 1] = tau * b * d[i];
        }
      }
    }
    return m;
  }

  function evalMonotonicSpline(ptsRaw, x, tangents) {
    const pts = tangents ? ptsRaw : sanitizePts(ptsRaw);
    const m = tangents || buildTangents(pts);
    const n = pts.length;
    if (x <= pts[0][0]) return pts[0][1];
    if (x >= pts[n - 1][0]) return pts[n - 1][1];
    let i = 0;
    while (i < n - 2 && x > pts[i + 1][0]) i++;
    const x0 = pts[i][0], x1 = pts[i + 1][0];
    const h = Math.max(1e-6, x1 - x0);
    const t = clamp((x - x0) / h, 0, 1);
    const t2 = t * t, t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return clamp(h00 * pts[i][1] + h10 * h * m[i] + h01 * pts[i + 1][1] + h11 * h * m[i + 1], 0, 1);
  }

  function buildChannelLutInto(lut, ptsRaw, param) {
    const pts = sanitizePts(ptsRaw);
    const idPts = isIdentityPts(pts);
    const hl = param ? (param.hl || 0) : 0;
    const lt = param ? (param.lt || 0) : 0;
    const dk = param ? (param.dk || 0) : 0;
    const hasParam = Math.abs(hl) > EPS || Math.abs(lt) > EPS || Math.abs(dk) > EPS;
    if (idPts && !hasParam) {
      for (let i = 0; i < 256; i++) lut[i] = i;
      return lut;
    }
    const m = idPts ? null : buildTangents(pts);
    for (let i = 0; i < 256; i++) {
      const u = i / 255;
      let y = idPts ? u : evalMonotonicSpline(pts, u, m);
      if (hasParam) {
        y += (hl / 100) * 0.22 * bell(u, 0.82, 0.28);
        y += (lt / 100) * 0.20 * bell(u, 0.62, 0.30);
        // Radius 0.26 === center 0.26 -> exact C1 zero at u=0 (prevents black anchor lift when dk > 0)
        y += (dk / 100) * 0.22 * bell(u, 0.26, 0.26);
      }
      lut[i] = clamp(Math.round(clamp(y, 0, 1) * 255), 0, 255);
    }
    return lut;
  }

  function buildChannelLut(ptsRaw, param) {
    return buildChannelLutInto(new Uint8Array(256), ptsRaw, param);
  }

  function buildAllCurveLuts(curve) {
    const c = normalizeCurve(curve);
    return {
      rgb: buildChannelLut(c.rgb, { hl: c.hl, lt: c.lt, dk: c.dk }),
      r: buildChannelLut(c.r, null),
      g: buildChannelLut(c.g, null),
      b: buildChannelLut(c.b, null)
    };
  }

  // Zero-alloc fused continuous float32 [0..1] curve LUTs (zero 8-bit mid-pass quantization!)
  const _cRgbF = new Float32Array(256);
  const _cChF = new Float32Array(256);
  const _cLutRF = new Float32Array(256);
  const _cLutGF = new Float32Array(256);
  const _cLutBF = new Float32Array(256);
  const _cLutFloatObj = { r: _cLutRF, g: _cLutGF, b: _cLutBF };

  function buildChannelLutFloatInto(lutF, ptsRaw, param) {
    const pts = sanitizePts(ptsRaw);
    const idPts = isIdentityPts(pts);
    const hl = param ? (param.hl || 0) : 0;
    const lt = param ? (param.lt || 0) : 0;
    const dk = param ? (param.dk || 0) : 0;
    const hasParam = Math.abs(hl) > EPS || Math.abs(lt) > EPS || Math.abs(dk) > EPS;
    if (idPts && !hasParam) {
      for (let i = 0; i < 256; i++) lutF[i] = i / 255;
      return lutF;
    }
    const m = idPts ? null : buildTangents(pts);
    for (let i = 0; i < 256; i++) {
      const u = i / 255;
      let y = idPts ? u : evalMonotonicSpline(pts, u, m);
      if (hasParam) {
        y += (hl / 100) * 0.22 * bell(u, 0.82, 0.28);
        y += (lt / 100) * 0.20 * bell(u, 0.62, 0.30);
        y += (dk / 100) * 0.22 * bell(u, 0.26, 0.26);
      }
      lutF[i] = clamp(y, 0, 1);
    }
    return lutF;
  }

  function _sampleFloatLut256(lutF, u) {
    if (u <= 0) return lutF[0];
    if (u >= 1) return lutF[255];
    const pos = u * 255;
    const i0 = pos | 0;
    const i1 = i0 < 255 ? i0 + 1 : 255;
    const f = pos - i0;
    return lutF[i0] + (lutF[i1] - lutF[i0]) * f;
  }

  function buildCurveLutsFloat(curve) {
    const c = normalizeCurve(curve);
    buildChannelLutFloatInto(_cRgbF, c.rgb, { hl: c.hl, lt: c.lt, dk: c.dk });
    buildChannelLutFloatInto(_cChF, c.r, null);
    for (let i = 0; i < 256; i++) _cLutRF[i] = _sampleFloatLut256(_cRgbF, _cChF[i]);
    buildChannelLutFloatInto(_cChF, c.g, null);
    for (let i = 0; i < 256; i++) _cLutGF[i] = _sampleFloatLut256(_cRgbF, _cChF[i]);
    buildChannelLutFloatInto(_cChF, c.b, null);
    for (let i = 0; i < 256; i++) _cLutBF[i] = _sampleFloatLut256(_cRgbF, _cChF[i]);
    return _cLutFloatObj;
  }

  // Zero-alloc 17^3 Tetrahedral 3D LUT baker & applicator for 60fps interactive drag
  const _L17_SG = 17 * 3;
  const _L17_SR = 17 * 17 * 3;
  const _L17_DATA = new Float32Array(17 * 17 * 17 * 3);
  const _L17_TMP = new Float32Array(3);
  const _L17_R_OFF = new Int32Array(256);
  const _L17_G_OFF = new Int32Array(256);
  const _L17_B_OFF = new Int32Array(256);
  const _L17_FRAC = new Float32Array(256);
  for (let v = 0; v < 256; v++) {
    const pos = (v * 16) / 255;
    const idx = pos >= 16 ? 15 : (pos | 0);
    _L17_R_OFF[v] = idx * _L17_SR;
    _L17_G_OFF[v] = idx * _L17_SG;
    _L17_B_OFF[v] = idx * 3;
    _L17_FRAC[v] = pos - idx;
  }

  function bakeLut17(evalFn) {
    let off = 0;
    const inv16 = 1 / 16;
    const tmp = _L17_TMP;
    const data = _L17_DATA;
    for (let ri = 0; ri < 17; ri++) {
      const r = ri * inv16;
      for (let gi = 0; gi < 17; gi++) {
        const g = gi * inv16;
        for (let bi = 0; bi < 17; bi++) {
          evalFn(r, g, bi * inv16, tmp);
          const or = tmp[0] * 255;
          const og = tmp[1] * 255;
          const ob = tmp[2] * 255;
          data[off] = or < 0 ? 0 : or > 255 ? 255 : or;
          data[off + 1] = og < 0 ? 0 : og > 255 ? 255 : og;
          data[off + 2] = ob < 0 ? 0 : ob > 255 ? 255 : ob;
          off += 3;
        }
      }
    }
    return data;
  }

  function applyLut17Tetra(rgba, lut) {
    const d = rgba;
    const L = lut || _L17_DATA;
    const rOff = _L17_R_OFF;
    const gOff = _L17_G_OFF;
    const bOff = _L17_B_OFF;
    const frac = _L17_FRAC;
    const SR = _L17_SR;
    const SG = _L17_SG;
    const S7 = SR + SG + 3;
    for (let i = 0, len = d.length; i < len; i += 4) {
      const rv = d[i];
      const gv = d[i + 1];
      const bv = d[i + 2];
      const o0 = rOff[rv] + gOff[gv] + bOff[bv];
      const o7 = o0 + S7;
      const fr = frac[rv];
      const fg = frac[gv];
      const fb = frac[bv];
      let oA, oB, w1, w2, w3;
      if (fr >= fg) {
        if (fg >= fb) {
          oA = o0 + SR; oB = oA + SG; w1 = fr; w2 = fg; w3 = fb;
        } else if (fr >= fb) {
          oA = o0 + SR; oB = oA + 3; w1 = fr; w2 = fb; w3 = fg;
        } else {
          oA = o0 + 3; oB = oA + SR; w1 = fb; w2 = fr; w3 = fg;
        }
      } else {
        if (fb >= fg) {
          oA = o0 + 3; oB = oA + SG; w1 = fb; w2 = fg; w3 = fr;
        } else if (fb >= fr) {
          oA = o0 + SG; oB = oA + 3; w1 = fg; w2 = fb; w3 = fr;
        } else {
          oA = o0 + SG; oB = oA + SR; w1 = fg; w2 = fr; w3 = fb;
        }
      }
      const c0r = L[o0], cAr = L[oA], cBr = L[oB];
      const c0g = L[o0 + 1], cAg = L[oA + 1], cBg = L[oB + 1];
      const c0b = L[o0 + 2], cAb = L[oA + 2], cBb = L[oB + 2];
      d[i]     = (c0r + (cAr - c0r) * w1 + (cBr - cAr) * w2 + (L[o7]     - cBr) * w3 + 0.5) | 0;
      d[i + 1] = (c0g + (cAg - c0g) * w1 + (cBg - cAg) * w2 + (L[o7 + 1] - cBg) * w3 + 0.5) | 0;
      d[i + 2] = (c0b + (cAb - c0b) * w1 + (cBb - cAb) * w2 + (L[o7 + 2] - cBb) * w3 + 0.5) | 0;
    }
    return d;
  }

  function applyCurveLutsToBuffer(rgba, luts) {
    if (!luts) return rgba;
    const { rgb, r, g, b } = luts;
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = rgb[r[rgba[i]]];
      rgba[i + 1] = rgb[g[rgba[i + 1]]];
      rgba[i + 2] = rgb[b[rgba[i + 2]]];
    }
    return rgba;
  }

  const ColorTools = {
    HSL_BANDS,
    defaultHsl,
    normalizeHsl,
    hasHsl,
    hslKey,
    rgbToHsl,
    applyHslPixel,
    buildHslLut,
    applyHslPixelFast,
    applyHslBuffer,
    defaultCurve,
    normalizeCurve,
    sanitizePts,
    isIdentityPts,
    hasCurve,
    curveKey,
    evalMonotonicSpline,
    buildChannelLut,
    buildAllCurveLuts,
    buildCurveLutsFloat,
    applyCurveLutsToBuffer,
    bakeLut17,
    applyLut17Tetra
  };

  root.AWEngine = root.AWEngine || {};
  root.AWEngine.ColorTools = ColorTools;
  if (typeof module === 'object' && module && module.exports) {
    module.exports = ColorTools;
  }
})(typeof window !== 'undefined' ? window : globalThis);
