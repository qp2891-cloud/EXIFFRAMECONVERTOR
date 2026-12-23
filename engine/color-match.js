/* Aperture World Portrait HD — Pro Clean-Room Color Science & OKLab Optimal Transport Engine
 *
 * Implements:
 *  1. 3x3 Symmetric Jacobi Eigendecomposition -> exact closed-form Monge-Kantorovich Linear
 *     Optimal Transport (Pitie & Kokaram 2007) in perceptual OKLab space:
 *       T_MK = Sigma_s^{-1/2} (Sigma_s^{1/2} Sigma_r Sigma_s^{1/2})^{1/2} Sigma_s^{-1/2}
 *  2. Strictly monotonic OKLab L tone curve (CDF + parametric median/IQR blend) with exact
 *     black (0 -> 0) and white (1 -> 1) anchors and slope clamping to prevent banding/haze.
 *  3. Semantic region-separated stats & transforms (Background <-> Background, Skin <-> Skin,
 *     Hair/Clothes <-> Hair/Clothes) using MediaPipe multi-class masks to eliminate background
 *     color bleed onto skin.
 *  4. 33x33x33 3D LUT generation + 6-simplex Sakamoto Tetrahedral interpolation (faster than
 *     trilinear and zero off-axis neutral crosstalk).
 *
 * Zero external dependencies. 100% browser-local clean-room math.
 * Exposes globalThis.AWEngine.ColorMatch
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(edge0, edge1, x) {
    const d = edge1 - edge0;
    if (Math.abs(d) < 1e-6) return x >= edge1 ? 1 : 0;
    const t = clamp((x - edge0) / d, 0, 1);
    return t * t * (3 - 2 * t);
  }

  function srgbToLin(c) {
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  function linToSrgb(c) {
    return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(Math.max(0, c), 1 / 2.4) - 0.055;
  }

  function rgbToOklab(r, g, b, out) {
    const lr = srgbToLin(r);
    const lg = srgbToLin(g);
    const lb = srgbToLin(b);
    const l = Math.cbrt(Math.max(0, 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb));
    const m = Math.cbrt(Math.max(0, 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb));
    const s = Math.cbrt(Math.max(0, 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb));
    const L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    const A = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    const B = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
    if (out) { out[0] = L; out[1] = A; out[2] = B; return out; }
    return [L, A, B];
  }

  // Smooth OKLab gamut-safe conversion: compresses excess chroma along constant-L/constant-hue ray
  // before hard clipping so saturated highlights & skin never twist hue.
  function oklabToRgb(L, a, b, out) {
    const Lc = clamp(L, 0, 1);
    if (Lc <= 1e-6) {
      if (out) { out[0] = 0; out[1] = 0; out[2] = 0; return out; }
      return [0, 0, 0];
    }
    if (Lc >= 1 - 1e-6 && (a * a + b * b) < 1e-8) {
      if (out) { out[0] = 1; out[1] = 1; out[2] = 1; return out; }
      return [1, 1, 1];
    }

    const toLin = (ca, cb) => {
      const l_ = Lc + 0.3963377774 * ca + 0.2158037573 * cb;
      const m_ = Lc - 0.1055613458 * ca - 0.0638541728 * cb;
      const s_ = Lc - 0.0894841775 * ca - 1.2914855480 * cb;
      const l = l_ * l_ * l_;
      const m = m_ * m_ * m_;
      const s = s_ * s_ * s_;
      return [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
      ];
    };

    let lin = toLin(a, b);
    if (lin[0] < 0 || lin[1] < 0 || lin[2] < 0 || lin[0] > 1 || lin[1] > 1 || lin[2] > 1) {
      // Binary search chroma scale s in [0, 1] along constant-L, constant-hue ray (6 iters -> <1.5% err)
      let lo = 0, hi = 1;
      for (let k = 0; k < 6; k++) {
        const mid = (lo + hi) * 0.5;
        const cand = toLin(a * mid, b * mid);
        if (cand[0] >= 0 && cand[1] >= 0 && cand[2] >= 0 && cand[0] <= 1 && cand[1] <= 1 && cand[2] <= 1) {
          lo = mid;
          lin = cand;
        } else {
          hi = mid;
        }
      }
      if (lo === 0) lin = toLin(0, 0);
    }

    const r = clamp(linToSrgb(lin[0]), 0, 1);
    const g = clamp(linToSrgb(lin[1]), 0, 1);
    const bl = clamp(linToSrgb(lin[2]), 0, 1);
    if (out) { out[0] = r; out[1] = g; out[2] = bl; return out; }
    return [r, g, bl];
  }

  // --- 3x3 Linear Algebra & Symmetric Jacobi Eigendecomposition ---
  // Matrices stored row-major as length-9 Float64Array / Array.
  function mat3Mul(A, B) {
    const C = new Float64Array(9);
    for (let r = 0; r < 3; r++) {
      const r3 = r * 3;
      const a0 = A[r3], a1 = A[r3 + 1], a2 = A[r3 + 2];
      C[r3]     = a0 * B[0] + a1 * B[3] + a2 * B[6];
      C[r3 + 1] = a0 * B[1] + a1 * B[4] + a2 * B[7];
      C[r3 + 2] = a0 * B[2] + a1 * B[5] + a2 * B[8];
    }
    return C;
  }

  function mat3JacobiEigen(symMat) {
    const A = new Float64Array(symMat);
    // Symmetrize defensively
    A[1] = A[3] = 0.5 * (A[1] + A[3]);
    A[2] = A[6] = 0.5 * (A[2] + A[6]);
    A[5] = A[7] = 0.5 * (A[5] + A[7]);
    const V = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    const pairs = [[0, 1], [0, 2], [1, 2]];

    for (let sweep = 0; sweep < 14; sweep++) {
      let maxOff = 0;
      for (let pi = 0; pi < 3; pi++) {
        const p = pairs[pi][0], q = pairs[pi][1];
        const apq = A[p * 3 + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-14) continue;
        const app = A[p * 3 + p];
        const aqq = A[q * 3 + q];
        const tau = (aqq - app) / (2 * apq);
        const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p * 3 + p] = app - t * apq;
        A[q * 3 + q] = aqq + t * apq;
        A[p * 3 + q] = A[q * 3 + p] = 0;

        for (let r = 0; r < 3; r++) {
          if (r !== p && r !== q) {
            const arp = A[r * 3 + p];
            const arq = A[r * 3 + q];
            A[r * 3 + p] = A[p * 3 + r] = c * arp - s * arq;
            A[r * 3 + q] = A[q * 3 + r] = s * arp + c * arq;
          }
          const vrp = V[r * 3 + p];
          const vrq = V[r * 3 + q];
          V[r * 3 + p] = c * vrp - s * vrq;
          V[r * 3 + q] = s * vrp + c * vrq;
        }
      }
      if (maxOff < 1e-13) break;
    }

    return {
      values: [A[0], A[4], A[8]],
      vectors: V // columns are orthonormal eigenvectors
    };
  }

  function mat3SymFunc(symMat, fn) {
    const { values, vectors: V } = mat3JacobiEigen(symMat);
    const d0 = fn(values[0]), d1 = fn(values[1]), d2 = fn(values[2]);
    const out = new Float64Array(9);
    for (let r = 0; r < 3; r++) {
      const vr0 = V[r * 3], vr1 = V[r * 3 + 1], vr2 = V[r * 3 + 2];
      for (let c = 0; c < 3; c++) {
        out[r * 3 + c] = vr0 * d0 * V[c * 3] + vr1 * d1 * V[c * 3 + 1] + vr2 * d2 * V[c * 3 + 2];
      }
    }
    return out;
  }

  /**
   * Computes exact closed-form Monge-Kantorovich Linear Optimal Transport matrix T_MK
   * mapping Gaussian (mu_s, cov_s) -> (mu_r, cov_r) in 3D OKLab space.
   * Applies optical ridge regularization + eigenvalue ratio bounds so low-variance inputs
   * never amplify noise into extreme neon artifacts.
   */
  function computeMongeKantorovich3D(srcDist, refDist, opts) {
    const id = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    if (!srcDist || !refDist || !srcDist.cov || !refDist.cov) {
      return { T: id, muS: [0.5, 0, 0], muR: [0.5, 0, 0], valid: false };
    }
    const epsL = opts?.epsL ?? 1.6e-4;
    const epsC = opts?.epsC ?? 5.0e-5;
    const maxScale = opts?.maxScale ?? 2.05;
    const minScale = opts?.minScale ?? 0.45;

    const Cs = new Float64Array(srcDist.cov);
    const Cr = new Float64Array(refDist.cov);
    Cs[0] += epsL; Cs[4] += epsC; Cs[8] += epsC;
    Cr[0] += epsL; Cr[4] += epsC; Cr[8] += epsC;

    const sSqrt = mat3SymFunc(Cs, v => Math.sqrt(Math.max(1e-7, v)));
    const sInvSqrt = mat3SymFunc(Cs, v => 1 / Math.sqrt(Math.max(1e-7, v)));
    const inner = mat3Mul(mat3Mul(sSqrt, Cr), sSqrt);
    const innerSqrt = mat3SymFunc(inner, v => Math.sqrt(Math.max(1e-10, v)));
    let T = mat3Mul(mat3Mul(sInvSqrt, innerSqrt), sInvSqrt);

    // Clamp singular/eigen scale of symmetric T_MK to prevent noise explosion while preserving exact rotation
    T = mat3SymFunc(T, v => clamp(v, minScale, maxScale));

    // Guard finite values
    for (let i = 0; i < 9; i++) {
      if (!Number.isFinite(T[i])) return { T: id, muS: srcDist.mu, muR: refDist.mu, valid: false };
    }
    return {
      T,
      muS: [srcDist.mu[0], srcDist.mu[1], srcDist.mu[2]],
      muR: [refDist.mu[0], refDist.mu[1], refDist.mu[2]],
      valid: true
    };
  }

  // --- Weighted 3D OKLab Distribution Accumulator ---
  function createDistAcc() {
    return {
      w: 0,
      m0: 0, m1: 0, m2: 0,
      c00: 0, c01: 0, c02: 0, c11: 0, c12: 0, c22: 0
    };
  }

  function addDistSample(acc, L, a, b, wt) {
    if (!(wt > 0)) return;
    acc.w += wt;
    acc.m0 += L * wt; acc.m1 += a * wt; acc.m2 += b * wt;
    acc.c00 += L * L * wt;
    acc.c01 += L * a * wt;
    acc.c02 += L * b * wt;
    acc.c11 += a * a * wt;
    acc.c12 += a * b * wt;
    acc.c22 += b * b * wt;
  }

  function finalizeDist(acc, minWeight) {
    if (!acc || acc.w < (minWeight || 10)) return null;
    const inv = 1 / acc.w;
    const m0 = acc.m0 * inv, m1 = acc.m1 * inv, m2 = acc.m2 * inv;
    const v00 = Math.max(1e-6, acc.c00 * inv - m0 * m0);
    const v01 = acc.c01 * inv - m0 * m1;
    const v02 = acc.c02 * inv - m0 * m2;
    const v11 = Math.max(1e-6, acc.c11 * inv - m1 * m1);
    const v12 = acc.c12 * inv - m1 * m2;
    const v22 = Math.max(1e-6, acc.c22 * inv - m2 * m2);
    return {
      w: acc.w,
      mu: [m0, m1, m2],
      cov: [v00, v01, v02, v01, v11, v12, v02, v12, v22]
    };
  }

  // --- Strictly Monotonic Tone Curve with Exact Black(0) & White(1) Anchors ---
  function buildMonotonicToneCurve(srcCdf, refCdf, bins) {
    const M = bins || (srcCdf?.length || 65);
    const curve = new Float32Array(M);
    if (!srcCdf || !refCdf || srcCdf.length !== M || refCdf.length !== M) {
      for (let i = 0; i < M; i++) curve[i] = i / (M - 1);
      return curve;
    }

    // 1. Continuous piecewise-linear quantile inversion (CDF matching)
    const raw = new Float32Array(M);
    raw[0] = 0;
    raw[M - 1] = 1;
    let j = 0;
    for (let i = 1; i < M - 1; i++) {
      const p = srcCdf[i];
      while (j < M - 1 && refCdf[j] < p) j++;
      if (j === 0) {
        raw[i] = 0;
      } else {
        const p0 = refCdf[j - 1], p1 = refCdf[j];
        const frac = p1 > p0 + 1e-8 ? clamp((p - p0) / (p1 - p0), 0, 1) : 0;
        raw[i] = ((j - 1) + frac) / (M - 1);
      }
    }

    // 2. Compute smooth parametric contrast/midpoint curve from quantiles (Q10, Q50, Q90)
    const quantile = (cdf, q) => {
      for (let k = 0; k < M; k++) {
        if (cdf[k] >= q) {
          if (k === 0) return 0;
          const p0 = cdf[k - 1], p1 = cdf[k];
          const t = p1 > p0 + 1e-8 ? clamp((q - p0) / (p1 - p0), 0, 1) : 0;
          return ((k - 1) + t) / (M - 1);
        }
      }
      return 1;
    };
    const s50 = clamp(quantile(srcCdf, 0.50), 0.12, 0.88);
    const r50 = clamp(quantile(refCdf, 0.50), 0.12, 0.88);
    const sSpan = Math.max(0.12, quantile(srcCdf, 0.90) - quantile(srcCdf, 0.10));
    const rSpan = Math.max(0.12, quantile(refCdf, 0.90) - quantile(refCdf, 0.10));
    const gammaMid = clamp(Math.log(r50) / Math.log(s50), 0.52, 1.95);
    const conRatio = clamp(rSpan / sSpan, 0.65, 1.55);

    const blended = new Float32Array(M);
    blended[0] = 0;
    blended[M - 1] = 1;
    for (let i = 1; i < M - 1; i++) {
      const u = i / (M - 1);
      // Parametric exposure + S-contrast curve anchored strictly at 0 and 1
      const gU = Math.pow(u, gammaMid);
      const paramU = clamp(r50 + (gU - r50) * conRatio, 0, 1);
      // 65% quantile CDF + 35% parametric keeps filmic roll-off while avoiding histogram kinks
      const mix = raw[i] * 0.65 + paramU * 0.35;
      // Smooth endpoint anchor: prevent gray fog near pure black (0) & harsh highlight clip near 1
      const toeAnchor = smoothstep(0.0, 0.09, u);
      const hiAnchor = smoothstep(1.0, 0.93, u);
      const endGuard = toeAnchor * hiAnchor;
      blended[i] = u + (mix - u) * endGuard;
    }

    // 3. Two passes of endpoint-preserving binomial smoothing
    const sm = new Float32Array(blended);
    for (let pass = 0; pass < 2; pass++) {
      const srcA = pass === 0 ? blended : sm;
      const dstA = pass === 0 ? sm : curve;
      dstA[0] = 0;
      dstA[M - 1] = 1;
      for (let i = 1; i < M - 1; i++) {
        dstA[i] = srcA[i - 1] * 0.25 + srcA[i] * 0.50 + srcA[i + 1] * 0.25;
      }
    }

    // 4. Enforce strict monotonicity & bounded derivative (prevents banding & tone inversion)
    const step = 1 / (M - 1);
    const minSlope = 0.28 * step;
    const maxSlope = 2.65 * step;
    curve[0] = 0;
    for (let i = 1; i < M - 1; i++) {
      const lo = curve[i - 1] + minSlope;
      const hi = curve[i - 1] + maxSlope;
      curve[i] = clamp(curve[i], lo, Math.min(1 - (M - 1 - i) * minSlope, hi));
    }
    curve[M - 1] = 1;
    // Backward pass ensures smooth approach into (1, 1) without a final jump
    for (let i = M - 2; i >= 1; i--) {
      if (curve[i] > curve[i + 1] - minSlope) {
        curve[i] = Math.max(0, curve[i + 1] - minSlope);
      }
    }
    curve[0] = 0;
    curve[M - 1] = 1;
    return curve;
  }

  function sampleToneCurve(curve, u) {
    const M = curve.length;
    if (u <= 0) return 0;
    if (u >= 1) return 1;
    const pos = u * (M - 1);
    const i0 = pos | 0;
    const i1 = i0 < M - 1 ? i0 + 1 : M - 1;
    const f = pos - i0;
    return curve[i0] * (1 - f) + curve[i1] * f;
  }

  // --- Bilinear Float32 Mask Sampling (no nearest-neighbor indexing!) ---
  function sampleMaskBilinear(map, mw, mh, px, py, w, h) {
    if (!map || !mw || !mh) return 0;
    const fx = clamp((px + 0.5) * (mw / Math.max(1, w)) - 0.5, 0, mw - 1);
    const fy = clamp((py + 0.5) * (mh / Math.max(1, h)) - 0.5, 0, mh - 1);
    const x0 = fx | 0, y0 = fy | 0;
    const x1 = x0 + 1 < mw ? x0 + 1 : mw - 1;
    const y1 = y0 + 1 < mh ? y0 + 1 : mh - 1;
    const tx = fx - x0, ty = fy - y0;
    const r0 = y0 * mw, r1 = y1 * mw;
    const v0 = map[r0 + x0] * (1 - tx) + map[r0 + x1] * tx;
    const v1 = map[r1 + x0] * (1 - tx) + map[r1 + x1] * tx;
    return v0 * (1 - ty) + v1 * ty;
  }

  // Smooth perceptual skin likelihood in OKLab (used as graceful fallback when no MediaPipe mask exists)
  function oklabSkinLikelihood(L, a, b) {
    if (L < 0.24 || L > 0.94 || a < 0.005 || b < 0.005) return 0;
    const C = Math.hypot(a, b);
    if (C < 0.025 || C > 0.19) return 0;
    const ang = Math.atan2(b, a) * (180 / Math.PI); // healthy skin ~28..64 deg in OKLab
    const dh = Math.abs(ang - 46);
    if (dh > 32) return 0;
    const wAng = Math.exp(-(dh * dh) / (2 * 14 * 14));
    const wC = smoothstep(0.025, 0.055, C) * smoothstep(0.19, 0.13, C);
    const wL = smoothstep(0.24, 0.42, L) * smoothstep(0.94, 0.84, L);
    return clamp(wAng * wC * wL, 0, 1);
  }

  /**
   * Collects OKLab 3D covariance distributions (global, bg, skin, hairClothes) and 65-bin
   * OKLab luminance CDF from RGBA pixels + optional MediaPipe masks / seg alpha / faceBox.
   */
  function analyzeOkLabDistributions(rgba, w, h, opts) {
    const faceBox = opts?.faceBox || null;
    const segD = opts?.segRGBA || null;
    const mc = opts?.multiMasks || null;

    const accGlobal = createDistAcc();
    const accBg = createDistAcc();
    const accSkin = createDistAcc();
    const accHairClothes = createDistAcc();
    const BINS = 65;
    const histL = new Float64Array(BINS);
    const histBgL = new Float64Array(BINS);
    let histBgSum = 0;
    const ok = new Float64Array(3);

    const fx0 = faceBox ? faceBox.x * w : -1;
    const fy0 = faceBox ? faceBox.y * h : -1;
    const fx1 = faceBox ? (faceBox.x + faceBox.w) * w : -1;
    const fy1 = faceBox ? (faceBox.y + faceBox.h) * h : -1;
    const n = w * h;

    for (let py = 0; py < h; py++) {
      const row = py * w;
      for (let px = 0; px < w; px++) {
        const i = (row + px) * 4;
        const r = rgba[i] / 255, g = rgba[i + 1] / 255, b = rgba[i + 2] / 255;
        rgbToOklab(r, g, b, ok);
        const L = ok[0], A = ok[1], B = ok[2];

        addDistSample(accGlobal, L, A, B, 1);
        const lb = clamp(Math.round(L * (BINS - 1)), 0, BINS - 1);
        histL[lb] += 1;

        const fgAlpha = segD ? (segD[i + 3] / 255) : 0;
        const mcBg = mc ? sampleMaskBilinear(mc.bg, mc.w, mc.h, px, py, w, h) : 0;
        const mcSkin = mc ? sampleMaskBilinear(mc.skin, mc.w, mc.h, px, py, w, h) : 0;
        const mcHair = mc ? sampleMaskBilinear(mc.hair, mc.w, mc.h, px, py, w, h) : 0;
        const mcCloth = mc ? sampleMaskBilinear(mc.clothes, mc.w, mc.h, px, py, w, h) : 0;

        const sp = oklabSkinLikelihood(L, A, B);
        const inFace = !!(faceBox && px >= fx0 && px <= fx1 && py >= fy0 && py <= fy1);

        const wSkin = mc
          ? (mcSkin * Math.max(0.35, sp) * (inFace ? 1.2 : 1))
          : ((inFace ? Math.max(sp, L > 0.28 && L < 0.92 ? 0.55 : 0) : (faceBox ? sp * 0.25 : sp)) * (segD ? (0.25 + 0.75 * fgAlpha) : 1));
        if (wSkin > 0.14) addDistSample(accSkin, L, A, B, wSkin);

        const wHC = mc
          ? clamp(mcHair + mcCloth, 0, 1) * (1 - mcSkin * 0.9)
          : (segD ? clamp(fgAlpha * (1 - wSkin * 0.9), 0, 1) : 0);
        if (wHC > 0.18) addDistSample(accHairClothes, L, A, B, wHC);

        const wBg = mc
          ? clamp(mcBg * (1 - mcSkin * 0.95) * (1 - wHC * 0.85), 0, 1)
          : (segD ? clamp((1 - fgAlpha * 0.92) * (1 - sp * 0.45), 0, 1) : clamp(1 - sp * 0.85, 0, 1));
        if (wBg > 0.08) {
          addDistSample(accBg, L, A, B, wBg);
          histBgL[lb] += wBg;
          histBgSum += wBg;
        }
      }
    }

    const okCdf = new Float32Array(BINS);
    const okBgCdf = new Float32Array(BINS);
    let accG = 0, accB = 0;
    const invN = 1 / Math.max(1, n);
    const invBg = histBgSum > 10 ? (1 / histBgSum) : invN;
    for (let k = 0; k < BINS; k++) {
      accG += histL[k];
      okCdf[k] = accG * invN;
      accB += histBgSum > 10 ? histBgL[k] : histL[k];
      okBgCdf[k] = accB * invBg;
    }
    okCdf[BINS - 1] = 1;
    okBgCdf[BINS - 1] = 1;

    return {
      global: finalizeDist(accGlobal, 1),
      bg: finalizeDist(accBg, Math.max(14, n * 0.015)),
      skin: finalizeDist(accSkin, Math.max(14, n * 0.006)),
      hairClothes: finalizeDist(accHairClothes, Math.max(16, n * 0.012)),
      okCdf,
      okBgCdf
    };
  }

  /**
   * Builds a single 3D LUT of size N (default 33x33x33) from a precomputed OKLab MK-OT transform
   * and monotonic luminance curve with exact Black(0,0,0)=0 and White(1,1,1)=1 anchors.
   */
  function buildSingleOkLabOtLut(N, ot, toneCurve, toneW, colorW, opts) {
    const data = new Float32Array(N * N * N * 3);
    const okIn = new Float64Array(3);
    const rgbOut = new Float64Array(3);
    const T = ot.T;
    const ms0 = ot.muS[0], ms1 = ot.muS[1], ms2 = ot.muS[2];
    const mr0 = ot.muR[0], mr1 = ot.muR[1], mr2 = ot.muR[2];
    const skinOt = opts?.skinOt || null;
    const skinProt = clamp(opts?.skinProt ?? 0, 0, 1);
    const chromaCap = opts?.chromaCap ?? 1.0;

    let idx = 0;
    if (toneW <= 1e-6 && colorW <= 1e-6) {
      for (let bi = 0; bi < N; bi++) {
        const b = bi / (N - 1);
        for (let gi = 0; gi < N; gi++) {
          const g = gi / (N - 1);
          for (let ri = 0; ri < N; ri++) {
            data[idx++] = ri / (N - 1);
            data[idx++] = g;
            data[idx++] = b;
          }
        }
      }
      return data;
    }

    for (let bi = 0; bi < N; bi++) {
      const b = bi / (N - 1);
      for (let gi = 0; gi < N; gi++) {
        const g = gi / (N - 1);
        for (let ri = 0; ri < N; ri++) {
          const r = ri / (N - 1);

          // Exact mathematical Black(0,0,0) and White(1,1,1) anchor!
          if (ri === 0 && gi === 0 && bi === 0) {
            data[idx++] = 0; data[idx++] = 0; data[idx++] = 0;
            continue;
          }
          if (ri === N - 1 && gi === N - 1 && bi === N - 1) {
            data[idx++] = 1; data[idx++] = 1; data[idx++] = 1;
            continue;
          }

          rgbToOklab(r, g, b, okIn);
          const L0 = okIn[0], A0 = okIn[1], B0 = okIn[2];

          // Smooth black-toe & specular-white anchor for chromatic shift (zero black fog!)
          const blackToe = smoothstep(0.0, 0.11, L0);
          const whiteRoll = smoothstep(1.0, 0.93, L0);
          const chromaGate = blackToe * whiteRoll;

          // 1. Primary 3D Monge-Kantorovich Optimal Transport in OKLab
          const d0 = L0 - ms0, d1 = A0 - ms1, d2 = B0 - ms2;
          const otL = mr0 + T[0] * d0 + T[1] * d1 + T[2] * d2;
          const otA = mr1 + T[3] * d0 + T[4] * d1 + T[5] * d2;
          const otB = mr2 + T[6] * d0 + T[7] * d1 + T[8] * d2;

          // 2. Monotonic CDF + Parametric Tone Curve (strictly 0->0, 1->1, no inversion)
          const curveL = toneCurve ? sampleToneCurve(toneCurve, L0) : L0;
          // Combine monotonic curve (75%) + subtle OT L coupling (25%, endpoint-anchored) for 3D contrast coherence
          const endAnchor = smoothstep(0.0, 0.08, L0) * smoothstep(1.0, 0.93, L0);
          const targetL = clamp(curveL * 0.78 + clamp(otL, 0, 1) * 0.22, 0, 1);
          let outL = clamp(L0 + (targetL - L0) * toneW * endAnchor, 0, 1);

          let outA = A0 + (otA - A0) * colorW * chromaGate * chromaCap;
          let outB = B0 + (otB - B0) * colorW * chromaGate * chromaCap;

          // 3. Optional fallback skin-to-skin blend inside global LUT (when masks aren't available at runtime)
          if (skinOt && skinOt.valid && skinProt > 0.01) {
            const skLik = oklabSkinLikelihood(L0, A0, B0);
            if (skLik > 0.02) {
              const sT = skinOt.T;
              const sd0 = L0 - skinOt.muS[0], sd1 = A0 - skinOt.muS[1], sd2 = B0 - skinOt.muS[2];
              const sL = skinOt.muR[0] + sT[0] * sd0 + sT[1] * sd1 + sT[2] * sd2;
              const sA = skinOt.muR[1] + sT[3] * sd0 + sT[4] * sd1 + sT[5] * sd2;
              const sB = skinOt.muR[2] + sT[6] * sd0 + sT[7] * sd1 + sT[8] * sd2;
              const mixS = clamp(skLik * (0.45 + 0.55 * skinProt), 0, 1);
              const skTargetL = clamp(L0 + (clamp(sL, 0, 1) - L0) * toneW * 0.85 * endAnchor, 0, 1);
              const skTargetA = A0 + (sA - A0) * colorW * chromaGate * (1 - skinProt * 0.35);
              const skTargetB = B0 + (sB - B0) * colorW * chromaGate * (1 - skinProt * 0.35);
              outL = outL * (1 - mixS) + skTargetL * mixS;
              outA = outA * (1 - mixS) + skTargetA * mixS;
              outB = outB * (1 - mixS) + skTargetB * mixS;
            }
          }

          oklabToRgb(outL, outA, outB, rgbOut);
          data[idx++] = rgbOut[0];
          data[idx++] = rgbOut[1];
          data[idx++] = rgbOut[2];
        }
      }
    }
    return data;
  }

  /**
   * Builds the full Pro Color Match LUT pack:
   *  - Primary 33x33x33 LUT (size 17 during fast live drag, 33 on apply/commit/export)
   *  - Semantic regional LUTs (_bgLut, _skinLut, _hcLut) for zero-bleed mask-guided blending
   */
  function buildColorMatchLutPack(srcStats, refStats, toneAmt, colorAmt, skinProtAmt, name, opts) {
    const N = opts?.fast ? 17 : (opts?.size || 33);
    const regN = opts?.fast ? 17 : 25; // high-precision regional LUTs for semantic mask blend
    const toneW = clamp((toneAmt ?? 68) / 100, 0, 1);
    const colorW = clamp((colorAmt ?? 85) / 100, 0, 1);
    const skinProt = clamp((skinProtAmt ?? 60) / 100, 0, 1);

    const srcOk = srcStats?.okDist;
    const refOk = refStats?.okDist;

    // Primary global/background distribution
    const sMain = srcOk?.bg || srcOk?.global || null;
    const rMain = refOk?.bg || refOk?.global || null;
    const otMain = computeMongeKantorovich3D(sMain, rMain, { maxScale: 2.05, minScale: 0.45 });
    const toneCurveMain = buildMonotonicToneCurve(srcOk?.okCdf, refOk?.okCdf, 65);

    // Dedicated Skin <-> Skin OKLab 3D OT (so skin picks up reference skin warmth/clarity, NOT background hue!)
    const hasSkinPair = !!(srcOk?.skin && refOk?.skin);
    const otSkin = hasSkinPair
      ? computeMongeKantorovich3D(srcOk.skin, refOk.skin, { epsL: 2.5e-4, epsC: 8e-5, maxScale: 1.55, minScale: 0.62 })
      : null;

    // Dedicated Hair/Clothes <-> Hair/Clothes OKLab 3D OT
    const hasHcPair = !!(srcOk?.hairClothes && refOk?.hairClothes);
    const otHc = hasHcPair
      ? computeMongeKantorovich3D(srcOk.hairClothes, refOk.hairClothes, { epsL: 2.2e-4, epsC: 7e-5, maxScale: 1.75, minScale: 0.55 })
      : null;

    // 1. Primary LUT (used directly when no MediaPipe masks exist, and for .cube 33^3 export)
    const mainData = buildSingleOkLabOtLut(N, otMain, toneCurveMain, toneW, colorW, {
      skinOt: otSkin,
      skinProt
    });

    // 2. Semantic Background-only LUT (pure background <-> background without perceptual skin fallback)
    const bgData = (hasSkinPair || hasHcPair)
      ? buildSingleOkLabOtLut(N, otMain, buildMonotonicToneCurve(srcOk?.okBgCdf || srcOk?.okCdf, refOk?.okBgCdf || refOk?.okCdf, 65), toneW, colorW, { skinProt: 0 })
      : null;

    // 3. Semantic Skin-only LUT (pure skin <-> skin, zero background tint contamination!)
    const skinData = hasSkinPair
      ? buildSingleOkLabOtLut(regN, otSkin, toneCurveMain, toneW * (1 - skinProt * 0.55), colorW * (1 - skinProt * 0.75), { skinProt: 0, chromaCap: 0.94 })
      : null;

    // 4. Semantic Hair/Clothes-only LUT
    const hcData = hasHcPair
      ? buildSingleOkLabOtLut(regN, otHc, toneCurveMain, toneW * 0.9, colorW * 0.92, { skinProt: 0 })
      : null;

    return {
      name: '컬러매칭: ' + (name || 'Reference'),
      size: N,
      min: [0, 0, 0],
      max: [1, 1, 1],
      data: mainData,
      engine: 'oklab-mk-ot-33',
      _semantic: (bgData || skinData || hcData) ? {
        bg: bgData ? { size: N, min: [0, 0, 0], max: [1, 1, 1], data: bgData } : null,
        skin: skinData ? { size: regN, min: [0, 0, 0], max: [1, 1, 1], data: skinData } : null,
        hc: hcData ? { size: regN, min: [0, 0, 0], max: [1, 1, 1], data: hcData } : null
      } : null,
      _toneCurve: toneCurveMain,
      _otMain: otMain
    };
  }

  /**
   * 6-Simplex Sakamoto Tetrahedral 3D LUT Interpolation.
   * Reads only 4 corners per voxel (vs 8 for trilinear) and preserves exact neutral gray diagonal
   * with zero off-axis chroma crosstalk.
   */
  function sampleCubeLutTetra(lut, r, g, b, out) {
    const N = lut.size;
    const d = lut.data;
    const maxI = N - 1;
    const N3 = N * 3;
    const NN3 = N * N * 3;
    const m0 = lut.min ? lut.min[0] : 0;
    const m1 = lut.min ? lut.min[1] : 0;
    const m2 = lut.min ? lut.min[2] : 0;
    const s0 = (lut.max ? lut.max[0] : 1) - m0;
    const s1 = (lut.max ? lut.max[1] : 1) - m1;
    const s2 = (lut.max ? lut.max[2] : 1) - m2;

    let nr = (r - m0) / (s0 > 1e-6 ? s0 : 1);
    nr = nr <= 0 ? 0 : nr >= 1 ? maxI : nr * maxI;
    let ng = (g - m1) / (s1 > 1e-6 ? s1 : 1);
    ng = ng <= 0 ? 0 : ng >= 1 ? maxI : ng * maxI;
    let nb = (b - m2) / (s2 > 1e-6 ? s2 : 1);
    nb = nb <= 0 ? 0 : nb >= 1 ? maxI : nb * maxI;

    const r0 = nr | 0, g0 = ng | 0, b0 = nb | 0;
    const r1 = r0 < maxI ? r0 + 1 : maxI;
    const g1 = g0 < maxI ? g0 + 1 : maxI;
    const b1 = b0 < maxI ? b0 + 1 : maxI;

    const fx = nr - r0, fy = ng - g0, fz = nb - b0;
    const b0o = b0 * NN3, b1o = b1 * NN3;
    const g0o = g0 * N3, g1o = g1 * N3;
    const r0o = r0 * 3, r1o = r1 * 3;

    const c000 = b0o + g0o + r0o;
    const c111 = b1o + g1o + r1o;
    let cA, cB, w0, wA, wB, w1;

    if (fx >= fy) {
      if (fy >= fz) {
        // fx >= fy >= fz
        cA = b0o + g0o + r1o; // c100
        cB = b0o + g1o + r1o; // c110
        w0 = 1 - fx; wA = fx - fy; wB = fy - fz; w1 = fz;
      } else if (fx >= fz) {
        // fx >= fz > fy
        cA = b0o + g0o + r1o; // c100
        cB = b1o + g0o + r1o; // c101
        w0 = 1 - fx; wA = fx - fz; wB = fz - fy; w1 = fy;
      } else {
        // fz > fx >= fy
        cA = b1o + g0o + r0o; // c001
        cB = b1o + g0o + r1o; // c101
        w0 = 1 - fz; wA = fz - fx; wB = fx - fy; w1 = fy;
      }
    } else {
      if (fz > fy) {
        // fz > fy > fx
        cA = b1o + g0o + r0o; // c001
        cB = b1o + g1o + r0o; // c011
        w0 = 1 - fz; wA = fz - fy; wB = fy - fx; w1 = fx;
      } else if (fz > fx) {
        // fy >= fz > fx
        cA = b0o + g1o + r0o; // c010
        cB = b1o + g1o + r0o; // c011
        w0 = 1 - fy; wA = fy - fz; wB = fz - fx; w1 = fx;
      } else {
        // fy > fx >= fz
        cA = b0o + g1o + r0o; // c010
        cB = b0o + g1o + r1o; // c110
        w0 = 1 - fy; wA = fy - fx; wB = fx - fz; w1 = fz;
      }
    }

    const v0 = w0 * d[c000]     + wA * d[cA]     + wB * d[cB]     + w1 * d[c111];
    const v1 = w0 * d[c000 + 1] + wA * d[cA + 1] + wB * d[cB + 1] + w1 * d[c111 + 1];
    const v2 = w0 * d[c000 + 2] + wA * d[cA + 2] + wB * d[cB + 2] + w1 * d[c111 + 2];
    const dst = out || [0, 0, 0];
    dst[0] = Number.isFinite(v0) ? (v0 < 0 ? 0 : v0 > 1 ? 1 : v0) : 0;
    dst[1] = Number.isFinite(v1) ? (v1 < 0 ? 0 : v1 > 1 ? 1 : v1) : 0;
    dst[2] = Number.isFinite(v2) ? (v2 < 0 ? 0 : v2 > 1 ? 1 : v2) : 0;
    return dst;
  }

  AW.ColorMatch = {
    rgbToOklab,
    oklabToRgb,
    mat3JacobiEigen,
    computeMongeKantorovich3D,
    buildMonotonicToneCurve,
    sampleToneCurve,
    sampleMaskBilinear,
    oklabSkinLikelihood,
    analyzeOkLabDistributions,
    buildColorMatchLutPack,
    sampleCubeLutTetra
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.ColorMatch;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
