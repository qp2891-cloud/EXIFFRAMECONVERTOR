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

  // Smooth perceptual skin likelihood in OKLab (supports fair/cool porcelain skin up to L=0.975)
  function oklabSkinLikelihood(L, a, b) {
    if (L < 0.22 || L > 0.985 || a < 0.002 || b < -0.004) return 0;
    const C = Math.hypot(a, b);
    if (C < 0.010 || C > 0.20) return 0;
    const ang = Math.atan2(b, a) * (180 / Math.PI); // cool-pink porcelain ~16 deg to warm golden ~74 deg
    const dh = Math.abs(ang - 42);
    if (dh > 40) return 0;
    const wAng = Math.exp(-(dh * dh) / (2 * 18 * 18));
    const wC = smoothstep(0.010, 0.032, C) * smoothstep(0.20, 0.14, C);
    const wL = smoothstep(0.22, 0.38, L) * smoothstep(0.985, 0.91, L);
    return clamp(wAng * wC * wL, 0, 1);
  }

  /**
   * Strictly monotonic Skin-Anchored Tone Curve (0 -> 0, 1 -> 1) driven exclusively by
   * source/reference skin luminance distributions (immune to dark background/clothes area!).
   */
  function buildSkinAnchoredToneCurve(srcSkin, refSkin, bins) {
    const M = bins || 65;
    const curve = new Float32Array(M);
    if (!srcSkin || !refSkin) {
      for (let i = 0; i < M; i++) curve[i] = i / (M - 1);
      return curve;
    }
    const sL = clamp(srcSkin.mu[0], 0.22, 0.92);
    const rL = clamp(refSkin.mu[0], 0.22, 0.93);
    const sSd = Math.sqrt(Math.max(2e-4, srcSkin.cov[0]));
    const rSd = Math.sqrt(Math.max(2e-4, refSkin.cov[0]));
    // Exact power mapping sL -> rL anchored at 0 and 1 (smooth highlight roll-off, zero black lift!)
    const gamma = clamp(Math.log(rL) / Math.log(sL), 0.42, 2.15);
    const conRatio = clamp(rSd / Math.max(0.035, sSd), 0.76, 1.32);

    const raw = new Float32Array(M);
    raw[0] = 0;
    raw[M - 1] = 1;
    for (let i = 1; i < M - 1; i++) {
      const u = i / (M - 1);
      const gU = Math.pow(u, gamma);
      const win = Math.exp(-Math.pow((gU - rL) / 0.28, 2));
      const shaped = clamp(gU + (gU - rL) * (conRatio - 1) * 0.50 * win, 0, 1);
      const endGuard = smoothstep(0.0, 0.055, u) * smoothstep(1.0, 0.96, u);
      raw[i] = u + (shaped - u) * endGuard;
    }

    // One binomial smooth + strict monotonicity enforcement
    curve[0] = 0;
    curve[M - 1] = 1;
    for (let i = 1; i < M - 1; i++) {
      curve[i] = raw[i - 1] * 0.25 + raw[i] * 0.50 + raw[i + 1] * 0.25;
    }
    const step = 1 / (M - 1);
    const minSlope = 0.25 * step;
    const maxSlope = 2.75 * step;
    for (let i = 1; i < M - 1; i++) {
      const lo = curve[i - 1] + minSlope;
      const hi = curve[i - 1] + maxSlope;
      curve[i] = clamp(curve[i], lo, Math.min(1 - (M - 1 - i) * minSlope, hi));
    }
    for (let i = M - 2; i >= 1; i--) {
      if (curve[i] > curve[i + 1] - minSlope) {
        curve[i] = Math.max(0, curve[i + 1] - minSlope);
      }
    }
    curve[0] = 0;
    curve[M - 1] = 1;
    return curve;
  }

  // --- O(N) Separable Box Filter & Edge-Aware Guided Filter (He et al. 2010) ---
  function boxFilter1D(src, dst, tmp, w, h, r) {
    const win = r * 2 + 1;
    const invWin = 1 / win;
    // Horizontal sliding sum
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let dx = -r; dx <= r; dx++) {
        const cx = dx < 0 ? 0 : dx >= w ? w - 1 : dx;
        acc += src[row + cx];
      }
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc * invWin;
        const addX = x + r + 1 < w ? x + r + 1 : w - 1;
        const subX = x - r >= 0 ? x - r : 0;
        acc += src[row + addX] - src[row + subX];
      }
    }
    // Vertical sliding sum
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let dy = -r; dy <= r; dy++) {
        const cy = dy < 0 ? 0 : dy >= h ? h - 1 : dy;
        acc += tmp[cy * w + x];
      }
      for (let y = 0; y < h; y++) {
        dst[y * w + x] = acc * invWin;
        const addY = y + r + 1 < h ? y + r + 1 : h - 1;
        const subY = y - r >= 0 ? y - r : 0;
        acc += tmp[addY * w + x] - tmp[subY * w + x];
      }
    }
  }

  /**
   * Refines low-resolution MediaPipe/SegFormer semantic masks (skin, hair, clothes) against the
   * actual rendered image pixels using an O(N) Edge-Aware Guided Filter so masks snap crisply onto
   * semi-profile face/jaw contours with zero gray halo bleed.
   */
  function refineSemanticMasksGuided(rgba, w, h, mc, opts) {
    if (!rgba || !mc || !w || !h) return null;
    const n = w * h;
    const r = clamp(opts?.radius || Math.round(Math.min(w, h) * 0.0085), 3, 10);
    const eps = opts?.eps ?? 0.0018;

    const I = new Float32Array(n);
    const II = new Float32Array(n);
    const inv255 = 1 / 255;
    for (let i = 0; i < n; i++) {
      const p4 = i * 4;
      const g = (rgba[p4] * 0.299 + rgba[p4 + 1] * 0.587 + rgba[p4 + 2] * 0.114) * inv255;
      I[i] = g;
      II[i] = g * g;
    }

    const tmp = new Float32Array(n);
    const meanI = new Float32Array(n);
    const meanII = new Float32Array(n);
    boxFilter1D(I, meanI, tmp, w, h, r);
    boxFilter1D(II, meanII, tmp, w, h, r);
    const varI = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const v = meanII[i] - meanI[i] * meanI[i];
      varI[i] = (v > 0 ? v : 0) + eps;
    }

    const pBuf = new Float32Array(n);
    const ipBuf = new Float32Array(n);
    const meanP = new Float32Array(n);
    const meanIP = new Float32Array(n);
    const aBuf = new Float32Array(n);
    const bBuf = new Float32Array(n);
    const meanA = new Float32Array(n);
    const meanB = new Float32Array(n);

    const refineOne = (srcArr) => {
      if (!srcArr) return null;
      const mw = mc.w, mh = mc.h;
      for (let py = 0; py < h; py++) {
        const row = py * w;
        for (let px = 0; px < w; px++) {
          const val = sampleMaskBilinear(srcArr, mw, mh, px, py, w, h);
          const idx = row + px;
          pBuf[idx] = val;
          ipBuf[idx] = I[idx] * val;
        }
      }
      boxFilter1D(pBuf, meanP, tmp, w, h, r);
      boxFilter1D(ipBuf, meanIP, tmp, w, h, r);
      for (let i = 0; i < n; i++) {
        const cov = meanIP[i] - meanI[i] * meanP[i];
        const a = cov / varI[i];
        aBuf[i] = a;
        bBuf[i] = meanP[i] - a * meanI[i];
      }
      boxFilter1D(aBuf, meanA, tmp, w, h, r);
      boxFilter1D(bBuf, meanB, tmp, w, h, r);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const q = meanA[i] * I[i] + meanB[i];
        out[i] = q < 0 ? 0 : q > 1 ? 1 : q;
      }
      return out;
    };

    const skin = refineOne(mc.skin);
    const hair = refineOne(mc.hair);
    const clothes = refineOne(mc.clothes);
    return { w, h, skin, hair, clothes, guided: true };
  }

  /**
   * Fast per-pixel OKLab color/luminance affinity gate for contour transition pixels
   * (0.002 < pSkin < 0.998). Prevents residual coarse mask spill across cheek edges
   * without any hard threshold cutoff (continuous C1 transition).
   */
  const _affOk = new Float64Array(3);
  function refineSemanticPixelWeights(r, g, b, pSkin, pHair, pCloth, srcDist, out) {
    let sk = pSkin, hr = pHair, cl = pCloth;
    const sSkin = srcDist?.skin;
    const sBg = srcDist?.bg;
    if (sSkin && sBg && sk > 0.002 && sk < 0.998) {
      rgbToOklab(r, g, b, _affOk);
      const L = _affOk[0], A = _affOk[1], B = _affOk[2];
      const sp = oklabSkinLikelihood(L, A, B);
      const dSk = (L - sSkin.mu[0]) * (L - sSkin.mu[0]) * 1.4
        + (A - sSkin.mu[1]) * (A - sSkin.mu[1]) * 26.0
        + (B - sSkin.mu[2]) * (B - sSkin.mu[2]) * 26.0;
      const dBg = (L - sBg.mu[0]) * (L - sBg.mu[0]) * 1.4
        + (A - sBg.mu[1]) * (A - sBg.mu[1]) * 26.0
        + (B - sBg.mu[2]) * (B - sBg.mu[2]) * 26.0;
      // Soft Bayesian affinity in [0, 1]: 1 = clearly skin, 0 = clearly non-skin background
      const ratio = dBg / Math.max(1e-5, dSk + dBg);
      const colorAff = clamp(ratio * 0.65 + sp * 0.55, 0, 1);
      // Smoothly modulate boundary weight (no hard cutoff!)
      const refinedSk = clamp(sk * (0.18 + 1.15 * colorAff), 0, 1);
      // Push uncertain non-skin spill smoothly out of skin into background
      sk = sk * (1 - 4 * sk * (1 - sk)) + refinedSk * (4 * sk * (1 - sk));
      if (colorAff < 0.22 && sk < 0.65) {
        sk *= smoothstep(0.06, 0.22, colorAff);
      }
    }
    let hc = hr + cl;
    const fgSum = sk + hc;
    if (fgSum > 1) {
      const invF = 1 / fgSum;
      sk *= invF; hr *= invF; cl *= invF; hc = hr + cl;
    }
    const bg = Math.max(0, 1 - (sk + hc));
    out[0] = bg; out[1] = sk; out[2] = hr; out[3] = cl;
    return out;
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
    const histSkinL = new Float64Array(BINS);
    const histHcL = new Float64Array(BINS);
    let histBgSum = 0, histSkinSum = 0, histHcSum = 0;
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

        // Trust MediaPipe/SegFormer skin mask directly (including bright porcelain highlights where C is small!)
        const wSkin = mc
          ? (mcSkin * (0.62 + 0.38 * sp) * (inFace ? 1.25 : 1) * (L > 0.16 ? 1 : 0.15))
          : ((inFace ? Math.max(sp, L > 0.28 && L < 0.96 ? 0.65 : 0) : (faceBox ? sp * 0.25 : sp)) * (segD ? (0.25 + 0.75 * fgAlpha) : 1));
        if (wSkin > 0.14) {
          addDistSample(accSkin, L, A, B, wSkin);
          histSkinL[lb] += wSkin;
          histSkinSum += wSkin;
        }

        const wHC = mc
          ? clamp(mcHair + mcCloth, 0, 1) * (1 - mcSkin * 0.9)
          : (segD ? clamp(fgAlpha * (1 - wSkin * 0.9), 0, 1) : 0);
        if (wHC > 0.18) {
          addDistSample(accHairClothes, L, A, B, wHC);
          histHcL[lb] += wHC;
          histHcSum += wHC;
        }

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
    const okSkinCdf = new Float32Array(BINS);
    const okHcCdf = new Float32Array(BINS);
    let accG = 0, accB = 0, accS = 0, accH = 0;
    const invN = 1 / Math.max(1, n);
    const invBg = histBgSum > 10 ? (1 / histBgSum) : invN;
    const invSk = histSkinSum > 8 ? (1 / histSkinSum) : invN;
    const invHc = histHcSum > 10 ? (1 / histHcSum) : invN;
    for (let k = 0; k < BINS; k++) {
      accG += histL[k];
      okCdf[k] = accG * invN;
      accB += histBgSum > 10 ? histBgL[k] : histL[k];
      okBgCdf[k] = accB * invBg;
      accS += histSkinSum > 8 ? histSkinL[k] : histL[k];
      okSkinCdf[k] = accS * invSk;
      accH += histHcSum > 10 ? histHcL[k] : histL[k];
      okHcCdf[k] = accH * invHc;
    }
    okCdf[BINS - 1] = 1;
    okBgCdf[BINS - 1] = 1;
    okSkinCdf[BINS - 1] = 1;
    okHcCdf[BINS - 1] = 1;

    return {
      global: finalizeDist(accGlobal, 1),
      bg: finalizeDist(accBg, Math.max(14, n * 0.015)),
      skin: finalizeDist(accSkin, Math.max(12, n * 0.004)),
      hairClothes: finalizeDist(accHairClothes, Math.max(16, n * 0.012)),
      okCdf,
      okBgCdf,
      okSkinCdf,
      okHcCdf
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
    const skinCurve = opts?.skinCurve || null;
    const skinProt = clamp(opts?.skinProt ?? 0, 0, 1);
    const chromaCap = opts?.chromaCap ?? 1.0;
    const regionalActive = !!opts?.regionalActive;
    const otLWeight = clamp(opts?.otLWeight ?? 0.25, 0, 1);
    const hiSoftCeil = opts?.hiSoftCeil ?? 0.96;
    const neutralRollOff = !!opts?.neutralRollOff;
    const neutralLo = opts?.neutralLo ?? 0.008;
    const neutralHi = opts?.neutralHi ?? 0.055;
    const neutralFloor = clamp(opts?.neutralFloor ?? 0.10, 0, 1);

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

          // Neutral & Extremes Chroma Roll-off:
          //  - Dark shadows (L0 < 0.20) & bright highlights (L0 > 0.88): smoothly attenuate chroma cast to 0
          //  - Low-chroma neutral surfaces (white car, gray wall, black clothing): attenuate global (dA, dB)
          const blackToe = smoothstep(0.05, 0.22, L0);
          const whiteRoll = smoothstep(0.95, 0.86, L0);
          const extremesGate = blackToe * whiteRoll;
          let neutralGate = 1.0;
          if (neutralRollOff) {
            const C0 = Math.hypot(A0, B0);
            const cRamp = smoothstep(neutralLo, neutralHi, C0);
            const midBand = smoothstep(0.16, 0.28, L0) * smoothstep(0.90, 0.78, L0);
            const effFloor = neutralFloor * midBand;
            neutralGate = effFloor + (1 - effFloor) * cRamp;
          }
          const chromaGate = extremesGate * neutralGate;

          // 1. Primary 3D Monge-Kantorovich Optimal Transport in OKLab
          const d0 = L0 - ms0, d1 = A0 - ms1, d2 = B0 - ms2;
          const otL = mr0 + T[0] * d0 + T[1] * d1 + T[2] * d2;
          const otA = mr1 + T[3] * d0 + T[4] * d1 + T[5] * d2;
          const otB = mr2 + T[6] * d0 + T[7] * d1 + T[8] * d2;

          // 2. Monotonic Tone Curve + OT L coupling (strictly 0->0, 1->1, deep black anchor + porcelain highlight roll-off)
          const curveL = toneCurve ? sampleToneCurve(toneCurve, L0) : L0;
          const darkLAnchor = smoothstep(0.0, 0.09, L0);
          const hiLAnchor = smoothstep(1.0, hiSoftCeil, L0);
          const targetL = clamp(curveL * (1 - otLWeight) + clamp(otL, 0, 1) * otLWeight, 0, 1);
          const endAnchor = (targetL > L0 ? darkLAnchor * darkLAnchor : darkLAnchor) * hiLAnchor;
          let outL = clamp(L0 + (targetL - L0) * toneW * endAnchor, 0, 1);

          let outA = A0 + (otA - A0) * colorW * chromaGate * chromaCap;
          let outB = B0 + (otB - B0) * colorW * chromaGate * chromaCap;

          // 3. Dedicated skin-to-skin blend inside global LUT (when masks aren't active at runtime)
          // Always isolates skin from background hue/darkness and transfers reference skin L + nuance!
          if (skinOt && skinOt.valid) {
            const skLik = oklabSkinLikelihood(L0, A0, B0);
            if (skLik > 0.015) {
              const sT = skinOt.T;
              const sd0 = L0 - skinOt.muS[0], sd1 = A0 - skinOt.muS[1], sd2 = B0 - skinOt.muS[2];
              const sL = skinOt.muR[0] + sT[0] * sd0 + sT[1] * sd1 + sT[2] * sd2;
              const sA = skinOt.muR[1] + sT[3] * sd0 + sT[4] * sd1 + sT[5] * sd2;
              const sB = skinOt.muR[2] + sT[6] * sd0 + sT[7] * sd1 + sT[8] * sd2;
              const skCurveL = skinCurve ? sampleToneCurve(skinCurve, L0) : clamp(sL, 0, 1);
              const skTargetLFull = clamp(skCurveL * 0.55 + clamp(sL, 0, 1) * 0.45, 0, 1);
              // Strong skin isolation from BG even at moderate skinProt, while skinProt moderates shift intensity
              const mixS = clamp(smoothstep(0.02, 0.50, skLik) * (0.72 + 0.28 * skinProt), 0, 1);
              const skToneGain = 1 - skinProt * 0.20;
              const skColGain = 1 - skinProt * 0.34;
              const skChromaCap = regionalActive ? chromaCap : 1.0;
              const skEndAnchor = (skTargetLFull > L0 ? darkLAnchor * darkLAnchor : darkLAnchor) * hiLAnchor;
              const skOutL = clamp(L0 + (skTargetLFull - L0) * toneW * skToneGain * skEndAnchor, 0, 1);
              const skOutA = A0 + (sA - A0) * colorW * extremesGate * skColGain * skChromaCap;
              const skOutB = B0 + (sB - B0) * colorW * extremesGate * skColGain * skChromaCap;
              outL = outL * (1 - mixS) + skOutL * mixS;
              outA = outA * (1 - mixS) + skOutA * mixS;
              outB = outB * (1 - mixS) + skOutB * mixS;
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
   *  - Skin-Anchored Portrait Mode when both source & reference contain skin (prevents dark
   *    backgrounds / black clothes from dragging bright portrait skin & backgrounds down to gray!)
   *  - Primary 33x33x33 LUT (size 17 during fast live drag, 33 on apply/commit/export)
   *  - Semantic regional LUTs (_semantic: bg, skin, hc) for zero-bleed mask-guided blending
   */
  function buildColorMatchLutPack(srcStats, refStats, toneAmt, colorAmt, skinProtAmt, name, opts) {
    const N = opts?.fast ? 17 : (opts?.size || 33);
    const regN = opts?.fast ? 17 : 25;
    const toneW = clamp((toneAmt ?? 75) / 100, 0, 1);
    const colorW = clamp((colorAmt ?? 85) / 100, 0, 1);
    const skinProt = clamp((skinProtAmt ?? 60) / 100, 0, 1);

    const srcOk = srcStats?.okDist;
    const refOk = refStats?.okDist;

    const sMain = srcOk?.bg || srcOk?.global || null;
    const rMain = refOk?.bg || refOk?.global || null;
    const otMain = computeMongeKantorovich3D(sMain, rMain, { maxScale: 2.05, minScale: 0.45 });

    const hasSkinPair = !!(srcOk?.skin && refOk?.skin);
    const otSkin = hasSkinPair
      ? computeMongeKantorovich3D(srcOk.skin, refOk.skin, { epsL: 2.2e-4, epsC: 6.5e-5, maxScale: 1.65, minScale: 0.60 })
      : null;

    const hasHcPair = !!(srcOk?.hairClothes && refOk?.hairClothes);
    const otHc = hasHcPair
      ? computeMongeKantorovich3D(srcOk.hairClothes, refOk.hairClothes, { epsL: 2.2e-4, epsC: 7e-5, maxScale: 1.75, minScale: 0.55 })
      : null;

    // 1. Skin-Anchored Tone Curve (immune to dark backdrop/clothes!) vs Background/Global CDF
    const toneCurveGlobal = buildMonotonicToneCurve(srcOk?.okCdf, refOk?.okCdf, 65);
    const rawBgCurve = buildMonotonicToneCurve(srcOk?.okBgCdf || srcOk?.okCdf, refOk?.okBgCdf || refOk?.okCdf, 65);
    const toneCurveSkin = hasSkinPair ? buildSkinAnchoredToneCurve(srcOk.skin, refOk.skin, 65) : toneCurveGlobal;

    // 2. Dark-Backdrop / Albedo Mismatch Guard (for Portrait-to-Portrait matching)
    // When ref has a dark backdrop/stage/outfit (rBgL << rSkinL) and source has a brighter scene,
    // transfer the reference's color atmosphere & skin luminosity WITHOUT crushing bright backgrounds to dingy gray!
    let bgLumaGuard = 0;
    let otBg = otMain;
    let toneCurveBg = rawBgCurve;
    let toneCurvePrimary = toneCurveGlobal;

    if (hasSkinPair) {
      const sBgL = sMain?.mu?.[0] ?? 0.55;
      const rBgL = rMain?.mu?.[0] ?? 0.55;
      const sSkL = srcOk.skin.mu[0];
      const rSkL = refOk.skin.mu[0];
      const refDarkBackdrop = smoothstep(0.14, 0.36, rSkL - rBgL);
      const bgDrop = smoothstep(0.08, 0.32, sBgL - rBgL);
      bgLumaGuard = clamp(Math.max(refDarkBackdrop * bgDrop, (sBgL > 0.48 && rBgL < 0.38) ? 0.92 : 0), 0, 0.96);

      if (bgLumaGuard > 0.01) {
        // Anchor background target L gently to skin exposure delta so bright BG stays airy & halo-free
        const safeBgMuL = clamp(sBgL + (rSkL - sSkL) * 0.65, 0.12, 0.95);
        const guardedMuL = otMain.muR[0] * (1 - bgLumaGuard) + Math.max(otMain.muR[0], safeBgMuL) * bgLumaGuard;
        const Tbg = new Float64Array(otMain.T);
        // Keep chroma rotation/scale intact while moderating excessive L compression
        Tbg[0] = otMain.T[0] * (1 - bgLumaGuard * 0.45) + 1.0 * (bgLumaGuard * 0.45);
        otBg = {
          T: Tbg,
          muS: otMain.muS.slice(),
          muR: [guardedMuL, otMain.muR[1], otMain.muR[2]],
          valid: otMain.valid
        };

        toneCurveBg = new Float32Array(65);
        for (let i = 0; i < 65; i++) {
          const u = i / 64;
          // Blend guarded BG curve toward Skin-Anchored curve & prevent darkening floor collapse
          const floorL = Math.min(u, toneCurveSkin[i]);
          const liftedBg = Math.max(rawBgCurve[i], floorL * 0.45 + toneCurveSkin[i] * 0.55);
          toneCurveBg[i] = rawBgCurve[i] * (1 - bgLumaGuard) + liftedBg * bgLumaGuard;
        }
        toneCurveBg[0] = 0;
        toneCurveBg[64] = 1;
      }

      // Primary 33^3 LUT uses Skin-Anchored portrait curve so even mask-off / .cube exports stay bright & crisp
      toneCurvePrimary = new Float32Array(65);
      const skW = 0.68 + 0.24 * bgLumaGuard;
      for (let i = 0; i < 65; i++) {
        toneCurvePrimary[i] = toneCurveSkin[i] * skW + toneCurveBg[i] * (1 - skW);
      }
      toneCurvePrimary[0] = 0;
      toneCurvePrimary[64] = 1;
    }

    // 3. Guarded Hair/Clothes LUT (never let black reference clothes crush bright source clothes!)
    let otHcSafe = otHc;
    let toneCurveHc = toneCurveSkin;
    if (hasHcPair) {
      const rawHcCurve = buildMonotonicToneCurve(srcOk?.okHcCdf || srcOk?.okCdf, refOk?.okHcCdf || refOk?.okCdf, 65);
      const sHcL = srcOk.hairClothes.mu[0];
      const rHcL = refOk.hairClothes.mu[0];
      const hcDarkGuard = clamp(smoothstep(0.14, 0.38, sHcL - rHcL) * (rHcL < 0.34 ? 1 : 0.45), 0, 0.92);
      if (hcDarkGuard > 0.01) {
        const safeHcL = clamp(sHcL + (hasSkinPair ? (refOk.skin.mu[0] - srcOk.skin.mu[0]) * 0.55 : 0), 0.12, 0.92);
        otHcSafe = {
          T: new Float64Array(otHc.T),
          muS: otHc.muS.slice(),
          muR: [otHc.muR[0] * (1 - hcDarkGuard) + Math.max(otHc.muR[0], safeHcL) * hcDarkGuard, otHc.muR[1], otHc.muR[2]],
          valid: otHc.valid
        };
      }
      toneCurveHc = new Float32Array(65);
      for (let i = 0; i < 65; i++) {
        toneCurveHc[i] = rawHcCurve[i] * (1 - hcDarkGuard) + toneCurveSkin[i] * hcDarkGuard;
      }
      toneCurveHc[0] = 0;
      toneCurveHc[64] = 1;
    }

    // 4. Build Primary & Semantic LUTs with Neutral/Extremes Roll-off & 6-Region Global Chroma Cap
    const gSrc = srcOk?.global || sMain;
    const srcChromaSpan = gSrc
      ? Math.hypot(gSrc.mu?.[1] || 0, gSrc.mu?.[2] || 0) + Math.sqrt(Math.max(0, (gSrc.cov?.[4] || 0) + (gSrc.cov?.[8] || 0)))
      : 0;
    const srcHasColor = opts?.forceNeutralRollOff === true
      ? true
      : (opts?.neutralRollOff === false ? false : srcChromaSpan > 0.012);
    const regionalActive = !!opts?.regionalActive;
    // When 6-region precision color match is ON, suppress global LUT (dA, dB) shift to <= 35% (0.28)
    // so per-region matching leads cleanly without cellophane double-coating!
    const globalChromaCap = regionalActive
      ? clamp(opts?.globalChromaCap ?? 0.28, 0, 0.35)
      : clamp(opts?.globalChromaCap ?? 1.0, 0, 1.0);

    const mainData = buildSingleOkLabOtLut(N, otBg, toneCurvePrimary, toneW, colorW, {
      skinOt: otSkin,
      skinCurve: toneCurveSkin,
      skinProt,
      chromaCap: globalChromaCap,
      regionalActive,
      neutralRollOff: srcHasColor,
      neutralLo: 0.008,
      neutralHi: 0.055,
      neutralFloor: 0.10,
      otLWeight: hasSkinPair ? 0.30 : 0.25,
      hiSoftCeil: 0.96
    });

    // Semantic Background-only LUT (guarded against dark backdrop darkening + neutral/extremes roll-off)
    const bgData = (hasSkinPair || hasHcPair)
      ? buildSingleOkLabOtLut(N, otBg, toneCurveBg, toneW, colorW, {
          skinProt: 0,
          neutralRollOff: srcHasColor,
          neutralLo: 0.003,
          neutralHi: 0.024,
          neutralFloor: 0.12,
          otLWeight: 0.28,
          hiSoftCeil: 0.96
        })
      : null;

    // Semantic Skin-only LUT: PURE Skin <-> Skin brightness (L) + cool/warm nuance (a, b)
    // Uses toneCurveSkin (100% immune to dark BG/clothes!) & achieves 70~85% tracking at normal sliders!
    const skinToneEff = toneW * (1 - skinProt * 0.18);
    const skinColorEff = colorW * (1 - skinProt * 0.34);
    const skinData = hasSkinPair
      ? buildSingleOkLabOtLut(regN, otSkin, toneCurveSkin, skinToneEff, skinColorEff, {
          skinProt: 0,
          neutralRollOff: false,
          otLWeight: 0.45,
          chromaCap: 0.96,
          hiSoftCeil: 0.97
        })
      : null;

    // Semantic Hair/Clothes-only LUT (with neutral/extremes roll-off to keep black/white clothes clean)
    const hcData = hasHcPair
      ? buildSingleOkLabOtLut(regN, otHcSafe, toneCurveHc, toneW * 0.88, colorW * 0.92, {
          skinProt: 0,
          neutralRollOff: srcHasColor,
          neutralLo: 0.008,
          neutralHi: 0.055,
          neutralFloor: 0.10,
          otLWeight: 0.30,
          hiSoftCeil: 0.96
        })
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
        hc: hcData ? { size: regN, min: [0, 0, 0], max: [1, 1, 1], data: hcData } : null,
        srcDist: { skin: srcOk?.skin || null, bg: srcOk?.bg || null, hc: srcOk?.hairClothes || null }
      } : null,
      _toneCurve: toneCurvePrimary,
      _skinCurve: toneCurveSkin,
      _bgLumaGuard: bgLumaGuard,
      _regionalActive: regionalActive,
      _globalChromaCap: globalChromaCap,
      _neutralRollOff: srcHasColor,
      _otMain: otBg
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
    buildSkinAnchoredToneCurve,
    sampleToneCurve,
    sampleMaskBilinear,
    refineSemanticMasksGuided,
    refineSemanticPixelWeights,
    oklabSkinLikelihood,
    analyzeOkLabDistributions,
    buildColorMatchLutPack,
    sampleCubeLutTetra
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.ColorMatch;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
