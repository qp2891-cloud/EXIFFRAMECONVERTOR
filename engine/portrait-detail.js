/* Aperture World Portrait HD — Hybrid Portrait Detail & YCrCb Fusion Engine (CPU Reference / Fallback)
 * Implements:
 *  - YCrCb luminance-decoupled AI restoration fusion (preserves original/denoised Cb/Cr, prevents color shifts & chromatic halos)
 *  - HLF (High/Low Frequency) skin separation using O(N) edge-preserving guided base (preserves pores & peach fuzz)
 *  - Isotropic multi-scale DoG (8-direction / Gaussian-weighted 3x3 & 5x5) + Scharr edge masking
 *  - Asymmetric halo suppression (sharp dark lashes/brows/strands, tightly damped bright overshoot)
 *  - 3-Zone Eye refinement: sclera / iris-pupil (dark pupil protected) / specular catchlight preservation
 *  - Eyebrow strand refinement, clothing anti-moiré / weave guard, and glasses/accessories protection
 *
 * Exposes globalThis.AWEngine.PortraitDetail
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function _acqF32(n) {
    return AW.BufferPool?.acquireFloat32 ? AW.BufferPool.acquireFloat32(n) : new Float32Array(n);
  }
  function _relF32(a) {
    if (a && AW.BufferPool?.releaseTyped) AW.BufferPool.releaseTyped(a);
  }

  /**
   * Fast O(N) separable box mean for guided filter low-frequency base.
   */
  function boxMean(src, w, h, rad, outBuf) {
    const n = w * h;
    const tmp = _acqF32(n);
    const out = (outBuf && outBuf.length === n) ? outBuf : _acqF32(n);
    const inv = 1 / (2 * rad + 1);

    for (let y = 0; y < h; y++) {
      const ro = y * w;
      let sum = 0;
      for (let x = -rad; x <= rad; x++) {
        sum += src[ro + clamp(x, 0, w - 1)];
      }
      for (let x = 0; x < w; x++) {
        tmp[ro + x] = sum * inv;
        sum += src[ro + clamp(x + rad + 1, 0, w - 1)] - src[ro + clamp(x - rad, 0, w - 1)];
      }
    }
    for (let x = 0; x < w; x++) {
      let sum = 0;
      for (let y = -rad; y <= rad; y++) {
        sum += tmp[clamp(y, 0, h - 1) * w + x];
      }
      for (let y = 0; y < h; y++) {
        out[y * w + x] = sum * inv;
        sum += tmp[clamp(y + rad + 1, 0, h - 1) * w + x] - tmp[clamp(y - rad, 0, h - 1) * w + x];
      }
    }
    _relF32(tmp);
    return out;
  }

  /**
   * Edge-preserving luminance-only guided filter (He et al.) for HLF skin low-frequency separation.
   * Much faster than 3-channel guided filter while keeping color ratios clean.
   */
  function guidedLumaBase(Y, w, h, rad, eps) {
    const n = w * h;
    const YY = _acqF32(n);
    for (let i = 0; i < n; i++) YY[i] = Y[i] * Y[i];
    const mI = boxMean(Y, w, h, rad);
    const mII = boxMean(YY, w, h, rad);
    _relF32(YY);
    const A = _acqF32(n);
    const B = _acqF32(n);
    for (let i = 0; i < n; i++) {
      const varI = Math.max(0, mII[i] - mI[i] * mI[i]);
      const a = varI / (varI + eps);
      A[i] = a;
      B[i] = mI[i] * (1 - a);
    }
    _relF32(mI); _relF32(mII);
    const mA = boxMean(A, w, h, rad);
    const mB = boxMean(B, w, h, rad);
    _relF32(A); _relF32(B);
    const out = _acqF32(n);
    for (let i = 0; i < n; i++) {
      out[i] = mA[i] * Y[i] + mB[i];
    }
    _relF32(mA); _relF32(mB);
    return out;
  }

  /**
   * Converts RGB [0..255] to YCrCb (BT.601 full range).
   */
  function rgbToYCrCb(r, g, b) {
    const Y = 0.299 * r + 0.587 * g + 0.114 * b;
    const Cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128;
    const Cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128;
    return [Y, Cb, Cr];
  }

  function ycrcbToRgb(Y, Cb, Cr) {
    const cb = Cb - 128;
    const cr = Cr - 128;
    return [
      clamp(Math.round(Y + 1.402 * cr), 0, 255),
      clamp(Math.round(Y - 0.344136 * cb - 0.714136 * cr), 0, 255),
      clamp(Math.round(Y + 1.772 * cb), 0, 255)
    ];
  }

  /**
   * YCrCb Luminance-Decoupled AI Fusion:
   *  - Applies AI denoising delta on both Y (weighted by fg/region mask) and Cb/Cr (stronger chroma cleanup!)
   *  - Applies AI HD/SR high-frequency delta STRICTLY on Y (luminance) so skin tones & eye colors never shift!
   *  - Protects eyes, eyebrows, lips, and glasses/accessories from low-res AI warping/smearing.
   */
  function fuseYCrCb(origRGBA, nrRGBA, hdRGBA, w, h, opts) {
    const o = opts || {};
    const PM = AW.PortraitMasks;
    const bgD = clamp((o.nrStrength ?? 80) / 100, 0, 1);
    const aH = clamp((o.hdStrength ?? 70) / 100, 0, 1);
    const fgD = clamp(bgD * ((o.fgRatio ?? 50) / 100), 0, 1);
    const chromaNrBoost = clamp(o.chromaNrBoost ?? 1.25, 1.0, 1.6);
    const isLowResAi = !!o.isLowResAi;
    const mode = o.mode || 'portrait';
    const mc = o.mc || null;
    const segAlpha = o.segAlpha || null; // optional Uint8ClampedArray RGBA (alpha channel = fg)
    const glassesProt = clamp((o.glassesProtect ?? 85) / 100, 0, 1);
    const gStep = Math.max(1, Math.round(w / Math.max(1, o.nrW || w)));
    const facesGeo = PM ? PM.buildFacesGeometry(o.landmarks || null, w, h, 4) : [];

    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const i = (row + x) * 4;
        const or = origRGBA[i], og = origRGBA[i + 1], ob = origRGBA[i + 2];
        const oY = 0.299 * or + 0.587 * og + 0.114 * ob;
        const oCb = -0.168736 * or - 0.331264 * og + 0.5 * ob + 128;
        const oCr = 0.5 * or - 0.418688 * og - 0.081312 * ob + 128;

        const wBg = (mc && PM) ? PM.sampleBilinear(mc.bg, mc.w, mc.h, x, y, w, h) : 0;
        const fg = segAlpha ? (segAlpha[i + 3] / 255) : (mc ? clamp(1 - wBg, 0, 1) : 0);
        let effD = (segAlpha || mc) ? (bgD + (fgD - bgD) * fg) : bgD;
        let effH = aH;

        const wHair = (mc && PM) ? PM.sampleBilinear(mc.hair, mc.w, mc.h, x, y, w, h) : 0;
        const wSkin = (mc && PM) ? PM.sampleBilinear(mc.skin, mc.w, mc.h, x, y, w, h) : 0;
        const wAcc = (mc && PM && (mc.others || mc.glasses))
          ? Math.max(
              mc.others ? PM.sampleBilinear(mc.others, mc.w, mc.h, x, y, w, h) : 0,
              mc.glasses ? PM.sampleBilinear(mc.glasses, mc.w, mc.h, x, y, w, h) : 0
            )
          : 0;

        // Multi-face eye / brow / lip / glasses protection
        let inEye = 0, inBrow = 0, inLip = 0;
        if (PM) {
          for (let f = 0; f < facesGeo.length; f++) {
            const g = facesGeo[f];
            if (PM.inBox(x, y, g.eyeLOut) || PM.inBox(x, y, g.eyeROut)) {
              inEye = 1;
              break;
            }
            if (PM.inBox(x, y, g.browLOut) || PM.inBox(x, y, g.browROut)) {
              inBrow = 0.85;
            }
            if (PM.inBox(x, y, g.lipsOut)) {
              inLip = 0.8;
            }
          }
        }

        if (inEye > 0.01) {
          const dCap = isLowResAi ? 0.12 : 0.55;
          const hCap = isLowResAi ? 0.0 : 0.25;
          effD *= dCap;
          effH *= hCap;
        } else if (inBrow > 0.01) {
          effD *= isLowResAi ? 0.22 : 0.62;
          effH *= isLowResAi ? 0.15 : 0.58;
        } else if (inLip > 0.01) {
          if (isLowResAi) { effD *= 0.35; effH *= 0.28; }
        } else if (mc) {
          if (isLowResAi) {
            effD = clamp(effD * (1 - wHair * 0.62 + wBg * 0.12), 0, 1);
            effH = clamp(effH * (1 - wHair * 0.72 - wSkin * 0.35 - wBg * 0.20), 0, 1);
          } else if (mode === 'portrait') {
            effH = clamp(aH * (1 + wHair * 0.18 - wBg * 0.22 - wSkin * 0.18), 0, 1);
            effD = clamp(effD * (1 - wHair * 0.28 + wBg * 0.12), 0, 1);
          } else if (mode === 'ultra') {
            effH = clamp(aH * (1 + wHair * 0.22 - wBg * 0.12 - wSkin * 0.08), 0, 1);
          } else if (mode === 'natural') {
            effH = clamp(aH * (0.78 - wBg * 0.25 - wSkin * 0.20), 0, 1);
          }
        }

        // Glasses / accessories guard (reduces warping & oversharpening halos on rims/jewelry)
        if (wAcc > 0.22 && glassesProt > 0.01) {
          const accDamp = 1 - clamp((wAcc - 0.22) / 0.52, 0, 1) * glassesProt * 0.65;
          effH *= accDamp;
          effD *= Math.max(0.35, accDamp);
        }

        const nr = nrRGBA ? nrRGBA[i] : or;
        const ng = nrRGBA ? nrRGBA[i + 1] : og;
        const nb = nrRGBA ? nrRGBA[i + 2] : ob;
        const dY = 0.299 * nr + 0.587 * ng + 0.114 * nb;
        const dCb = -0.168736 * nr - 0.331264 * ng + 0.5 * nb + 128;
        const dCr = 0.5 * nr - 0.418688 * ng - 0.081312 * nb + 128;

        const hr = hdRGBA ? hdRGBA[i] : nr;
        const hg = hdRGBA ? hdRGBA[i + 1] : ng;
        const hb = hdRGBA ? hdRGBA[i + 2] : nb;
        const hY = 0.299 * hr + 0.587 * hg + 0.114 * hb;

        // Structure-protected adaptive denoise (edgeAdp_strict: g_low=24, g_span=48, alpha_min=0.48, alpha_max=1.00)
        // Keeps 100% denoised chroma while preserving crisp eyelashes/iris/hair edges (92-100% HF retention)!
        let effDenY = effD;
        let ew = 0;
        if (nrRGBA && o.edgeAdaptiveDenoise !== false && effD > 0.15 && x >= gStep && x < w - gStep && y >= gStep && y < h - gStep) {
          const sx4 = gStep * 4;
          const sy4 = gStep * w * 4;
          const ym1 = 0.299 * nrRGBA[(i - sx4)] + 0.587 * nrRGBA[(i - sx4 + 1)] + 0.114 * nrRGBA[(i - sx4 + 2)];
          const yp1 = 0.299 * nrRGBA[(i + sx4)] + 0.587 * nrRGBA[(i + sx4 + 1)] + 0.114 * nrRGBA[(i + sx4 + 2)];
          const yu1 = 0.299 * nrRGBA[(i - sy4)] + 0.587 * nrRGBA[(i - sy4 + 1)] + 0.114 * nrRGBA[(i - sy4 + 2)];
          const yd1 = 0.299 * nrRGBA[(i + sy4)] + 0.587 * nrRGBA[(i + sy4 + 1)] + 0.114 * nrRGBA[(i + sy4 + 2)];
          const gmag = Math.hypot(yp1 - ym1, yd1 - yu1) * 2.0; // Sobel-scaled approx
          ew = clamp((gmag - 24.0) / 48.0, 0, 1);
          effDenY = effD * (1.0 - ew * 0.52); // 1.00 flat -> 0.48 sharp edges
        }

        // Soft highlight/shadow guard for AI HD luminance delta
        const hdDeltaY = hY - dY;
        const clampedHdDeltaY = clamp(hdDeltaY, -34, 34);

        const outY = oY + effDenY * (dY - oY) + effH * clampedHdDeltaY;
        // P0-4 chroma-fringe fix: reuse edge weight to gate chroma replacement along sharp edges
        const chromaEdgeDamp = ew > 0 ? (isLowResAi ? (1.0 - ew * 0.88) : (1.0 - ew * 0.50)) : 1.0;
        const effC = ((nrRGBA && o.edgeAdaptiveDenoise !== false && bgD > 0.15) ? clamp(Math.max(effD * chromaNrBoost, 0.92), 0, 1) : clamp(effD * chromaNrBoost, 0, 1)) * chromaEdgeDamp;
        let chDCb = dCb - oCb, chDCr = dCr - oCr;
        if (ew > 0.25) {
          const maxChrD = (0.18 + (0.035 - 0.18) * ew) * 255.0;
          chDCb = clamp(chDCb, -maxChrD, maxChrD);
          chDCr = clamp(chDCr, -maxChrD, maxChrD);
        }
        const outCb = oCb + effC * chDCb;
        const outCr = oCr + effC * chDCr;

        const cb = outCb - 128;
        const cr = outCr - 128;
        origRGBA[i] = clamp(Math.round(outY + 1.402 * cr), 0, 255);
        origRGBA[i + 1] = clamp(Math.round(outY - 0.344136 * cb - 0.714136 * cr), 0, 255);
        origRGBA[i + 2] = clamp(Math.round(outY + 1.772 * cb), 0, 255);
      }
    }
  }

  /**
   * 11-Region Hybrid Portrait Detail Pass (CPU parity engine):
   * - Isotropic 8-neighbor Gaussian-weighted DoG high-pass (sharpens 45° eyelashes & hair just as cleanly as 0°/90°)
   * - Scharr edge magnitude mask (prevents amplifying flat-area noise)
   * - HLF skin texture preservation (guided low-freq base calms blotches, high-freq pores restored at highFreqFactor)
   * - 3-Zone Eye LUT/curve: sclera / iris-pupil (dark pupil protected) / specular catchlight unclipped
   * - Eyebrow strand restoration & glasses/accessories protection
   * - Automatic oversharpening attenuation when diagnostics detect pre-existing halos
   */
  function applyHybridPortraitDetail(rgba, w, h, opts) {
    const o = opts || {};
    const PM = AW.PortraitMasks;
    const mc = o.mc || null;
    const landmarks = o.landmarks || null;
    if (!mc && !landmarks) return;

    const sharpenAtten = clamp(o.sharpenAtten ?? 1.0, 0.25, 1.0);
    const eyeAmt = clamp((o.eye ?? 72) / 100, 0, 1) * sharpenAtten;
    const browAmt = clamp((o.eyebrow ?? 58) / 100, 0, 1) * sharpenAtten;
    const irisLift = clamp((o.irisLift ?? 45) / 100, 0, 1);
    const lipAmt = clamp((o.lip ?? 30) / 100, 0, 1) * sharpenAtten;
    const hairAmt = clamp((o.hair ?? 72) / 100, 0, 1) * sharpenAtten;
    const skinProt = clamp((o.skinProt ?? 60) / 100, 0, 1);
    const skinHlfKeep = clamp((o.skinHlf ?? 75) / 100, 0, 1.3);
    const bgCalm = clamp((o.bgCalm ?? 55) / 100, 0, 1);
    const glassesProt = clamp((o.glassesProtect ?? 85) / 100, 0, 1);
    const skinAlreadyRetouched = !!o.skinAlreadyRetouched;

    const faces = PM ? PM.buildFacesGeometry(landmarks, w, h, 4) : [];
    const n = w * h;
    const Y = _acqF32(n);
    let skinLowY = null;
    try {
    for (let i = 0, z = 0; i < n; i++, z += 4) {
      Y[i] = 0.299 * rgba[z] + 0.587 * rgba[z + 1] + 0.114 * rgba[z + 2];
    }

    // Resolution-adaptive isotropic radii
    const minDim = Math.min(w, h);
    const r1 = clamp(Math.round(minDim / 1500), 1, 3);
    const r2 = clamp(Math.round(minDim / 620), 2, 6);
    const pad = r2;
    if (w <= 2 * pad || h <= 2 * pad) return;

    // Optional HLF skin low-frequency base (computed only when skin protection is active)
    if (skinProt > 0.05 && mc) {
      const hlfRad = clamp(Math.round(minDim / 190), 3, 12);
      skinLowY = guidedLumaBase(Y, w, h, hlfRad, 0.0022 * 255 * 255);
    }

    // Build quick per-face spatial query list
    const sampleIso8 = (x, y, r) => {
      const ro = y * w;
      const ru = (y - r) * w;
      const rd = (y + r) * w;
      // 3x3 Gaussian-like weights: center=4, axial=2, diagonal=1 (sum=16; surrounding=12)
      const ax = (Y[ro + x - r] + Y[ro + x + r] + Y[ru + x] + Y[rd + x]) * 2.0;
      const dg = (Y[ru + x - r] + Y[ru + x + r] + Y[rd + x - r] + Y[rd + x + r]);
      return (ax + dg) / 12.0;
    };

    const sampleScharr = (x, y, r) => {
      const ru = (y - r) * w, ro = y * w, rd = (y + r) * w;
      const gx = 3 * (Y[ru + x + r] - Y[ru + x - r]) + 10 * (Y[ro + x + r] - Y[ro + x - r]) + 3 * (Y[rd + x + r] - Y[rd + x - r]);
      const gy = 3 * (Y[rd + x - r] - Y[ru + x - r]) + 10 * (Y[rd + x] - Y[ru + x]) + 3 * (Y[rd + x + r] - Y[ru + x + r]);
      return Math.hypot(gx, gy) / 16.0;
    };

    for (let y = pad; y < h - pad; y++) {
      const row = y * w;
      for (let x = pad; x < w - pad; x++) {
        const idx = row + x;
        const z = idx * 4;
        const r0 = rgba[z], g0 = rgba[z + 1], b0 = rgba[z + 2];
        const y0 = Y[idx];
        const mx = Math.max(r0, g0, b0);
        const hlGuard = mx > 228 ? clamp((252 - mx) / 24, 0.08, 1) : 1;

        // Isotropic multi-scale DoG high-pass (handles 0/45/90/135° equally!)
        const blur1 = sampleIso8(x, y, r1);
        const hp1 = y0 - blur1;
        const scharr1 = sampleScharr(x, y, r1);

        // Region lookup
        const wHair = (mc && PM) ? PM.sampleBilinear(mc.hair, mc.w, mc.h, x, y, w, h) : 0;
        const wSkin = (mc && PM) ? PM.sampleBilinear(mc.skin, mc.w, mc.h, x, y, w, h) : 0;
        const wBg = (mc && PM) ? PM.sampleBilinear(mc.bg, mc.w, mc.h, x, y, w, h) : 0;
        const wCloth = (mc && PM) ? PM.sampleBilinear(mc.clothes, mc.w, mc.h, x, y, w, h) : 0;
        const wAccRaw = (mc && PM && (mc.others || mc.glasses))
          ? Math.max(
              mc.others ? PM.sampleBilinear(mc.others, mc.w, mc.h, x, y, w, h) : 0,
              mc.glasses ? PM.sampleBilinear(mc.glasses, mc.w, mc.h, x, y, w, h) : 0
            )
          : 0;
        const accDamp = (wAccRaw > 0.2 && glassesProt > 0.01)
          ? (1 - clamp((wAccRaw - 0.2) / 0.55, 0, 1) * glassesProt * 0.72)
          : 1.0;

        let deltaY = 0;
        let handledFacePart = false;

        if (PM && faces.length) {
          for (let f = 0; f < faces.length; f++) {
            const fg = faces[f];
            const nearEyeL = PM.inBox(x, y, fg.eyeLOut);
            const nearEyeR = PM.inBox(x, y, fg.eyeROut);
            if (nearEyeL || nearEyeR) {
              const blur2 = sampleIso8(x, y, r2);
              const hp2 = y0 - blur2;
              const scharr2 = sampleScharr(x, y, r2);
              const insideEye =
                (nearEyeL && PM.ptInPoly(x, y, fg.eyeL)) ||
                (nearEyeR && PM.ptInPoly(x, y, fg.eyeR));
              const ic = nearEyeL ? fg.irisL : fg.irisR;
              const irisDist = ic ? Math.hypot(x - ic.cx, y - ic.cy) / ic.r : 99;

              // Specular catchlight preservation (real bright peak inside iris/eye: keep crisp, zero halo washout!)
              const isCatchlight = insideEye && y0 > 205 && hp1 > 8;
              if (isCatchlight) {
                deltaY += clamp(hp1 * 0.14 * eyeAmt, 0, 5);
                handledFacePart = true;
                break;
              }

              // Eyelash / lid contour band (strong isotropic edge outside sclera center)
              if (eyeAmt > 0.01) {
                const scleraDamp = (insideEye && irisDist > 1.08 && y0 > 170) ? clamp((238 - y0) / 68, 0.12, 0.55) : 1.0;
                const abs1 = Math.abs(hp1), abs2 = Math.abs(hp2);
                if (abs1 > 2.6 && scharr1 > 6.5) {
                  const g1 = (abs1 - 2.6) / (abs1 - 2.6 + 3.8);
                  const posDamp = hp1 > 0 ? 0.48 : 0.96; // asymmetric: crisp dark lashes, restrained bright halo
                  deltaY += hp1 * (0.26 + eyeAmt * 0.56) * g1 * scleraDamp * posDamp;
                }
                if (abs2 > 3.6 && scharr2 > 9.5) {
                  const g2 = (abs2 - 3.6) / (abs2 - 3.6 + 5.2);
                  const posDamp = hp2 > 0 ? 0.42 : 0.90;
                  deltaY += hp2 * (0.14 + eyeAmt * 0.34) * g2 * scleraDamp * posDamp;
                }
              }

              // 3-Zone Eye Refinement:
              //  - Pupil core (r < 0.38 & dark): strictly preserved pure black!
              //  - Iris ring (0.38..1.05): fiber contrast lift without milky haze
              //  - Limbal ring (0.95..1.10): subtle crisp dark definition
              if (insideEye && irisLift > 0.01) {
                if (irisDist < 0.38 && y0 < 40) {
                  // Protect deep pupil black
                  deltaY = Math.min(deltaY, 0);
                } else if (irisDist >= 0.34 && irisDist <= 1.06 && y0 > 16 && y0 < 145) {
                  const irisW = clamp((y0 - 16) / 18, 0, 1) * clamp((145 - y0) / 40, 0, 1);
                  const fiberTex = hp2 > 0 ? hp2 * irisLift * 0.62 : hp2 * irisLift * 0.18;
                  const gentleLift = irisLift * 0.08 * irisW * Math.max(0, 118 - y0) * (hp2 > -1.5 ? 1 : 0.2);
                  deltaY += (fiberTex + gentleLift) * irisW;
                }
                if (irisDist >= 0.92 && irisDist <= 1.12 && hp2 < -3.0 && y0 < 105) {
                  deltaY += hp2 * irisLift * 0.16; // subtle limbal definition
                }
              }

              deltaY = clamp(deltaY * accDamp, -18, 14);
              handledFacePart = true;
              break;
            }

            // Eyebrow individual strand restoration (new in v2!)
            const nearBrowL = PM.inBox(x, y, fg.browLOut) && PM.ptInPoly(x, y, fg.browL);
            const nearBrowR = PM.inBox(x, y, fg.browROut) && PM.ptInPoly(x, y, fg.browR);
            if ((nearBrowL || nearBrowR) && browAmt > 0.01) {
              const abs1 = Math.abs(hp1);
              if (abs1 > 2.4 && scharr1 > 6.0) {
                const gb = (abs1 - 2.4) / (abs1 - 2.4 + 4.0);
                const posDamp = hp1 > 0 ? 0.50 : 0.94;
                deltaY += clamp(hp1 * (0.20 + browAmt * 0.48) * gb * posDamp * accDamp, -14, 10);
              }
              handledFacePart = true;
              break;
            }

            // Lip & teeth boundary crispness
            if (PM.inBox(x, y, fg.lipsOut) && PM.ptInPoly(x, y, fg.lips)) {
              if (lipAmt > 0.01) {
                const blur2 = sampleIso8(x, y, r2);
                const hp2 = y0 - blur2;
                const abs1 = Math.abs(hp1), abs2 = Math.abs(hp2);
                let dLip = 0;
                if (abs1 > 2.6 && scharr1 > 6.5) {
                  dLip += hp1 * (lipAmt * 0.56) * ((abs1 - 2.6) / (abs1 - 2.6 + 4.2)) * (hp1 > 0 ? 0.52 : 0.88);
                }
                if (abs2 > 3.6 && Math.abs(hp2) > 3.6) {
                  dLip += hp2 * (lipAmt * 0.30) * ((abs2 - 3.6) / (abs2 - 3.6 + 5.5)) * (hp2 > 0 ? 0.46 : 0.82);
                }
                deltaY += clamp(dLip, -14, 11);
              }
              handledFacePart = true;
              break;
            }
          }
        }

        if (!handledFacePart) {
          // Hair strand isotropic multi-scale restoration
          if (hairAmt > 0.01 && wHair > 0.22 && y0 > 8 && y0 < 238) {
            const blur2 = sampleIso8(x, y, r2);
            const hp2 = y0 - blur2;
            const scharr2 = sampleScharr(x, y, r2);
            if (scharr1 > 8.0 || scharr2 > 11.0) {
              const fg1 = clamp((scharr1 - 8.0) / 14, 0, 1);
              const fg2 = clamp((scharr2 - 11.0) / 18, 0, 1);
              const abs1 = Math.abs(hp1), abs2 = Math.abs(hp2);
              let dH = 0;
              if (abs1 > 2.6) dH += hp1 * (0.22 + hairAmt * 0.52) * fg1 * ((abs1 - 2.6) / (abs1 - 2.6 + 4.0)) * (hp1 > 0 ? 0.52 : 0.92);
              if (abs2 > 3.6) dH += hp2 * (0.12 + hairAmt * 0.30) * fg2 * ((abs2 - 3.6) / (abs2 - 3.6 + 5.0)) * (hp2 > 0 ? 0.48 : 0.88);
              deltaY += clamp(dH * Math.min(1, wHair * 1.25) * accDamp, -18, 14);
            } else if (scharr1 < 5.0 && Math.abs(hp1) < 3.8 && skinProt > 0.01) {
              deltaY -= hp1 * 0.12 * wHair;
            }
          }

          // Skin HLF frequency separation (preserves pores/peach fuzz while calming low-freq residual blotch/noise)
          if (skinProt > 0.01 && wSkin > 0.32 && wHair < 0.35) {
            if (skinLowY) {
              const highF = y0 - skinLowY[idx]; // original fine pores/texture!
              const lowDiff = skinLowY[idx] - y0;
              // Calm only flat mid-noise in low variance zones; preserve real pore texture at skinHlfKeep
              const isFlatNoise = scharr1 < 9.5 && Math.abs(hp1) < 5.5;
              const retouchDamp = skinAlreadyRetouched ? 0.35 : 0.78;
              if (isFlatNoise) {
                const flatW = clamp((9.5 - scharr1) / 6.5, 0, 1);
                deltaY -= hp1 * 0.24 * retouchDamp * skinProt * flatW * wSkin;
              } else {
                // Gently reinforce preserved micro-texture without creating plastic smoothing or harsh noise
                const targetY = skinLowY[idx] + highF * clamp(skinHlfKeep, 0.75, 1.25);
                deltaY += clamp((targetY - y0) * 0.22 * wSkin * accDamp, -5, 5);
                void lowDiff;
              }
            }
          }

          // Clothing fabric weave gentle preservation (avoid moiré overshoot!)
          if (wCloth > 0.45 && scharr1 > 10 && Math.abs(hp1) > 3.2 && sharpenAtten > 0.4) {
            const abs1 = Math.abs(hp1);
            const gC = (abs1 - 3.2) / (abs1 - 3.2 + 5.5);
            deltaY += clamp(hp1 * 0.16 * gC * (hp1 > 0 ? 0.5 : 0.85) * accDamp, -8, 6);
          }

          // Background flat residual noise calm
          if (bgCalm > 0.01 && wBg > 0.55 && scharr1 < 7.5 && Math.abs(hp1) < 5.0) {
            const flatW = clamp((7.5 - scharr1) / 5.5, 0, 1);
            deltaY -= hp1 * 0.20 * bgCalm * flatW * wBg;
          }
        }

        if (Math.abs(deltaY) > 0.15) {
          const dY = deltaY * hlGuard;
          if (dY > 0 && y0 > 15) {
            const sc = clamp((y0 + dY) / y0, 1, 1.30);
            rgba[z] = clamp(Math.round(r0 + (r0 * sc - r0) * 0.60 + dY * 0.40), 0, 255);
            rgba[z + 1] = clamp(Math.round(g0 + (g0 * sc - g0) * 0.60 + dY * 0.40), 0, 255);
            rgba[z + 2] = clamp(Math.round(b0 + (b0 * sc - b0) * 0.60 + dY * 0.40), 0, 255);
          } else {
            rgba[z] = clamp(Math.round(r0 + dY), 0, 255);
            rgba[z + 1] = clamp(Math.round(g0 + dY), 0, 255);
            rgba[z + 2] = clamp(Math.round(b0 + dY), 0, 255);
          }
        }
      }
    }
    } finally {
      _relF32(Y);
      if (skinLowY) _relF32(skinLowY);
    }
  }

  AW.PortraitDetail = {
    rgbToYCrCb,
    ycrcbToRgb,
    guidedLumaBase,
    fuseYCrCb,
    applyHybridPortraitDetail
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.PortraitDetail;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
