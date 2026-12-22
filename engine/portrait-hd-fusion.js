/* Aperture World Portrait HD — Phase 8: 8-Region Anatomical Portrait HD Fusion Engine
 *
 * Replaces Phase 4's overly conservative diff_low suppressor with:
 *   1. Hue-locked luminance detail injection (keeps true iris/skin/lip color; never turns green eyes blue!)
 *   2. Sharpness-asymmetric protection (protects ALREADY-CRISP moles/scars/glasses/beard strands,
 *      while NEVER damping detail recovery on genuinely blurred/low-res regions!)
 *   3. Yaw / pose & input-sharpness adaptive gate (prevents profile smoothing on side-profile high-ISO photos)
 *   4. Independent 8-region anatomical controls + 3 curated profiles:
 *      - natural     : identity & natural texture priority
 *      - portrait_hd : crisp iris/lash/brow/hair while keeping natural pores
 *      - ultra_hd    : aggressive Evoto-grade perceived crispness + optional gentle skin smoothing
 *
 * Metadata explicitly separates recovered base pixels vs estimated generative detail ("추정 디테일").
 * Exposes globalThis.AWEngine.PortraitHdFusion
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const PROFILES = {
    natural: {
      id: 'natural',
      label: 'Natural',
      desc: '원본 충실도 · 정체성 · 모공 보존 우선',
      iris: 42,
      catchlight: 28,
      lash: 48,
      brow: 40,
      hair: 38,
      lips: 32,
      skinPore: 90,
      skinSmooth: 0,
      beardContour: 92,
      lowFreqMax: 0.25,
      chromaMax: 0.10,
      contrastBoost: 0.08
    },
    portrait_hd: {
      id: 'portrait_hd',
      label: 'Portrait HD',
      desc: '정체성 유지 + 홍채·속눈썹·눈썹·모발 선명 디테일 강화',
      iris: 78,
      catchlight: 55,
      lash: 84,
      brow: 72,
      hair: 68,
      lips: 58,
      skinPore: 78,
      skinSmooth: 12,
      beardContour: 85,
      lowFreqMax: 0.52,
      chromaMax: 0.14,
      contrastBoost: 0.18
    },
    ultra_hd: {
      id: 'ultra_hd',
      label: 'Ultra HD',
      desc: 'Evoto AI Lab급 체감 선명도 목표 · 적극적 생성형 디테일 + 선택적 피부 보정',
      iris: 95,
      catchlight: 78,
      lash: 98,
      brow: 88,
      hair: 86,
      lips: 78,
      skinPore: 45,
      skinSmooth: 42,
      beardContour: 72,
      lowFreqMax: 0.72,
      chromaMax: 0.18,
      contrastBoost: 0.30
    }
  };

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

  function gaussEll(x, y, cx, cy, rx, ry) {
    const dx = (x - cx) / rx, dy = (y - cy) / ry;
    return Math.exp(-0.5 * (dx * dx + dy * dy));
  }

  function blurFloatPlane(src, w, h, radius) {
    const r = Math.max(1, Math.round(radius));
    const tmp = new Float32Array(w * h);
    const dst = new Float32Array(w * h);
    const win = r * 2 + 1;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += src[row + clamp(k, 0, w - 1)];
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc / win;
        acc += src[row + clamp(x + r + 1, 0, w - 1)] - src[row + clamp(x - r, 0, w - 1)];
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) acc += tmp[clamp(k, 0, h - 1) * w + x];
      for (let y = 0; y < h; y++) {
        dst[y * w + x] = acc / win;
        acc += tmp[clamp(y + r + 1, 0, h - 1) * w + x] - tmp[clamp(y - r, 0, h - 1) * w + x];
      }
    }
    return dst;
  }

  /**
   * Estimate yaw asymmetry ratio from 5-pt landmarks [eyeL, eyeR, nose, mouthL, mouthR].
   * Frontal ~ 0.00..0.15; 3/4 ~ 0.18..0.34; extreme side-profile >= 0.38.
   */
  function estimateYawRatio(kps5) {
    if (!kps5 || kps5.length < 3) return 0;
    const iod = Math.hypot(kps5[1][0] - kps5[0][0], kps5[1][1] - kps5[0][1]) + 1e-5;
    const dL = Math.hypot(kps5[2][0] - kps5[0][0], kps5[2][1] - kps5[0][1]);
    const dR = Math.hypot(kps5[2][0] - kps5[1][0], kps5[2][1] - kps5[1][1]);
    return clamp(Math.abs(dL - dR) / iod, 0, 1);
  }

  /**
   * 8-region anatomical hue-locked multi-scale fusion on aligned square RGBA buffer (W=H=512 or 1024).
   * Returns { rgba: Uint8ClampedArray, meta: { profile, yawRatio, poseGate, estimatedDetail: true } }.
   */
  function fuseAnatomical(baseRGBA, genRGBA, size, profileKey, overrides, kps5Orig) {
    const W = size || 512, H = size || 512, N = W * H;
    const sc = W / 512;
    const basePr = PROFILES[profileKey] || PROFILES.portrait_hd;
    const p = Object.assign({}, basePr, overrides || {});

    const wIris = clamp((p.iris ?? 78) / 100, 0, 1);
    const wCatch = clamp((p.catchlight ?? 55) / 100, 0, 1);
    const wLash = clamp((p.lash ?? 84) / 100, 0, 1);
    const wBrow = clamp((p.brow ?? 72) / 100, 0, 1);
    const wHair = clamp((p.hair ?? 68) / 100, 0, 1);
    const wLips = clamp((p.lips ?? 58) / 100, 0, 1);
    const skinPoreKeep = clamp((p.skinPore ?? 78) / 100, 0, 1);
    const skinSmooth = clamp((p.skinSmooth ?? 12) / 100, 0, 1);
    const beardProt = clamp((p.beardContour ?? 85) / 100, 0, 1);
    const lowMax = clamp(p.lowFreqMax ?? 0.52, 0.1, 0.85);
    const chrMax = clamp(p.chromaMax ?? 0.14, 0.04, 0.28);
    const cBoost = clamp(p.contrastBoost ?? 0.18, 0, 0.45);

    // Pose/yaw adaptive safety gate (keeps side-profile noses/beards authentic!)
    const yawRatio = estimateYawRatio(kps5Orig);
    const poseGate = (p.ignorePoseGate)
      ? 1.0
      : clamp(1.0 - Math.max(0, yawRatio - 0.28) / 0.24, 0.28, 1.0);

    const bY = new Float32Array(N), bCb = new Float32Array(N), bCr = new Float32Array(N);
    const gY = new Float32Array(N), gCb = new Float32Array(N), gCr = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const z = i * 4;
      const br = baseRGBA[z], bg = baseRGBA[z + 1], bb = baseRGBA[z + 2];
      bY[i] = 0.299 * br + 0.587 * bg + 0.114 * bb;
      bCb[i] = -0.168736 * br - 0.331264 * bg + 0.5 * bb;
      bCr[i] = 0.5 * br - 0.418688 * bg - 0.081312 * bb;

      const gr = genRGBA[z], gg = genRGBA[z + 1], gb = genRGBA[z + 2];
      gY[i] = 0.299 * gr + 0.587 * gg + 0.114 * gb;
      gCb[i] = -0.168736 * gr - 0.331264 * gg + 0.5 * gb;
      gCr[i] = 0.5 * gr - 0.418688 * gg - 0.081312 * gb;
    }

    const r1 = Math.max(1, Math.round(1.6 * sc));
    const r2 = Math.max(3, Math.round(5.5 * sc));
    const bS1 = blurFloatPlane(bY, W, H, r1);
    const gS1 = blurFloatPlane(gY, W, H, r1);
    const bS2 = blurFloatPlane(bY, W, H, r2);
    const gS2 = blurFloatPlane(gY, W, H, r2);

    // Local gradient for sharpness-asymmetric protection (protects moles/glasses/beard!)
    const out = new Uint8ClampedArray(N * 4);
    const c = 256 * sc;
    const lx = 193 * sc, rx = 319 * sc, ey = 240 * sc;
    const by = 200 * sc, ntx = 257 * sc, ly = 371 * sc;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const z = i * 4;

        // 8-region anatomical masks (canonical FFHQ coordinates scaled by W/512)
        const dEL = Math.hypot(x - lx, y - ey) / (21 * sc);
        const dER = Math.hypot(x - rx, y - ey) / (21 * sc);
        const dEyeMin = Math.min(dEL, dER);

        const mIris = clamp((dEyeMin >= 0.32 && dEyeMin <= 1.15) ? (1 - Math.abs(dEyeMin - 0.72) / 0.48) : 0, 0, 1);
        const mPupilCore = clamp(1 - dEyeMin / 0.36, 0, 1);
        const isBrightSpec = bY[i] > 185 ? 1 : clamp((bY[i] - 145) / 40, 0, 1);
        const mCatch = mPupilCore * isBrightSpec;

        const mLashL = gaussEll(x, y, lx, ey - 11 * sc, 31 * sc, 10 * sc) + gaussEll(x, y, lx, ey + 13 * sc, 27 * sc, 7 * sc);
        const mLashR = gaussEll(x, y, rx, ey - 11 * sc, 31 * sc, 10 * sc) + gaussEll(x, y, rx, ey + 13 * sc, 27 * sc, 7 * sc);
        const mLash = clamp(Math.max(mLashL, mLashR), 0, 1);

        const mBrow = clamp(Math.max(gaussEll(x, y, lx, by, 44 * sc, 13 * sc), gaussEll(x, y, rx, by, 44 * sc, 13 * sc)), 0, 1);
        const mLips = gaussEll(x, y, ntx, ly, 49 * sc, 23 * sc);
        const mBeard = clamp(Math.max(
          gaussEll(x, y, ntx, 430 * sc, 118 * sc, 62 * sc),
          gaussEll(x, y, ntx, 344 * sc, 56 * sc, 16 * sc)
        ), 0, 1);

        const oval = clamp(1 - Math.max(0, Math.hypot((x - c) / (198 * sc), (y - 268 * sc) / (228 * sc)) - 0.70) / 0.28, 0, 1);
        const mHair = clamp(Math.max((180 * sc - y) / (58 * sc), (Math.abs(x - c) - 138 * sc) / (56 * sc)), 0, 1) * oval;

        // Sharpness-asymmetric guard: compute 1-step base vs gen gradient magnitude
        let guard = 1.0;
        let bGrad = 0;
        if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
          bGrad = Math.hypot(bY[i + 1] - bY[i - 1], bY[i + W] - bY[i - W]);
          const gGrad = Math.hypot(gY[i + 1] - gY[i - 1], gY[i + W] - gY[i - W]);
          // If base is ALREADY sharp (>30) and gen is softer (<65% of base), protect real detail (beard/moles/glasses!)
          if (bGrad > 30 && gGrad < bGrad * 0.65) {
            const drop = clamp((bGrad - gGrad) / 60, 0, 0.75);
            guard = 1.0 - drop * (0.6 + 0.4 * mBeard * beardProt);
          }
        }

        // Skin base weight (decoupled from pore retention & optional skin smoothing!)
        // P0-1 fix: lock flat smooth skin low/mid bands to optical base so VQGAN 16/32px stripes never leak onto cheeks!
        const featUnion = Math.max(mIris, mLash, mBrow, mLips, mHair);
        const mSkin = clamp((1 - featUnion) * oval, 0, 1);
        const flatSkinLock = (mSkin > 0.25 && bGrad < 18) ? clamp((18 - bGrad) / 12, 0, 1) * mSkin : 0;
        const skinLeakDamp = 1.0 - flatSkinLock * (skinSmooth > 0.05 ? 0.55 : 0.90);
        let wHi = (0.20 + (1 - skinPoreKeep) * 0.30 + skinSmooth * 0.20) * skinLeakDamp;
        let wMid = (0.14 + skinSmooth * 0.48) * skinLeakDamp;
        let wLow = (skinSmooth * 0.32) * (1.0 - flatSkinLock * 0.65);

        // Region-specific active weights (strong crisp recovery on eyes/lashes/brows/lips/hair!)
        const take = (m, wt, midScale, lowScale) => {
          if (m > 0.02) {
            wHi = Math.max(wHi, m * wt);
            wMid = Math.max(wMid, m * wt * midScale);
            wLow = Math.max(wLow, m * wt * lowScale);
          }
        };
        take(mHair, wHair, 0.85, lowMax * 0.55);
        take(mLips, wLips, 0.78, lowMax * 0.50);
        take(mBrow, wBrow, 0.88, lowMax * 0.65);
        take(mLash, wLash, 0.94, lowMax * 0.88);
        take(mIris, wIris, 0.96, lowMax * 0.92);

        // Protect real beard / jaw contour where texture is strong
        if (mBeard > 0.1 && bGrad > 18) {
          const bKeep = mBeard * beardProt * clamp((bGrad - 16) / 36, 0, 0.82);
          wHi *= (1 - bKeep * 0.75);
          wMid *= (1 - bKeep * 0.85);
          wLow *= (1 - bKeep * 0.90);
        }

        // Protect pupil core darkness & real catchlight peak (never distort gaze or invent fake catchlights)
        if (mPupilCore > 0.15) {
          const pc = mPupilCore * (1 - wCatch * 0.4);
          wLow *= (1 - pc * 0.82);
          wMid *= (1 - pc * 0.55);
        }

        // Apply outer oval feather, sharpness-asymmetric guard & pose/yaw gate
        const scaleAll = oval * guard * poseGate;
        wHi = clamp(wHi * scaleAll, 0, 0.98);
        wMid = clamp(wMid * scaleAll, 0, 0.96);
        wLow = clamp(wLow * scaleAll, 0, lowMax);

        const bHi = bY[i] - bS1[i], gHi = gY[i] - gS1[i];
        const bMid = bS1[i] - bS2[i], gMid = gS1[i] - gS2[i];

        let oY = (bS2[i] * (1 - wLow) + gS2[i] * wLow)
          + (bMid * (1 - wMid) + gMid * wMid)
          + (bHi * (1 - wHi) + gHi * wHi);

        // Targeted micro-contrast boost ONLY inside iris ring, lashes, brows & catchlight highlight
        const detBoostMask = clamp(Math.max(mIris * wIris, mLash * wLash, mBrow * wBrow * 0.65, mCatch * wCatch), 0, 1) * scaleAll;
        if (detBoostMask > 0.02 && cBoost > 0) {
          const hfNow = oY - bS1[i];
          oY += hfNow * (cBoost * 0.9 * detBoostMask);
        }

        // Crisp specular catchlight clarity boost on genuine base catchlight peaks only
        if (mCatch > 0.1 && wCatch > 0.05) {
          oY += Math.max(0, bY[i] - bS1[i]) * (0.35 * wCatch * mCatch * oval);
        }

        // Hue-locked chroma transfer: strictly clamps Cb/Cr delta to preserve true green/brown iris & skin tone!
        const wChr = clamp(Math.max(mLips * 0.16, mSkin * skinSmooth * 0.25) * scaleAll, 0, chrMax);
        const dCb = clamp(gCb[i] - bCb[i], -14, 14);
        const dCr = clamp(gCr[i] - bCr[i], -14, 14);
        const oCb = bCb[i] + dCb * wChr;
        const oCr = bCr[i] + dCr * wChr;

        out[z] = clamp(Math.round(oY + 1.402 * oCr), 0, 255);
        out[z + 1] = clamp(Math.round(oY - 0.344136 * oCb - 0.714136 * oCr), 0, 255);
        out[z + 2] = clamp(Math.round(oY + 1.772 * oCb), 0, 255);
        out[z + 3] = Math.round(oval * 255);
      }
    }

    return {
      rgba: out,
      meta: {
        profile: basePr.id,
        yawRatio: +yawRatio.toFixed(3),
        poseGate: +poseGate.toFixed(3),
        estimatedDetail: true,
        sourceSeparation: 'Base optical signal + estimated generative detail (추정 디테일)'
      }
    };
  }

  AW.PortraitHdFusion = {
    PROFILES,
    estimateYawRatio,
    fuseAnatomical
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.PortraitHdFusion;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
