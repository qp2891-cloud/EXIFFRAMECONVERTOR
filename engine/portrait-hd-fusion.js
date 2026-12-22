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
   * Precomputes ALL static color-space planes, multi-scale DoG bands, gradients,
   * 8 anatomical masks, and yaw/pose gate ONCE per face so slider/profile drags run with ZERO
   * redundant color conversion, blur, mask math, or GC allocation.
   */
  function buildSingleCache(baseRGBA, genRGBA, W, kps5Orig) {
    const H = W, N = W * H;
    const sc = W / 512;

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

    const bHi = new Float32Array(N), gHi = new Float32Array(N);
    const bMid = new Float32Array(N), gMid = new Float32Array(N);
    const dCbClamped = new Float32Array(N), dCrClamped = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      bHi[i] = bY[i] - bS1[i];
      gHi[i] = gY[i] - gS1[i];
      bMid[i] = bS1[i] - bS2[i];
      gMid[i] = gS1[i] - gS2[i];
      dCbClamped[i] = clamp(gCb[i] - bCb[i], -14, 14);
      dCrClamped[i] = clamp(gCr[i] - bCr[i], -14, 14);
    }

    const mIris = new Float32Array(N), mPupilCore = new Float32Array(N), mCatch = new Float32Array(N);
    const mLash = new Float32Array(N), mBrow = new Float32Array(N), mLips = new Float32Array(N);
    const mBeard = new Float32Array(N), mHair = new Float32Array(N), mSkin = new Float32Array(N);
    const oval = new Float32Array(N), bGradArr = new Float32Array(N), gGradArr = new Float32Array(N);

    const c = 256 * sc;
    const lx = 193 * sc, rx = 319 * sc, ey = 240 * sc;
    const by = 200 * sc, ntx = 257 * sc, ly = 371 * sc;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const dEL = Math.hypot(x - lx, y - ey) / (21 * sc);
        const dER = Math.hypot(x - rx, y - ey) / (21 * sc);
        const dEyeMin = Math.min(dEL, dER);

        const ir = clamp((dEyeMin >= 0.32 && dEyeMin <= 1.15) ? (1 - Math.abs(dEyeMin - 0.72) / 0.48) : 0, 0, 1);
        const pc = clamp(1 - dEyeMin / 0.36, 0, 1);
        const isBrightSpec = bY[i] > 185 ? 1 : clamp((bY[i] - 145) / 40, 0, 1);
        const ls = clamp(Math.max(
          gaussEll(x, y, lx, ey - 11 * sc, 31 * sc, 10 * sc) + gaussEll(x, y, lx, ey + 13 * sc, 27 * sc, 7 * sc),
          gaussEll(x, y, rx, ey - 11 * sc, 31 * sc, 10 * sc) + gaussEll(x, y, rx, ey + 13 * sc, 27 * sc, 7 * sc)
        ), 0, 1);
        const br = clamp(Math.max(gaussEll(x, y, lx, by, 44 * sc, 13 * sc), gaussEll(x, y, rx, by, 44 * sc, 13 * sc)), 0, 1);
        const lp = gaussEll(x, y, ntx, ly, 49 * sc, 23 * sc);
        const bd = clamp(Math.max(
          gaussEll(x, y, ntx, 430 * sc, 118 * sc, 62 * sc),
          gaussEll(x, y, ntx, 344 * sc, 56 * sc, 16 * sc)
        ), 0, 1);
        const ov = clamp(1 - Math.max(0, Math.hypot((x - c) / (198 * sc), (y - 268 * sc) / (228 * sc)) - 0.70) / 0.28, 0, 1);
        const hr = clamp(Math.max((180 * sc - y) / (58 * sc), (Math.abs(x - c) - 138 * sc) / (56 * sc)), 0, 1) * ov;
        const featU = Math.max(ir, ls, br, lp, hr);

        mIris[i] = ir;
        mPupilCore[i] = pc;
        mCatch[i] = pc * isBrightSpec;
        mLash[i] = ls;
        mBrow[i] = br;
        mLips[i] = lp;
        mBeard[i] = bd;
        mHair[i] = hr;
        oval[i] = ov;
        mSkin[i] = clamp((1 - featU) * ov, 0, 1);

        if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
          bGradArr[i] = Math.hypot(bY[i + 1] - bY[i - 1], bY[i + W] - bY[i - W]);
          gGradArr[i] = Math.hypot(gY[i + 1] - gY[i - 1], gY[i + W] - gY[i - W]);
        }
      }
    }

    const yawRatio = estimateYawRatio(kps5Orig);
    return {
      size: W,
      yawRatio,
      bY, bCb, bCr, bS1, bS2, gS2, bHi, gHi, bMid, gMid, dCbClamped, dCrClamped,
      mIris, mPupilCore, mCatch, mLash, mBrow, mLips, mBeard, mHair, mSkin, oval,
      bGrad: bGradArr, gGrad: gGradArr,
      outBuf: new Uint8ClampedArray(N * 4)
    };
  }

  function downsampleRGBA(srcRGBA, srcSz, dstSz) {
    if (srcSz === dstSz) return srcRGBA;
    const out = new Uint8ClampedArray(dstSz * dstSz * 4);
    const step = srcSz / dstSz;
    for (let y = 0; y < dstSz; y++) {
      const sy = Math.min(srcSz - 1, Math.floor((y + 0.5) * step));
      for (let x = 0; x < dstSz; x++) {
        const sx = Math.min(srcSz - 1, Math.floor((x + 0.5) * step));
        const si = (sy * srcSz + sx) * 4;
        const di = (y * dstSz + x) * 4;
        out[di] = srcRGBA[si];
        out[di + 1] = srcRGBA[si + 1];
        out[di + 2] = srcRGBA[si + 2];
        out[di + 3] = srcRGBA[si + 3];
      }
    }
    return out;
  }

  function prepareFaceCache(baseRGBA, genRGBA, size, kps5Orig) {
    const sz = size || 512;
    const full = buildSingleCache(baseRGBA, genRGBA, sz, kps5Orig);
    const pvSz = Math.min(256, sz);
    const preview = pvSz < sz
      ? buildSingleCache(downsampleRGBA(baseRGBA, sz, pvSz), downsampleRGBA(genRGBA, sz, pvSz), pvSz, kps5Orig)
      : full;
    return { full, preview, size: sz, previewSize: pvSz, yawRatio: full.yawRatio };
  }

  function fuseSingleCache(cc, profileKey, overrides) {
    const basePr = PROFILES[profileKey] || PROFILES.portrait_hd;
    const p = Object.assign({}, basePr, overrides || {});
    const N = cc.size * cc.size;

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
    const poseGate = p.ignorePoseGate ? 1.0 : clamp(1.0 - Math.max(0, cc.yawRatio - 0.28) / 0.24, 0.28, 1.0);
    const motionGate = p.ignoreMotionGate ? 1.0 : (cc.motionGate ?? 1.0);

    const { bY, bCb, bCr, bS1, bS2, gS2, bHi, gHi, bMid, gMid, dCbClamped, dCrClamped,
      mIris, mPupilCore, mCatch, mLash, mBrow, mLips, mBeard, mHair, mSkin, oval, bGrad, gGrad, outBuf } = cc;

    const skinLeakBaseHi = 0.20 + (1 - skinPoreKeep) * 0.30 + skinSmooth * 0.20;
    const skinLeakBaseMid = 0.14 + skinSmooth * 0.48;
    const skinLeakBaseLow = skinSmooth * 0.32;
    const leakDampFac = skinSmooth > 0.05 ? 0.55 : 0.90;

    for (let i = 0; i < N; i++) {
      const ov = oval[i];
      if (ov <= 0.002) {
        outBuf[i * 4 + 3] = 0;
        continue;
      }
      const bg = bGrad[i], gg = gGrad[i];
      let guard = 1.0;
      if (bg > 30 && gg < bg * 0.65) {
        const drop = clamp((bg - gg) / 60, 0, 0.75);
        guard = 1.0 - drop * (0.6 + 0.4 * mBeard[i] * beardProt);
      }

      const sk = mSkin[i];
      const flatSkinLock = (sk > 0.25 && bg < 18) ? clamp((18 - bg) / 12, 0, 1) * sk : 0;
      const skinLeakDamp = 1.0 - flatSkinLock * leakDampFac;

      let wHi = skinLeakBaseHi * skinLeakDamp;
      let wMid = skinLeakBaseMid * skinLeakDamp;
      let wLow = skinLeakBaseLow * (1.0 - flatSkinLock * 0.65);

      const mh = mHair[i], ml = mLips[i], mb = mBrow[i], ms = mLash[i], mi = mIris[i];
      if (mh > 0.02) { const t = mh * wHair; if (t > wHi) wHi = t; const tm = t * 0.85; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.55; if (tl > wLow) wLow = tl; }
      if (ml > 0.02) { const t = ml * wLips; if (t > wHi) wHi = t; const tm = t * 0.78; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.50; if (tl > wLow) wLow = tl; }
      if (mb > 0.02) { const t = mb * wBrow; if (t > wHi) wHi = t; const tm = t * 0.88; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.65; if (tl > wLow) wLow = tl; }
      if (ms > 0.02) { const t = ms * wLash; if (t > wHi) wHi = t; const tm = t * 0.94; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.88; if (tl > wLow) wLow = tl; }
      if (mi > 0.02) { const t = mi * wIris; if (t > wHi) wHi = t; const tm = t * 0.96; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.92; if (tl > wLow) wLow = tl; }

      const mbd = mBeard[i];
      if (mbd > 0.1 && bg > 18) {
        const bKeep = mbd * beardProt * clamp((bg - 16) / 36, 0, 0.82);
        wHi *= (1 - bKeep * 0.75);
        wMid *= (1 - bKeep * 0.85);
        wLow *= (1 - bKeep * 0.90);
      }

      const mp = mPupilCore[i];
      if (mp > 0.15) {
        const pc = mp * (1 - wCatch * 0.4);
        wLow *= (1 - pc * 0.82);
        wMid *= (1 - pc * 0.55);
      }

      const scaleAll = ov * guard * poseGate * motionGate;
      wHi = clamp(wHi * scaleAll, 0, 0.98);
      wMid = clamp(wMid * scaleAll, 0, 0.96);
      wLow = clamp(wLow * scaleAll, 0, lowMax);

      let oY = (bS2[i] * (1 - wLow) + gS2[i] * wLow)
        + (bMid[i] * (1 - wMid) + gMid[i] * wMid)
        + (bHi[i] * (1 - wHi) + gHi[i] * wHi);

      const mc = mCatch[i];
      if (cBoost > 0) {
        const detBoostMask = clamp(Math.max(mi * wIris, ms * wLash, mb * wBrow * 0.65, mc * wCatch), 0, 1) * scaleAll;
        if (detBoostMask > 0.02) {
          oY += (oY - bS1[i]) * (cBoost * 0.9 * detBoostMask);
        }
      }
      if (mc > 0.1 && wCatch > 0.05 && bHi[i] > 0) {
        oY += bHi[i] * (0.35 * wCatch * mc * ov);
      }

      const wChr = clamp(Math.max(ml * 0.16, sk * skinSmooth * 0.25) * scaleAll, 0, chrMax);
      const oCb = bCb[i] + dCbClamped[i] * wChr;
      const oCr = bCr[i] + dCrClamped[i] * wChr;

      const z = i * 4;
      const r = oY + 1.402 * oCr;
      const g = oY - 0.344136 * oCb - 0.714136 * oCr;
      const b = oY + 1.772 * oCb;
      outBuf[z] = r < 0 ? 0 : r > 255 ? 255 : (r + 0.5) | 0;
      outBuf[z + 1] = g < 0 ? 0 : g > 255 ? 255 : (g + 0.5) | 0;
      outBuf[z + 2] = b < 0 ? 0 : b > 255 ? 255 : (b + 0.5) | 0;
      outBuf[z + 3] = (ov * 255 + 0.5) | 0;
    }

    return {
      rgba: outBuf,
      size: cc.size,
      meta: {
        profile: basePr.id,
        yawRatio: +cc.yawRatio.toFixed(3),
        poseGate: +poseGate.toFixed(3),
        motionGate: +motionGate.toFixed(3),
        estimatedDetail: true,
        sourceSeparation: 'Base optical signal + estimated generative detail (추정 디테일)'
      }
    };
  }

  function fuseFromCache(cache, profileKey, overrides, usePreview) {
    const cc = (usePreview && cache.preview) ? cache.preview : cache.full;
    return fuseSingleCache(cc, profileKey, overrides);
  }

  function disposeFaceCache(cache) {
    if (!cache) return;
    cache.full = null;
    cache.preview = null;
  }

  /**
   * 8-region anatomical hue-locked multi-scale fusion on aligned square RGBA buffer (W=H=512 or 1024).
   * Kept for backward compatibility; uses prepareFaceCache + fuseFromCache internally.
   */
  function fuseAnatomical(baseRGBA, genRGBA, size, profileKey, overrides, kps5Orig) {
    const cc = buildSingleCache(baseRGBA, genRGBA, size || 512, kps5Orig);
    return fuseSingleCache(cc, profileKey, overrides);
  }

  AW.PortraitHdFusion = {
    PROFILES,
    estimateYawRatio,
    prepareFaceCache,
    fuseFromCache,
    disposeFaceCache,
    fuseAnatomical
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.PortraitHdFusion;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
