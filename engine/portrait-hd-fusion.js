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

  function _poolAcquireF32(len) {
    return AW.BufferPool?.acquireFloat32 ? AW.BufferPool.acquireFloat32(len) : new Float32Array(len);
  }
  function _poolRelease(arr) {
    if (arr && AW.BufferPool?.releaseTyped) AW.BufferPool.releaseTyped(arr);
  }

  function blurFloatPlane(src, w, h, radius, tmpBuf, dstBuf) {
    const r = Math.max(1, Math.round(radius));
    const n = w * h;
    const tmp = (tmpBuf && tmpBuf.length === n) ? tmpBuf : _poolAcquireF32(n);
    const ownedTmp = tmp !== tmpBuf;
    const dst = (dstBuf && dstBuf.length === n) ? dstBuf : new Float32Array(n);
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
    if (ownedTmp) _poolRelease(tmp);
    return dst;
  }

  // Bounded quantized static mask cache per ROI resolution (Uint8Array 0..255 -> 4x smaller than Float32!)
  const _staticMaskCache = new Map();
  function getStaticMasks(W) {
    const hit = _staticMaskCache.get(W);
    if (hit) return hit;
    const H = W, N = W * H, sc = W / 512;
    const mIris = new Uint8Array(N), mPupilCore = new Uint8Array(N);
    const mLash = new Uint8Array(N), mBrow = new Uint8Array(N), mLips = new Uint8Array(N);
    const mBeard = new Uint8Array(N), mHair = new Uint8Array(N), mSkin = new Uint8Array(N);
    const oval = new Uint8Array(N);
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

        mIris[i] = (ir * 255 + 0.5) | 0;
        mPupilCore[i] = (pc * 255 + 0.5) | 0;
        mLash[i] = (ls * 255 + 0.5) | 0;
        mBrow[i] = (br * 255 + 0.5) | 0;
        mLips[i] = (lp * 255 + 0.5) | 0;
        mBeard[i] = (bd * 255 + 0.5) | 0;
        mHair[i] = (hr * 255 + 0.5) | 0;
        oval[i] = (ov * 255 + 0.5) | 0;
        mSkin[i] = (clamp((1 - featU) * ov, 0, 1) * 255 + 0.5) | 0;
      }
    }
    const entry = { mIris, mPupilCore, mLash, mBrow, mLips, mBeard, mHair, oval, mSkin };
    if (_staticMaskCache.size >= 4) {
      const oldestKey = _staticMaskCache.keys().next().value;
      _staticMaskCache.delete(oldestKey);
    }
    _staticMaskCache.set(W, entry);
    return entry;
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
   * P0-4 IOD contraction fix: finds sub-pixel local eye shift (dxL, dyL) & (dxR, dyR) between base and gen
   * via parabolic NCC interpolation and applies a vertically localized bilinear warp in the eye band
   * so eyes lock back onto base's true eye spacing without stretching nose or mouth.
   */
  function realignGenToBaseEyes(baseRGBA, genRGBA, W) {
    const H = W, sc = W / 512, N = W * H;
    if (!baseRGBA || !genRGBA || baseRGBA.length < N * 4 || genRGBA.length < N * 4) {
      return { rgba: genRGBA, meta: { dxL: 0, dyL: 0, dxR: 0, dyR: 0, nccL: 0, nccR: 0, applied: false } };
    }
    const toY = (buf, i) => 0.299 * buf[i] + 0.587 * buf[i + 1] + 0.114 * buf[i + 2];
    const searchEye = (cx0, cy0) => {
      const cx = Math.round(cx0 * sc), cy = Math.round(cy0 * sc);
      const rad = Math.max(8, Math.round(14 * sc));
      const maxSh = Math.max(4, Math.round(6 * sc));
      const step = sc >= 1.8 ? 2 : 1;
      const nSteps = Math.floor(maxSh / step);
      const gW = nSteps * 2 + 1;
      const grid = new Float32Array(gW * gW);

      // Pre-extract local base & gen luminance patch once (bit-for-bit identical NCC math)
      const ext = rad + nSteps * step;
      const pW = ext * 2 + 1;
      const bPatch = new Float32Array(pW * pW);
      const gPatch = new Float32Array(pW * pW);
      for (let py = 0; py < pW; py++) {
        const y = clamp(cy + py - ext, 0, H - 1);
        const pRow = py * pW;
        const sRow = y * W;
        for (let px = 0; px < pW; px++) {
          const x = clamp(cx + px - ext, 0, W - 1);
          const si = (sRow + x) * 4;
          bPatch[pRow + px] = toY(baseRGBA, si);
          gPatch[pRow + px] = toY(genRGBA, si);
        }
      }

      let bMean = 0, cnt = 0;
      for (let dy = -rad; dy <= rad; dy += step) {
        const pRow = (dy + ext) * pW;
        for (let dx = -rad; dx <= rad; dx += step) {
          bMean += bPatch[pRow + dx + ext];
          cnt++;
        }
      }
      bMean /= Math.max(1, cnt);
      let bVar = 0;
      for (let dy = -rad; dy <= rad; dy += step) {
        const pRow = (dy + ext) * pW;
        for (let dx = -rad; dx <= rad; dx += step) {
          const v = bPatch[pRow + dx + ext] - bMean;
          bVar += v * v;
        }
      }
      if (bVar < 50 * cnt) return { dx: 0, dy: 0, ncc: 0 };

      let bestNcc = -2, bi = nSteps, bj = nSteps;
      for (let jj = 0; jj < gW; jj++) {
        const sy = (jj - nSteps) * step;
        for (let ii = 0; ii < gW; ii++) {
          const sx = (ii - nSteps) * step;
          let gMean = 0;
          for (let dy = -rad; dy <= rad; dy += step) {
            const gRow = (dy + sy + ext) * pW + ext + sx;
            for (let dx = -rad; dx <= rad; dx += step) {
              gMean += gPatch[gRow + dx];
            }
          }
          gMean /= Math.max(1, cnt);
          let num = 0, gVar = 0;
          for (let dy = -rad; dy <= rad; dy += step) {
            const bRow = (dy + ext) * pW + ext;
            const gRow = (dy + sy + ext) * pW + ext + sx;
            for (let dx = -rad; dx <= rad; dx += step) {
              const bv = bPatch[bRow + dx] - bMean;
              const gv = gPatch[gRow + dx] - gMean;
              num += bv * gv;
              gVar += gv * gv;
            }
          }
          const ncc = num / Math.sqrt(bVar * gVar + 1e-6);
          grid[jj * gW + ii] = ncc;
          if (ncc > bestNcc) { bestNcc = ncc; bi = ii; bj = jj; }
        }
      }

      let dsx = 0, dsy = 0;
      if (bi > 0 && bi < gW - 1) {
        const cL = grid[bj * gW + bi - 1], c0 = grid[bj * gW + bi], cR = grid[bj * gW + bi + 1];
        const den = cL - 2 * c0 + cR;
        if (Math.abs(den) > 1e-6) dsx = clamp(0.5 * (cL - cR) / den, -0.6, 0.6) * step;
      }
      if (bj > 0 && bj < gW - 1) {
        const cU = grid[(bj - 1) * gW + bi], c0 = grid[bj * gW + bi], cD = grid[(bj + 1) * gW + bi];
        const den = cU - 2 * c0 + cD;
        if (Math.abs(den) > 1e-6) dsy = clamp(0.5 * (cU - cD) / den, -0.6, 0.6) * step;
      }
      return { dx: (bi - nSteps) * step + dsx, dy: (bj - nSteps) * step + dsy, ncc: bestNcc };
    };

    const eL = searchEye(193, 240);
    const eR = searchEye(319, 240);
    if (!(eL.ncc > 0.60 && eR.ncc > 0.60)) {
      return { rgba: genRGBA, meta: { dxL: 0, dyL: 0, dxR: 0, dyR: 0, nccL: +eL.ncc.toFixed(3), nccR: +eR.ncc.toFixed(3), applied: false } };
    }

    const inwardPull = (eL.dx - eR.dx) / sc;
    const xGain = inwardPull > 0.35 ? 1.65 : 1.0;
    const dxL = clamp(eL.dx * xGain, -4.5 * sc, 4.5 * sc);
    const dxR = clamp(eR.dx * xGain, -4.5 * sc, 4.5 * sc);
    const dyL = clamp(eL.dy, -3.5 * sc, 3.5 * sc);
    const dyR = clamp(eR.dy, -3.5 * sc, 3.5 * sc);
    const applied = (Math.abs(dxL) + Math.abs(dxR) + Math.abs(dyL) + Math.abs(dyR)) >= 0.35 * sc;
    if (!applied) {
      return {
        rgba: genRGBA,
        meta: { dxL: +dxL.toFixed(2), dyL: +dyL.toFixed(2), dxR: +dxR.toFixed(2), dyR: +dyR.toFixed(2), nccL: +eL.ncc.toFixed(3), nccR: +eR.ncc.toFixed(3), applied: false }
      };
    }

    // Vertically localized eye-band bilinear warp locking BOTH eyes onto true base IOD without stretching nose/mouth
    const lx0 = 193 * sc, rx0 = 319 * sc, ey0 = 240 * sc, sigY = 68 * sc;
    const out = new Uint8ClampedArray(genRGBA.length);
    for (let y = 0; y < H; y++) {
      const wy = Math.exp(-0.5 * Math.pow((y - ey0) / sigY, 2));
      for (let x = 0; x < W; x++) {
        const t = clamp((x - lx0) / Math.max(1, rx0 - lx0), 0, 1);
        const sdx = (dxL * (1 - t) + dxR * t) * wy;
        const sdy = (dyL * (1 - t) + dyR * t) * wy;
        const sx = clamp(x + sdx, 0, W - 1);
        const sy = clamp(y + sdy, 0, H - 1);
        const x0 = sx | 0, y0 = sy | 0;
        const x1 = x0 + 1 < W ? x0 + 1 : x0, y1 = y0 + 1 < H ? y0 + 1 : y0;
        const fx = sx - x0, fy = sy - y0;
        const i00 = (y0 * W + x0) * 4, i10 = (y0 * W + x1) * 4;
        const i01 = (y1 * W + x0) * 4, i11 = (y1 * W + x1) * 4;
        const di = (y * W + x) * 4;
        for (let c = 0; c < 3; c++) {
          const top = genRGBA[i00 + c] * (1 - fx) + genRGBA[i10 + c] * fx;
          const bot = genRGBA[i01 + c] * (1 - fx) + genRGBA[i11 + c] * fx;
          out[di + c] = (top * (1 - fy) + bot * fy + 0.5) | 0;
        }
        out[di + 3] = genRGBA[di + 3];
      }
    }
    return {
      rgba: out,
      meta: { dxL: +dxL.toFixed(2), dyL: +dyL.toFixed(2), dxR: +dxR.toFixed(2), dyR: +dyR.toFixed(2), inwardPull: +inwardPull.toFixed(2), nccL: +eL.ncc.toFixed(3), nccR: +eR.ncc.toFixed(3), applied: true }
    };
  }

  /**
   * Precomputes ALL static color-space planes, multi-scale DoG bands, gradients,
   * 8 anatomical masks, eyeglass rim guard, motion-blur hallucination gate, and yaw/pose gate ONCE per face.
   */
  function buildSingleCache(baseRGBA, genRGBA, W, kps5Orig, realignMeta) {
    const H = W, N = W * H;
    const sc = W / 512;
    if (!baseRGBA || !genRGBA || baseRGBA.length < N * 4 || genRGBA.length < N * 4) {
      throw new Error('PortraitHdFusion: 입력 RGBA 버퍼 크기가 올바르지 않습니다.');
    }

    const bY = _poolAcquireF32(N), bCb = new Uint8Array(N), bCr = new Uint8Array(N);
    const gY = _poolAcquireF32(N), gCb = _poolAcquireF32(N), gCr = _poolAcquireF32(N);
    for (let i = 0; i < N; i++) {
      const z = i * 4;
      const br = baseRGBA[z], bg = baseRGBA[z + 1], bb = baseRGBA[z + 2];
      bY[i] = 0.299 * br + 0.587 * bg + 0.114 * bb;
      const cb = -0.168736 * br - 0.331264 * bg + 0.5 * bb;
      const cr = 0.5 * br - 0.418688 * bg - 0.081312 * bb;
      bCb[i] = clamp(Math.round(cb + 128), 0, 255);
      bCr[i] = clamp(Math.round(cr + 128), 0, 255);

      const gr = genRGBA[z], gg = genRGBA[z + 1], gb = genRGBA[z + 2];
      gY[i] = 0.299 * gr + 0.587 * gg + 0.114 * gb;
      gCb[i] = -0.168736 * gr - 0.331264 * gg + 0.5 * gb;
      gCr[i] = 0.5 * gr - 0.418688 * gg - 0.081312 * gb;
    }

    const r1 = Math.max(1, Math.round(1.6 * sc));
    const r2 = Math.max(3, Math.round(5.5 * sc));
    const blurTmp = _poolAcquireF32(N);
    const bS1 = blurFloatPlane(bY, W, H, r1, blurTmp);
    const gS1 = blurFloatPlane(gY, W, H, r1, blurTmp, _poolAcquireF32(N));
    const bS2 = blurFloatPlane(bY, W, H, r2, blurTmp, _poolAcquireF32(N));
    const gS2 = blurFloatPlane(gY, W, H, r2, blurTmp, _poolAcquireF32(N));
    _poolRelease(blurTmp);

    // Quantized planes (Int8/Uint8 -> ~4x memory reduction: ~120MB -> ~32MB for 1024px face!)
    const bHi = new Int8Array(N), gHi = new Int8Array(N);
    const bMid = new Int8Array(N), gMid = new Int8Array(N);
    const bS1Q = new Uint8Array(N), bS2Q = new Uint8Array(N), gS2Q = new Uint8Array(N);
    const bYQ = new Uint8Array(N);
    const dCbQ = new Int8Array(N), dCrQ = new Int8Array(N);
    for (let i = 0; i < N; i++) {
      bYQ[i] = clamp(Math.round(bY[i]), 0, 255);
      bS1Q[i] = clamp(Math.round(bS1[i]), 0, 255);
      bS2Q[i] = clamp(Math.round(bS2[i]), 0, 255);
      gS2Q[i] = clamp(Math.round(gS2[i]), 0, 255);
      bHi[i] = clamp(Math.round((bY[i] - bS1[i]) * 2), -127, 127);
      gHi[i] = clamp(Math.round((gY[i] - gS1[i]) * 2), -127, 127);
      bMid[i] = clamp(Math.round((bS1[i] - bS2[i]) * 2), -127, 127);
      gMid[i] = clamp(Math.round((gS1[i] - gS2[i]) * 2), -127, 127);
      const bcb = bCb[i] - 128, bcr = bCr[i] - 128;
      dCbQ[i] = clamp(Math.round(clamp(gCb[i] - bcb, -14, 14) * 8), -127, 127);
      dCrQ[i] = clamp(Math.round(clamp(gCr[i] - bcr, -14, 14) * 8), -127, 127);
    }
    _poolRelease(gS1); _poolRelease(bS1); _poolRelease(gCb); _poolRelease(gCr);

    const { mIris, mPupilCore, mLash, mBrow, mLips, mBeard, mHair, oval, mSkin } = getStaticMasks(W);
    const mCatch = new Uint8Array(N);
    const bGradArr = new Uint8Array(N), gGradArr = new Uint8Array(N);

    for (let y = 0; y < H; y++) {
      const innerY = y > 0 && y < H - 1;
      const row = y * W;
      for (let x = 0; x < W; x++) {
        const i = row + x;
        const byv = bY[i];
        const isBrightSpec = byv > 185 ? 1 : clamp((byv - 145) / 40, 0, 1);
        mCatch[i] = (mPupilCore[i] * isBrightSpec + 0.5) | 0;
        if (innerY && x > 0 && x < W - 1) {
          bGradArr[i] = clamp(Math.round(Math.hypot(bY[i + 1] - bY[i - 1], bY[i + W] - bY[i - W])), 0, 255);
          gGradArr[i] = clamp(Math.round(Math.hypot(gY[i + 1] - gY[i - 1], gY[i + W] - gY[i - W])), 0, 255);
        }
      }
    }
    _poolRelease(bY); _poolRelease(gY);

    // P0-4 severe motion-blur hallucination gate: mid-freq DoG NCC + resolution-normalized gradient inflation
    let bM = 0, gM = 0, sCnt = 0;
    const st = Math.max(2, Math.round(4 * sc));
    const fcY0 = Math.round(160 * sc), fcY1 = Math.round(390 * sc);
    const fcX0 = Math.round(145 * sc), fcX1 = Math.round(368 * sc);
    for (let y = fcY0; y < fcY1; y += st) {
      for (let x = fcX0; x < fcX1; x += st) {
        const i = y * W + x;
        bM += bMid[i] * 0.5; gM += gMid[i] * 0.5; sCnt++;
      }
    }
    bM /= Math.max(1, sCnt); gM /= Math.max(1, sCnt);
    let num = 0, bV = 0, gV = 0, bEdgeSum = 0, gEdgeSum = 0;
    for (let y = fcY0; y < fcY1; y += st) {
      for (let x = fcX0; x < fcX1; x += st) {
        const i = y * W + x;
        const bv = bMid[i] * 0.5 - bM, gv = gMid[i] * 0.5 - gM;
        num += bv * gv; bV += bv * bv; gV += gv * gv;
        bEdgeSum += bGradArr[i];
        gEdgeSum += gGradArr[i];
      }
    }
    const midNcc = num / Math.sqrt(bV * gV + 1e-6);
    const normBaseGrad = (bEdgeSum / Math.max(1, sCnt)) * sc;
    const normGenGrad = (gEdgeSum / Math.max(1, sCnt)) * sc;
    const gradInflation = normGenGrad / Math.max(0.5, normBaseGrad);
    const severeBlur = (midNcc < 0.48 && gradInflation > 1.95) || (normBaseGrad < 4.5 && gradInflation > 2.0);
    const motionGate = severeBlur
      ? (normBaseGrad < 3.0 ? 0.05 : clamp((midNcc - 0.08) / 2.2, 0.05, 0.14))
      : 1.0;

    // P0-4 eyeglass frame & lens interior mottling guard:
    let mGlasses = null;
    let rimCount = 0, rimTotal = 0;
    const rx0 = Math.round(140 * sc), rx1 = Math.round(372 * sc);
    const ry0 = Math.round(265 * sc), ry1 = Math.round(330 * sc);
    for (let y = ry0; y < ry1; y++) {
      for (let x = rx0; x < rx1; x++) {
        const i = y * W + x;
        const z = i * 4;
        const r = baseRGBA[z], g = baseRGBA[z + 1], b = baseRGBA[z + 2];
        const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
        const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
        const sat = (mx - mn) / Math.max(1, mx);
        if (bGradArr[i] * sc > 42 && sat < 0.30) rimCount++;
        rimTotal++;
      }
    }
    const rimFrac = rimCount / Math.max(1, rimTotal);

    let eyeLowSum = 0, eyeLowCnt = 0;
    const ex0 = Math.round(140 * sc), ex1 = Math.round(370 * sc);
    const ey0b = Math.round(200 * sc), ey1b = Math.round(310 * sc);
    for (let y = ey0b; y < ey1b; y++) {
      for (let x = ex0; x < ex1; x++) {
        const i = y * W + x;
        eyeLowSum += Math.abs(gS2[i] - bS2[i]);
        eyeLowCnt++;
      }
    }
    const meanEyeLowDiff = eyeLowSum / Math.max(1, eyeLowCnt);
    const glassesDetected = (rimFrac > 0.018 && meanEyeLowDiff > 11.0) || (meanEyeLowDiff > 18.0);
    if (glassesDetected) {
      mGlasses = new Uint8Array(N);
      const gx0 = Math.round(96 * sc), gx1 = Math.round(416 * sc);
      const gy0 = Math.round(170 * sc), gy1 = Math.round(355 * sc);
      for (let y = gy0; y < gy1; y++) {
        for (let x = gx0; x < gx1; x++) {
          const i = y * W + x;
          const lowDiv = clamp((Math.abs(gS2[i] - bS2[i]) - 5) / 14, 0, 1);
          const nearRim = (bGradArr[i] * sc > 34) ? 1.0 : 0.70;
          const notCleanIris = clamp(1.0 - (mIris[i] / 255) * (1.0 - lowDiv) * 0.75, 0.25, 1.0);
          mGlasses[i] = (clamp(Math.max(nearRim, lowDiv) * notCleanIris, 0, 1) * 255 + 0.5) | 0;
        }
      }
    }
    _poolRelease(bS2); _poolRelease(gS2);

    const yawRatio = estimateYawRatio(kps5Orig);
    return {
      size: W,
      quantized: true,
      yawRatio,
      structNcc: +midNcc.toFixed(3),
      normBaseGrad: +normBaseGrad.toFixed(2),
      gradInflation: +gradInflation.toFixed(2),
      motionGate: +motionGate.toFixed(3),
      motionBlurWarn: severeBlur,
      glassesDetected,
      rimFrac: +rimFrac.toFixed(4),
      meanEyeLowDiff: +meanEyeLowDiff.toFixed(2),
      realignMeta: realignMeta || { applied: false },
      bY: bYQ, bCb, bCr, bS1: bS1Q, bS2: bS2Q, gS2: gS2Q, bHi, gHi, bMid, gMid, dCbQ, dCrQ,
      mIris, mPupilCore, mCatch, mLash, mBrow, mLips, mBeard, mHair, mSkin, mGlasses, oval,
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

  function prepareFaceCache(baseRGBA, genRGBA, size, kps5Orig, previewSizeOverride) {
    const sz = size || 512;
    // P0-4 IOD contraction fix: align gen eye centers to true base eye centers BEFORE caching!
    const al = realignGenToBaseEyes(baseRGBA, genRGBA, sz);
    const alignedGen = al.rgba;
    const full = buildSingleCache(baseRGBA, alignedGen, sz, kps5Orig, al.meta);
    const reqPv = previewSizeOverride && previewSizeOverride >= 128 ? Math.round(previewSizeOverride) : 256;
    const pvSz = Math.min(reqPv, sz);
    const preview = pvSz < sz
      ? buildSingleCache(downsampleRGBA(baseRGBA, sz, pvSz), downsampleRGBA(alignedGen, sz, pvSz), pvSz, kps5Orig, al.meta)
      : full;
    return { full, preview, size: sz, previewSize: pvSz, yawRatio: full.yawRatio, realignMeta: al.meta };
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

    const { bY, bCb, bCr, bS1, bS2, gS2, bHi, gHi, bMid, gMid, dCbQ, dCrQ,
      mIris, mPupilCore, mCatch, mLash, mBrow, mLips, mBeard, mHair, mSkin, mGlasses, oval, bGrad, gGrad, outBuf } = cc;
    const INV255 = 1 / 255;

    const skinLeakBaseHi = 0.20 + (1 - skinPoreKeep) * 0.30 + skinSmooth * 0.20;
    const skinLeakBaseMid = 0.14 + skinSmooth * 0.48;
    const skinLeakBaseLow = skinSmooth * 0.32;
    const leakDampFac = skinSmooth > 0.05 ? 0.55 : 0.90;

    for (let i = 0; i < N; i++) {
      const ov = oval[i] * INV255;
      if (ov <= 0.002) {
        outBuf[i * 4 + 3] = 0;
        continue;
      }
      const bg = bGrad[i], gg = gGrad[i];
      let guard = 1.0;
      const mbd = mBeard[i] * INV255;
      if (bg > 30 && gg < bg * 0.65) {
        const drop = clamp((bg - gg) / 60, 0, 0.75);
        guard = 1.0 - drop * (0.6 + 0.4 * mbd * beardProt);
      }

      const sk = mSkin[i] * INV255;
      const flatSkinLock = (sk > 0.25 && bg < 18) ? clamp((18 - bg) / 12, 0, 1) * sk : 0;
      const skinLeakDamp = 1.0 - flatSkinLock * leakDampFac;

      let wHi = skinLeakBaseHi * skinLeakDamp;
      let wMid = skinLeakBaseMid * skinLeakDamp;
      let wLow = skinLeakBaseLow * (1.0 - flatSkinLock * 0.65);

      const mh = mHair[i] * INV255, ml = mLips[i] * INV255, mb = mBrow[i] * INV255, ms = mLash[i] * INV255, mi = mIris[i] * INV255;
      if (mh > 0.02) { const t = mh * wHair; if (t > wHi) wHi = t; const tm = t * 0.85; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.55; if (tl > wLow) wLow = tl; }
      if (ml > 0.02) { const t = ml * wLips; if (t > wHi) wHi = t; const tm = t * 0.78; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.50; if (tl > wLow) wLow = tl; }
      if (mb > 0.02) { const t = mb * wBrow; if (t > wHi) wHi = t; const tm = t * 0.88; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.65; if (tl > wLow) wLow = tl; }
      if (ms > 0.02) { const t = ms * wLash; if (t > wHi) wHi = t; const tm = t * 0.94; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.88; if (tl > wLow) wLow = tl; }
      if (mi > 0.02) { const t = mi * wIris; if (t > wHi) wHi = t; const tm = t * 0.96; if (tm > wMid) wMid = tm; const tl = t * lowMax * 0.92; if (tl > wLow) wLow = tl; }

      if (mbd > 0.1 && bg > 18) {
        const bKeep = mbd * beardProt * clamp((bg - 16) / 36, 0, 0.82);
        wHi *= (1 - bKeep * 0.75);
        wMid *= (1 - bKeep * 0.85);
        wLow *= (1 - bKeep * 0.90);
      }

      const mp = mPupilCore[i] * INV255;
      if (mp > 0.15) {
        const pc = mp * (1 - wCatch * 0.4);
        wLow *= (1 - pc * 0.82);
        wMid *= (1 - pc * 0.55);
      }

      // P0-4 eyeglass lens/frame fake mottling guard: damp mid/low & prevent dark pseudo-pore blotches behind lenses!
      const mgl = mGlasses ? (mGlasses[i] * INV255) : 0;
      if (mgl > 0.05) {
        wHi *= (1.0 - mgl * 0.85);
        wMid *= (1.0 - mgl * 0.94);
        wLow *= (1.0 - mgl * 0.96);
      }
      // Universal lens-reflection / white-sclera dark-blotch guard
      if ((bS2[i] - gS2[i]) > 18 && bY[i] > 140 && mp < 0.2) {
        wLow *= 0.25;
        wMid *= 0.25;
        wHi *= 0.25;
      }

      const scaleAll = ov * guard * poseGate * motionGate;
      wHi = clamp(wHi * scaleAll, 0, 0.98);
      wMid = clamp(wMid * scaleAll, 0, 0.96);
      wLow = clamp(wLow * scaleAll, 0, lowMax);

      const bHiV = bHi[i] * 0.5, gHiV = gHi[i] * 0.5;
      const bMidV = bMid[i] * 0.5, gMidV = gMid[i] * 0.5;
      let oY = (bS2[i] * (1 - wLow) + gS2[i] * wLow)
        + (bMidV * (1 - wMid) + gMidV * wMid)
        + (bHiV * (1 - wHi) + gHiV * wHi);
      if (mgl > 0.20) {
        oY = clamp(oY, bY[i] - 4.5, bY[i] + 6.5);
      }

      const mc = mCatch[i] * INV255;
      if (cBoost > 0) {
        const detBoostMask = clamp(Math.max(mi * wIris, ms * wLash, mb * wBrow * 0.65, mc * wCatch), 0, 1) * scaleAll;
        if (detBoostMask > 0.02) {
          oY += (oY - bS1[i]) * (cBoost * 0.9 * detBoostMask);
        }
      }
      if (mc > 0.1 && wCatch > 0.05 && bHiV > 0) {
        oY += bHiV * (0.35 * wCatch * mc * ov);
      }

      let wChr = clamp(Math.max(ml * 0.16, sk * skinSmooth * 0.25) * scaleAll, 0, chrMax);
      if (mgl > 0.05) wChr *= (1.0 - mgl * 0.90);
      const oCb = (bCb[i] - 128) + (dCbQ[i] * 0.125) * wChr;
      const oCr = (bCr[i] - 128) + (dCrQ[i] * 0.125) * wChr;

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
        structNcc: cc.structNcc,
        normBaseGrad: cc.normBaseGrad,
        gradInflation: cc.gradInflation,
        motionBlurWarn: !!cc.motionBlurWarn,
        glassesDetected: !!cc.glassesDetected,
        rimFrac: cc.rimFrac,
        meanEyeLowDiff: cc.meanEyeLowDiff,
        realign: cc.realignMeta,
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

  // --- Off-Main-Thread Worker Bridge for prepareFaceCacheAsync (Phase A) ---
  let _fusionWorker = null;
  let _fusionWorkerSeq = 0;
  const _fusionPending = new Map();
  let _workerFailed = false;

  function _getFusionWorker() {
    if (_workerFailed || typeof Worker !== 'function') return null;
    if (typeof location !== 'undefined' && location.protocol === 'file:') return null;
    if (_fusionWorker) return _fusionWorker;
    try {
      const bv = root.__AW_BUILD__ ? ('?v=' + encodeURIComponent(root.__AW_BUILD__)) : '';
      const w = new Worker('./engine/fusion-worker.js' + bv);
      w.onmessage = ev => {
        const msg = ev.data || {};
        const p = _fusionPending.get(msg.id);
        if (!p) return;
        _fusionPending.delete(msg.id);
        if (msg.ok) p.resolve(msg);
        else p.reject(new Error(msg.error || 'Fusion worker error'));
      };
      w.onerror = () => {
        _workerFailed = true;
        for (const [, p] of _fusionPending) p.reject(new Error('Fusion worker crashed'));
        _fusionPending.clear();
        try { w.terminate(); } catch {}
        _fusionWorker = null;
      };
      _fusionWorker = w;
      return w;
    } catch {
      _workerFailed = true;
      return null;
    }
  }

  async function prepareFaceCacheAsync(baseRGBA, genRGBA, size, kps5Orig, previewSizeOverride) {
    const sz = size || 512;
    const reqPv = previewSizeOverride && previewSizeOverride >= 128 ? Math.round(previewSizeOverride) : 256;
    const w = _getFusionWorker();
    if (!w) {
      return prepareFaceCache(baseRGBA, genRGBA, sz, kps5Orig, reqPv);
    }
    const baseCopy = new Uint8ClampedArray(baseRGBA);
    const genCopy = new Uint8ClampedArray(genRGBA);
    const id = ++_fusionWorkerSeq;
    const needStaticSizes = [];
    if (!_staticMaskCache.has(sz)) needStaticSizes.push(sz);
    if (reqPv < sz && !_staticMaskCache.has(reqPv)) needStaticSizes.push(reqPv);
    try {
      const res = await new Promise((resolve, reject) => {
        _fusionPending.set(id, { resolve, reject });
        w.postMessage({
          id,
          type: 'prepare',
          size: sz,
          previewSize: reqPv,
          kps5Orig: kps5Orig || null,
          returnBuffers: true,
          needStaticSizes,
          baseBuf: baseCopy.buffer,
          genBuf: genCopy.buffer
        }, [baseCopy.buffer, genCopy.buffer]);
      });
      if (res.staticMasks) {
        for (const k of Object.keys(res.staticMasks)) {
          const sk = +k;
          if (sk > 0 && !_staticMaskCache.has(sk)) {
            if (_staticMaskCache.size >= 4) _staticMaskCache.delete(_staticMaskCache.keys().next().value);
            _staticMaskCache.set(sk, res.staticMasks[k]);
          }
        }
      }
      if (res.cache.full) Object.assign(res.cache.full, _staticMaskCache.get(res.cache.full.size) || getStaticMasks(res.cache.full.size));
      if (res.cache.preview && res.cache.preview !== res.cache.full) {
        Object.assign(res.cache.preview, _staticMaskCache.get(res.cache.preview.size) || getStaticMasks(res.cache.preview.size));
      }
      res.cache.fromWorker = true;
      return res.cache;
    } catch {
      return prepareFaceCache(baseRGBA, genRGBA, sz, kps5Orig, reqPv);
    }
  }

  AW.PortraitHdFusion = {
    PROFILES,
    estimateYawRatio,
    prepareFaceCache,
    prepareFaceCacheAsync,
    fuseFromCache,
    disposeFaceCache,
    fuseAnatomical
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.PortraitHdFusion;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
