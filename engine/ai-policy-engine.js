/* Aperture World Portrait HD — Manifest-Driven Built-In ONNX Policy Engine
 *
 * Powers built-in upgrades for:
 *   1. AI 노이즈·HD 통합 (hd_policy_model.onnx, 36D aw_hd_diag_v1 -> hd_full15 / hd_core9)
 *   2. AI 스타일 프리셋 · 인물 화사 (style_model.onnx, 68D aw_160x120_v1 -> full40 / core13)
 *
 * Exact 1:1 feature extractor parity with aperture-style-lab reference contracts.
 * Off-main-thread WASM execution via AWEngine.AiClient.runVector with per-photo caching,
 * in-flight coalescing, drop-in manifest replacement, strict safety rails (P0-1, P0-4, P0-6,
 * oversharpen attenuation, glassesProtect), and silent heuristic fallback on any error/404/NaN/timeout.
 *
 * Exposes globalThis.AWEngine.AiPolicyEngine
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const DEFAULT_HD_MANIFEST_URL = './models/ai-engines/hd_policy/hd_policy_manifest.json';
  const DEFAULT_STYLE_MANIFEST_URL = './models/ai-engines/style_portrait/style_manifest.json';
  const GLOBAL_KEYS = ['exp', 'con', 'high', 'shad', 'white', 'black', 'temp', 'tint', 'vib', 'sat', 'clarity', 'sharp', 'vig'];
  const HSL_BAND_IDS = ['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta'];
  const HSL_CENTERS = [0, 30, 60, 120, 180, 240, 275, 320];

  const _cfg = {
    hdPolicyManifestUrl: DEFAULT_HD_MANIFEST_URL,
    stylePortraitManifestUrl: DEFAULT_STYLE_MANIFEST_URL,
    timeoutMs: 4000,
    inferFn: null
  };

  const _manifests = new Map(); // kind -> { available, manifest, modelUrl, reason }
  const _manifestInFlight = new Map(); // kind -> Promise
  const _photoCache = new Map(); // pid -> { styleKey, styleResult, styleInFlight, styleInFlightKey, hdKey, hdResult, hdInFlight, hdInFlightKey }

  const _stats = {
    styleInferCount: 0,
    styleCacheHit: 0,
    styleCoalesced: 0,
    styleFallbackCount: 0,
    styleLastFallback: '',
    hdInferCount: 0,
    hdCacheHit: 0,
    hdCoalesced: 0,
    hdFallbackCount: 0,
    hdLastFallback: ''
  };

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function jsRound(v) {
    return Math.floor(v + 0.5);
  }

  function pctSorted(arr, q) {
    if (!arr.length) return 0;
    arr.sort(function (a, b) { return a - b; });
    return arr[Math.min(arr.length - 1, Math.floor(arr.length * q))];
  }

  function percentileFromHist(hist, total, q) {
    const thr = total * q;
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc >= thr) return v;
    }
    return 128;
  }

  function makeCanvas(w, h) {
    if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
    if (typeof document !== 'undefined' && document.createElement) {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      return c;
    }
    return null;
  }

  function releaseCanvas(c) {
    try { if (c) { c.width = 1; c.height = 1; } } catch {}
  }

  function _imgDims(img) {
    return {
      iw: Number(img?.naturalWidth || img?.videoWidth || img?.width || 0),
      ih: Number(img?.naturalHeight || img?.videoHeight || img?.height || 0)
    };
  }

  /* =========================================================================
   * 1. Exact 36D HD Diagnostics Feature Extractor (aw_hd_diag_v1)
   *    Mirrors aperture-style-lab/contracts/reference_hd_feature_extractor.js
   * ========================================================================= */
  function analyzePatchRGBA(rgba, w, h, opts) {
    const o = opts || {};
    const rawW = o.rawW || w;
    const rawH = o.rawH || h;
    const iso = Math.max(0, Number(o.iso) || 0);
    const faceBox = Array.isArray(o.faceBox) && o.faceBox.length === 4 ? o.faceBox : null;
    const faceWidthPx = faceBox ? Math.max(0, Number(faceBox[2]) - Number(faceBox[0])) : (Number(o.faceWidthPx) || 0);
    const faceHeightPx = faceBox ? Math.max(0, Number(faceBox[3]) - Number(faceBox[1])) : 0;
    const n = w * h;

    const Y = new Float32Array(n);
    const Cb = new Float32Array(n);
    const Cr = new Float32Array(n);
    const lumHist = new Uint32Array(256);

    let ySum = 0;
    let ySqSum = 0;
    let satSum = 0;
    let hiClipCnt = 0;
    let loClipCnt = 0;

    for (let i = 0, z = 0; i < n; i++, z += 4) {
      const r = rgba[z];
      const g = rgba[z + 1];
      const b = rgba[z + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      Y[i] = y;
      Cb[i] = -0.1687 * r - 0.3313 * g + 0.5 * b;
      Cr[i] = 0.5 * r - 0.4187 * g - 0.0813 * b;
      const yf = Y[i];
      ySum += yf;
      ySqSum += yf * yf;
      if (yf > 246) hiClipCnt++;
      if (yf < 10) loClipCnt++;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      satSum += (mx - mn) / Math.max(1, mx);
      lumHist[clamp(jsRound(yf), 0, 255)]++;
    }

    const lumaMean = n ? ySum / n : 0;
    const lumaStd = n ? Math.sqrt(Math.max(0, ySqSum / n - lumaMean * lumaMean)) : 0;
    const satMean = n ? satSum / n : 0;
    const highlightClipPct = n ? (hiClipCnt / n) : 0;
    const shadowClipPct = n ? (loClipCnt / n) : 0;

    // 1. Resolution score
    const maxDim = Math.max(rawW, rawH);
    const minDim = Math.min(rawW, rawH);
    let resolutionScore = 0;
    if (maxDim < 720) resolutionScore = 95;
    else if (maxDim < 1080) resolutionScore = clamp(jsRound(90 - ((maxDim - 720) / 360) * 30), 60, 90);
    else if (maxDim < 1600) resolutionScore = clamp(jsRound(58 - ((maxDim - 1080) / 520) * 33), 25, 58);
    else if (maxDim < 2400) resolutionScore = clamp(jsRound(24 - ((maxDim - 1600) / 800) * 18), 6, 24);
    else resolutionScore = 4;
    if (faceWidthPx > 0 && faceWidthPx < 140) {
      resolutionScore = Math.max(resolutionScore, clamp(jsRound(88 - (faceWidthPx / 140) * 40), 45, 88));
    }

    // 2-5. Noise, defocus, directional anisotropy, oversharpening, skin micro-texture
    const lumFlat = [];
    const chrFlat = [];
    let lapSum = 0;
    let lapSqSum = 0;
    let lapCnt = 0;
    const dirBins = new Float64Array(8);
    let tenengradSum = 0;
    let strongEdgeCnt = 0;
    let overshootCnt = 0;
    let edgeDensityCnt = 0;
    let skinMidEnergy = 0;
    let skinFlatCnt = 0;
    let darkNoiseSum = 0;
    let darkNoiseCnt = 0;

    for (let y = 2; y < h - 2; y += 2) {
      const row = y * w;
      for (let x = 2; x < w - 2; x += 2) {
        const i = row + x;
        const y0 = Y[i];
        const gx = Y[i + 1] - Y[i - 1];
        const gy = Y[i + w] - Y[i - w];
        const agx = Math.abs(gx);
        const agy = Math.abs(gy);
        const gMag = Math.hypot(gx, gy);

        const lap9 =
          Y[i - w - 1] - 2 * Y[i - w] + Y[i - w + 1] -
          2 * Y[i - 1] + 4 * y0 - 2 * Y[i + 1] +
          Y[i + w - 1] - 2 * Y[i + w] + Y[i + w + 1];
        const lap4 = 4 * y0 - Y[i - 1] - Y[i + 1] - Y[i - w] - Y[i + w];

        lapSum += lap4;
        lapSqSum += lap4 * lap4;
        lapCnt++;
        tenengradSum += gx * gx + gy * gy;
        if (gMag > 20) edgeDensityCnt++;

        if (agx + agy < 32 && y0 >= 10 && y0 <= 246) {
          const al = Math.abs(lap9);
          lumFlat.push(al);
          const dcb = Math.abs(Cb[i] - 0.25 * (Cb[i - 1] + Cb[i + 1] + Cb[i - w] + Cb[i + w]));
          const dcr = Math.abs(Cr[i] - 0.25 * (Cr[i - 1] + Cr[i + 1] + Cr[i - w] + Cr[i + w]));
          chrFlat.push(dcb + dcr);
          if (y0 < 64) {
            darkNoiseSum += al;
            darkNoiseCnt++;
          }
        }

        const cb = Cb[i];
        const cr = Cr[i];
        if (cb >= -51 && cb <= -1 && cr >= 5 && cr <= 45 && y0 > 55 && y0 < 230) {
          skinMidEnergy += Math.abs(lap4);
          skinFlatCnt++;
        }

        if (gMag > 14) {
          let ang = Math.atan2(gy, gx);
          if (ang < 0) ang += Math.PI;
          const bin = Math.min(7, Math.floor((ang / Math.PI) * 8));
          dirBins[bin] += gMag;
        }

        if (agx > 26 && agx > agy * 1.4 && x >= 3 && x < w - 3) {
          const p0 = Y[i - 3], p1 = Y[i - 1], p2 = Y[i + 1], p3 = Y[i + 3];
          const loSide = Math.min(p0, p3);
          const hiSide = Math.max(p0, p3);
          const over = Math.max(p1 - hiSide, p2 - hiSide, loSide - p1, loSide - p2);
          strongEdgeCnt++;
          if (over > 8.5) overshootCnt++;
        } else if (agy > 26 && agy > agx * 1.4 && y >= 3 && y < h - 3) {
          const p0 = Y[i - 3 * w], p1 = Y[i - w], p2 = Y[i + w], p3 = Y[i + 3 * w];
          const loSide = Math.min(p0, p3);
          const hiSide = Math.max(p0, p3);
          const over = Math.max(p1 - hiSide, p2 - hiSide, loSide - p1, loSide - p2);
          strongEdgeCnt++;
          if (over > 8.5) overshootCnt++;
        }
      }
    }

    const sigL = pctSorted(lumFlat, 0.55) / 4.2;
    const sigC = pctSorted(chrFlat, 0.65) * 1.55;
    const isoBoost = iso >= 6400 ? 24 : iso >= 3200 ? 18 : iso >= 1600 ? 12 : iso >= 800 ? 6 : 0;
    const noiseLumScore = clamp(jsRound(sigL * 11 + isoBoost * 1.0), 0, 100);
    const noiseChromaScore = clamp(jsRound(sigC * 14 + isoBoost * 1.1), 0, 100);
    const noiseScore = clamp(jsRound(noiseLumScore * 0.55 + noiseChromaScore * 0.45), 0, 100);

    const lapMean = lapCnt ? lapSum / lapCnt : 0;
    const lapVar = lapCnt ? Math.max(0, lapSqSum / lapCnt - lapMean * lapMean) : 0;
    const tenengrad = lapCnt ? tenengradSum / lapCnt : 0;
    const edgeDensity = lapCnt ? edgeDensityCnt / lapCnt : 0;

    const noiseLapPenalty = sigL * sigL * 14;
    const effLapVar = Math.max(0, lapVar - noiseLapPenalty);
    let defocusScore = 0;
    if (effLapVar < 120) defocusScore = clamp(jsRound(92 - (effLapVar / 120) * 35), 55, 92);
    else if (effLapVar < 420) defocusScore = clamp(jsRound(55 - ((effLapVar - 120) / 300) * 35), 20, 55);
    else defocusScore = clamp(jsRound(20 - Math.min(20, ((effLapVar - 420) / 800) * 20)), 0, 20);
    if (tenengrad < 320) defocusScore = Math.max(defocusScore, clamp(jsRound((1 - tenengrad / 320) * 65), 10, 68));

    // 4-directional 2nd-derivative variances
    let d0Sum = 0, d0Sq = 0, d90Sum = 0, d90Sq = 0, d45Sum = 0, d45Sq = 0, d135Sum = 0, d135Sq = 0, dCnt = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = row + x;
        const c2 = 2 * Y[i];
        const v0 = Y[i + 1] - c2 + Y[i - 1];
        const v90 = Y[i + w] - c2 + Y[i - w];
        const v45 = Y[i + w + 1] - c2 + Y[i - w - 1];
        const v135 = Y[i + w - 1] - c2 + Y[i - w + 1];
        d0Sum += v0; d0Sq += v0 * v0;
        d90Sum += v90; d90Sq += v90 * v90;
        d45Sum += v45; d45Sq += v45 * v45;
        d135Sum += v135; d135Sq += v135 * v135;
        dCnt++;
      }
    }
    const _v = function (s, sq) { return dCnt ? Math.max(0.01, sq / dCnt - (s / dCnt) * (s / dCnt)) : 1; };
    const d0Var = _v(d0Sum, d0Sq), d90Var = _v(d90Sum, d90Sq), d45Var = _v(d45Sum, d45Sq), d135Var = _v(d135Sum, d135Sq);
    const d2Min = Math.min(d0Var, d90Var, d45Var, d135Var);
    const d2Max = Math.max(d0Var, d90Var, d45Var, d135Var);
    const d2Ratio = d2Max / Math.max(0.01, d2Min);

    let dirMin = Infinity, dirMax = 0, dirSum = 0;
    for (let b = 0; b < 8; b++) {
      const v = dirBins[b];
      dirSum += v;
      if (v > dirMax) dirMax = v;
      if (v < dirMin) dirMin = v;
    }
    const anisoRatio = dirSum > 10 ? (dirMax / Math.max(1e-3, dirMin)) : 1.0;

    // 6. JPEG 8x8 blockiness ratio
    let bDiff = 0, bCnt = 0, iDiff = 0, iCnt = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      const isBy = (y & 7) === 7;
      for (let x = 1; x < w - 1; x++) {
        const isBx = (x & 7) === 7;
        const dx = Math.abs(Y[row + x + 1] - Y[row + x]);
        const dy = Math.abs(Y[row + x + w] - Y[row + x]);
        if (isBx) { bDiff += dx; bCnt++; } else { iDiff += dx; iCnt++; }
        if (isBy) { bDiff += dy; bCnt++; } else { iDiff += dy; iCnt++; }
      }
    }
    const blockRatio = (bCnt && iCnt) ? (bDiff / bCnt) / Math.max(0.4, iDiff / iCnt) : 1.0;
    const jpegBlockScore =
      blockRatio > 1.02
        ? clamp(jsRound(((blockRatio - 1.02) / 0.34) * 95), 0, 100)
        : 0;

    const isBlurred = defocusScore >= 65 && tenengrad < 220 && jpegBlockScore < 30;
    const notCollapsedDefocus = effLapVar >= 10;
    const isStronglyDirectional = d2Ratio >= 5.2 || anisoRatio >= 5.2;
    const motionBlurScore = (isBlurred && notCollapsedDefocus && isStronglyDirectional)
      ? clamp(jsRound(52 + Math.min(43, (Math.max(d2Ratio, anisoRatio) - 4.5) * 10)), 52, 95)
      : clamp(jsRound(Math.max(0, Math.min(d2Ratio, anisoRatio) - 4.2) * 8), 0, 32);

    const overshootRatio = strongEdgeCnt >= 15 ? overshootCnt / strongEdgeCnt : 0;
    const oversharpenScore =
      overshootRatio > 0.08
        ? clamp(jsRound(((overshootRatio - 0.08) / 0.32) * 95), 0, 100)
        : 0;

    const skinPixelRatio = lapCnt ? skinFlatCnt / lapCnt : 0;
    const meanSkinLap = skinFlatCnt > 60 ? skinMidEnergy / skinFlatCnt : 5.0;
    const skinTextureLossScore =
      skinFlatCnt > 60
        ? clamp(jsRound((1 - clamp((meanSkinLap - 1.0) / 5.5, 0, 1)) * 80), 0, 85)
        : 0;

    // 9. Low-light & shadow detail loss
    let acc = 0;
    let p10 = 128, p25 = 128, p50 = 128;
    for (let b = 0; b < 256; b++) {
      acc += lumHist[b];
      if (acc >= n * 0.10 && p10 === 128 && b < 128) p10 = b;
      if (acc >= n * 0.25 && p25 === 128 && b < 128) p25 = b;
      if (acc >= n * 0.50) { p50 = b; break; }
    }
    const darkAvgNoise = darkNoiseCnt > 20 ? darkNoiseSum / darkNoiseCnt / 4.2 : 0;
    const lowLightScore = clamp(
      jsRound(clamp((105 - p25) / 85, 0, 1) * 75 + clamp((darkAvgNoise - 1.0) / 4.5, 0, 1) * 25),
      0,
      100
    );

    const faceWidthRatio = maxDim > 0 && faceWidthPx > 0 ? clamp(faceWidthPx / maxDim, 0, 1) : 0;
    const faceAreaRatio = (rawW > 0 && rawH > 0 && faceWidthPx > 0 && faceHeightPx > 0)
      ? clamp((faceWidthPx * faceHeightPx) / (rawW * rawH), 0, 1)
      : 0;

    return {
      axes: {
        resolution: resolutionScore,
        defocus: defocusScore,
        motionBlur: motionBlurScore,
        jpegBlock: jpegBlockScore,
        noiseLum: noiseLumScore,
        noiseChroma: noiseChromaScore,
        noise: noiseScore,
        oversharpen: oversharpenScore,
        skinTextureLoss: skinTextureLossScore,
        lowLight: lowLightScore
      },
      metrics: {
        rawW,
        rawH,
        maxDim,
        minDim,
        iso,
        sigL,
        sigC,
        effLapVar,
        tenengrad,
        anisoRatio,
        d2Ratio,
        blockRatio,
        overshootRatio,
        meanSkinLap,
        skinPixelRatio,
        highlightClipPct,
        shadowClipPct,
        faceWidthRatio,
        faceAreaRatio,
        hasFace: faceBox ? 1 : 0,
        p10,
        p25,
        p50,
        lumaStd,
        satMean,
        edgeDensity
      }
    };
  }

  function cropPatchRGBA(rgba, iw, ih, sx, sy, cw, ch) {
    const out = new Uint8Array(cw * ch * 4);
    for (let y = 0; y < ch; y++) {
      const srcRow = ((sy + y) * iw + sx) * 4;
      const dstRow = y * cw * 4;
      out.set(rgba.subarray(srcRow, srcRow + cw * 4), dstRow);
    }
    return out;
  }

  function _mergePatchDiag(bestDiag, d, k, state) {
    if (!bestDiag) {
      bestDiag = d;
    }
    if (d.axes.noise > state.maxNoise) {
      state.maxNoise = d.axes.noise;
      bestDiag.axes.noise = d.axes.noise;
      bestDiag.axes.noiseLum = Math.max(bestDiag.axes.noiseLum, d.axes.noiseLum);
      bestDiag.axes.noiseChroma = Math.max(bestDiag.axes.noiseChroma, d.axes.noiseChroma);
      bestDiag.metrics.sigL = Math.max(bestDiag.metrics.sigL, d.metrics.sigL);
      bestDiag.metrics.sigC = Math.max(bestDiag.metrics.sigC, d.metrics.sigC);
    }
    if (d.axes.jpegBlock > state.maxJpeg) {
      state.maxJpeg = d.axes.jpegBlock;
      bestDiag.axes.jpegBlock = d.axes.jpegBlock;
      bestDiag.metrics.blockRatio = Math.max(bestDiag.metrics.blockRatio, d.metrics.blockRatio);
    }
    if (d.axes.motionBlur > bestDiag.axes.motionBlur) {
      bestDiag.axes.motionBlur = d.axes.motionBlur;
    }
    if (d.axes.defocus > bestDiag.axes.defocus && k === 0) {
      bestDiag.axes.defocus = d.axes.defocus;
    }
    return bestDiag;
  }

  function _hdPatchCoords(iw, ih, faceBox) {
    if (Math.max(iw, ih) <= 640) {
      const sw = Math.min(iw, 512);
      const sh = Math.min(ih, 512);
      const sx = Math.floor(Math.max(0, (iw - sw) * 0.5) / 8) * 8;
      const sy = Math.floor(Math.max(0, (ih - sh) * 0.4) / 8) * 8;
      return { single: true, pw: sw, ph: sh, coords: [[sx, sy]] };
    }
    const ps = 256;
    const coords = [];
    if (faceBox) {
      const cx = (Number(faceBox[0]) + Number(faceBox[2])) * 0.5;
      const cy = (Number(faceBox[1]) + Number(faceBox[3])) * 0.5;
      coords.push([
        clamp(Math.floor((cx - ps / 2) / 8) * 8, 0, Math.max(0, iw - ps)),
        clamp(Math.floor((cy - ps / 2) / 8) * 8, 0, Math.max(0, ih - ps))
      ]);
    }
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.5) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.25) / 8) * 8]);
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.5) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.5) / 8) * 8]);
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.4) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.65) / 8) * 8]);
    return { single: false, pw: Math.min(ps, iw), ph: Math.min(ps, ih), coords: coords.slice(0, 4) };
  }

  function analyzeImageRGBA(rgba, iw, ih, opts) {
    const o = opts || {};
    const iso = Math.max(0, Number(o.iso) || 0);
    const faceBox = Array.isArray(o.faceBox) && o.faceBox.length === 4 ? o.faceBox : null;
    const plan = _hdPatchCoords(iw, ih, faceBox);

    if (plan.single) {
      const sx = plan.coords[0][0], sy = plan.coords[0][1];
      const patch = (plan.pw === iw && plan.ph === ih && sx === 0 && sy === 0)
        ? rgba
        : cropPatchRGBA(rgba, iw, ih, sx, sy, plan.pw, plan.ph);
      return analyzePatchRGBA(patch, plan.pw, plan.ph, { rawW: iw, rawH: ih, iso, faceBox });
    }

    let bestDiag = null;
    const state = { maxNoise: -1, maxJpeg: -1 };
    for (let k = 0; k < plan.coords.length; k++) {
      const sx = plan.coords[k][0];
      const sy = plan.coords[k][1];
      const patch = cropPatchRGBA(rgba, iw, ih, sx, sy, plan.pw, plan.ph);
      const d = analyzePatchRGBA(patch, plan.pw, plan.ph, { rawW: iw, rawH: ih, iso, faceBox });
      bestDiag = _mergePatchDiag(bestDiag, d, k, state);
    }
    return bestDiag;
  }

  function diagToFeatures36(diag) {
    const a = diag.axes;
    const m = diag.metrics;
    const f = new Float32Array(36);
    f[0] = a.noiseLum / 100;
    f[1] = a.noiseChroma / 100;
    f[2] = a.noise / 100;
    f[3] = clamp(m.sigL / 10, 0, 2);
    f[4] = clamp(m.sigC / 10, 0, 2);
    f[5] = clamp(m.sigC / Math.max(0.1, m.sigL + m.sigC), 0, 1);
    f[6] = a.lowLight / 100;
    f[7] = m.p10 / 255;
    f[8] = m.p25 / 255;
    f[9] = m.p50 / 255;
    f[10] = a.defocus / 100;
    f[11] = a.motionBlur / 100;
    f[12] = clamp(Math.log1p(Math.max(0, m.effLapVar)) / 8.0, 0, 2);
    f[13] = clamp(Math.log1p(Math.max(0, m.tenengrad)) / 10.0, 0, 2);
    f[14] = clamp(Math.log1p(Math.max(0, m.d2Ratio)) / 4.0, 0, 2);
    f[15] = clamp(Math.log1p(Math.max(0, m.anisoRatio)) / 4.0, 0, 2);
    f[16] = a.jpegBlock / 100;
    f[17] = clamp((m.blockRatio - 1.0) / 0.5, -1, 2);
    f[18] = a.oversharpen / 100;
    f[19] = clamp(m.overshootRatio, 0, 1);
    f[20] = a.skinTextureLoss / 100;
    f[21] = clamp(m.skinPixelRatio, 0, 1);
    f[22] = clamp(Math.log1p(Math.max(0, m.meanSkinLap)) / 4.0, 0, 2);
    f[23] = clamp(m.highlightClipPct, 0, 1);
    f[24] = clamp(m.shadowClipPct, 0, 1);
    f[25] = clamp(m.faceWidthRatio, 0, 1);
    f[26] = clamp(m.faceAreaRatio, 0, 1);
    f[27] = m.hasFace ? 1.0 : 0.0;
    f[28] = clamp(Math.log1p(Math.max(0, m.maxDim)) / 10.0, 0, 2);
    f[29] = clamp(Math.log1p(Math.max(0, m.minDim)) / 10.0, 0, 2);
    f[30] = m.iso > 0 ? clamp(Math.log1p(m.iso) / 11.0, 0, 2) : 0.0;
    f[31] = m.iso > 0 ? 1.0 : 0.0;
    f[32] = clamp((m.rawW / Math.max(1, m.rawH)) / 2.5, 0, 2);
    f[33] = clamp(m.lumaStd / 128.0, 0, 2);
    f[34] = clamp(m.satMean, 0, 1);
    f[35] = clamp(m.edgeDensity, 0, 1);
    return f;
  }

  function extractHdFeaturesFromRGBA(rgba, iw, ih, opts) {
    return diagToFeatures36(analyzeImageRGBA(rgba, iw, ih, opts));
  }

  function extractHdFeaturesFromElement(img, opts) {
    const { iw, ih } = _imgDims(img);
    if (!iw || !ih) return null;
    const o = opts || {};
    const iso = Math.max(0, Number(o.iso) || 0);
    const faceBox = Array.isArray(o.faceBox) && o.faceBox.length === 4 ? o.faceBox : null;
    const plan = _hdPatchCoords(iw, ih, faceBox);
    const c = makeCanvas(plan.pw, plan.ph);
    if (!c) return null;
    try {
      const g = c.getContext('2d', { willReadFrequently: true });
      if (!g) return null;
      let bestDiag = null;
      const state = { maxNoise: -1, maxJpeg: -1 };
      for (let k = 0; k < plan.coords.length; k++) {
        const sx = plan.coords[k][0];
        const sy = plan.coords[k][1];
        g.clearRect(0, 0, plan.pw, plan.ph);
        g.drawImage(img, sx, sy, plan.pw, plan.ph, 0, 0, plan.pw, plan.ph);
        const id = g.getImageData(0, 0, plan.pw, plan.ph);
        const d = analyzePatchRGBA(id.data, plan.pw, plan.ph, { rawW: iw, rawH: ih, iso, faceBox });
        bestDiag = _mergePatchDiag(bestDiag, d, k, state);
      }
      if (!bestDiag) return null;
      return { features36: diagToFeatures36(bestDiag), diag36: bestDiag };
    } catch {
      return null;
    } finally {
      releaseCanvas(c);
    }
  }

  function computeBaselineHdPolicyFromDiag(diag) {
    const a = diag.axes;
    const m = diag.metrics;
    const maxDim = m.maxDim || 0;
    const runNr = maxDim >= 256 ? (a.noise >= 30 || a.noiseChroma >= 38) : (a.noise >= 55);
    const nrStrength = runNr ? clamp(jsRound(35 + a.noise * 0.65), 35, 96) : 0;
    const fgRatio = runNr ? (a.noise >= 55 ? 86 : a.noise >= 42 ? 72 : 55) : 50;
    const sharpenAtten = a.oversharpen >= 30 ? clamp(1.0 - (a.oversharpen - 20) / 100, 0.35, 0.9) : 1.0;
    const isTrueMotionBlur = a.motionBlur >= 48 && a.motionBlur >= a.defocus * 0.90;

    let hdStrength = 0;
    if (runNr && a.noise >= 42 && maxDim >= 400) {
      hdStrength = 0;
    } else if (isTrueMotionBlur) {
      hdStrength = 85;
    } else if (a.resolution >= 60 && maxDim < 400) {
      hdStrength = clamp(jsRound((68 + a.defocus * 0.16) * sharpenAtten), 42, 92);
    } else if (a.resolution >= 60) {
      hdStrength = clamp(jsRound((60 + a.defocus * 0.14) * sharpenAtten), 38, 86);
    } else if (a.jpegBlock >= 32 || (a.defocus >= 36 && !runNr) || a.resolution >= 28) {
      hdStrength = clamp(jsRound((52 + Math.max(a.defocus, a.jpegBlock) * 0.28) * sharpenAtten), 30, 82);
    } else {
      hdStrength = a.oversharpen >= 45 ? 0 : 32;
    }

    const skinHlfFactor = a.skinTextureLoss >= 45 ? 1.15 : a.noise >= 55 ? 0.85 : 1.0;
    const skinHlf = clamp(jsRound(skinHlfFactor * 75), 40, 100);
    const skinProt = clamp(jsRound(58 + a.skinTextureLoss * 0.25 - a.noise * 0.08), 40, 88);
    const eye = clamp(jsRound((68 + a.defocus * 0.28) * sharpenAtten), 28, 92);
    const hair = clamp(jsRound((66 + a.defocus * 0.26) * sharpenAtten), 28, 90);
    const eyebrow = clamp(jsRound((52 + a.defocus * 0.24) * sharpenAtten), 22, 82);
    const lip = clamp(jsRound((28 + a.defocus * 0.12) * sharpenAtten), 12, 55);
    const irisLift = clamp(jsRound(50 + a.lowLight * 0.15 - a.oversharpen * 0.12), 25, 78);
    const bgCalm = clamp(jsRound(54 + a.noise * 0.25), 40, 88);
    const isoBoost = m.iso >= 6400 ? 24 : m.iso >= 3200 ? 18 : m.iso >= 1600 ? 12 : m.iso >= 800 ? 6 : 0;
    const nrCol = clamp(jsRound(m.sigC * 14 + isoBoost * 1.2), 20, 92);
    const nrLum = clamp(jsRound(m.sigL * 11 + isoBoost * 1.1), 16, 85);
    const sharp = clamp(jsRound((a.noiseLum * 0.28 + Math.max(0, a.defocus - 25) * 0.18) * sharpenAtten), 0, 32);
    const clarity = a.oversharpen >= 45
      ? clamp(jsRound(-10 - (a.oversharpen - 45) * 0.25), -28, 0)
      : clamp(jsRound(a.defocus * 0.12 - a.noise * 0.10), -18, 18);

    return {
      nrStrength, fgRatio, hdStrength, skinProt, skinHlf,
      eye, hair, sharp, clarity, eyebrow, lip, irisLift, bgCalm, nrCol, nrLum
    };
  }

  /* =========================================================================
   * 2. Exact 68D Style Feature Extractor (aw_160x120_v1)
   *    Mirrors aperture-style-lab/contracts/reference_feature_extractor.js
   * ========================================================================= */
  function extractFeaturesFromRGBA(rgba, w, h) {
    const width = w || 160;
    const height = h || 120;
    const nPx = width * height;
    const out = new Float32Array(68);
    if (!rgba || rgba.length < nPx * 4) {
      throw new Error('RGBA buffer too short: expected ' + (nPx * 4) + ', got ' + (rgba ? rgba.length : 0));
    }

    const histY = new Uint32Array(256);
    const hist16 = new Uint32Array(16);
    const histSat = new Uint32Array(256);
    const yFloatGrid = new Float64Array(nPx);
    const validGrid = new Uint8Array(nPx);

    let total = 0, darkCnt = 0, brightCnt = 0, midCnt = 0;
    let midSumR = 0, midSumG = 0, midSumB = 0;
    let sumSat = 0, sumYFloat = 0, sumY2Float = 0;

    const zCnt = [0, 0, 0], zR = [0, 0, 0], zG = [0, 0, 0], zB = [0, 0, 0];
    let skinCnt = 0, skinSumY = 0, skinSumR = 0, skinSumG = 0, skinSumB = 0, skinSumSat = 0;

    const bandWeight = new Float64Array(8);
    const bandSatSum = new Float64Array(8);

    let centerCnt = 0, centerSumY = 0, centerSumSat = 0;
    let edgeCnt = 0, edgeSumY = 0, edgeSumSat = 0;
    const cx = width * 0.5;
    const cy = height * 0.5;

    const blockW = Math.ceil(width / 10);
    const blockH = Math.ceil(height / 10);
    const blockCount = blockW * blockH;
    const blockSumY = new Float64Array(blockCount);
    const blockCnt = new Uint32Array(blockCount);

    const nBands = HSL_CENTERS.length;
    const lastCenter = HSL_CENTERS[nBands - 1];
    const firstCenter = HSL_CENTERS[0];
    const wrapSpan = 360 - lastCenter + firstCenter;

    for (let py = 0; py < height; py++) {
      const by = Math.floor(py / 10);
      const ny = (py + 0.5 - cy) / cy;
      for (let px = 0; px < width; px++) {
        const idx = py * width + px;
        const off = idx * 4;
        if (rgba[off + 3] < 128) continue;

        const r = rgba[off];
        const g = rgba[off + 1];
        const b = rgba[off + 2];

        const yF = 0.299 * r + 0.587 * g + 0.114 * b;
        const yU8 = clamp(jsRound(yF), 0, 255);
        yFloatGrid[idx] = yF;
        validGrid[idx] = 1;

        histY[yU8]++;
        hist16[yU8 >> 4]++;
        total++;
        sumYFloat += yF;
        sumY2Float += yF * yF;

        if (yU8 < 16) darkCnt++;
        if (yU8 > 242) brightCnt++;
        if (yU8 > 28 && yU8 < 228) {
          midSumR += r; midSumG += g; midSumB += b; midCnt++;
        }

        const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
        const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
        const satHsv = mx > 0 ? (mx - mn) / mx : 0;
        sumSat += satHsv;
        histSat[clamp(jsRound(satHsv * 255), 0, 255)]++;

        const z = yU8 < 64 ? 0 : (yU8 < 192 ? 1 : 2);
        zCnt[z]++; zR[z] += r; zG[z] += g; zB[z] += b;

        const rn = r / 255, gn = g / 255, bn = b / 255;
        const rbDiff = rn - bn;
        if (rn > gn && gn > bn && rbDiff > 0.06 && rbDiff < 0.45) {
          skinCnt++; skinSumY += yF; skinSumR += r; skinSumG += g; skinSumB += b; skinSumSat += satHsv;
        }

        const mxn = mx / 255, mnn = mn / 255, dn = mxn - mnn;
        if (dn > 1e-6) {
          const lHsl = (mxn + mnn) * 0.5;
          const sHsl = lHsl > 0.5 ? dn / (2 - mxn - mnn) : dn / (mxn + mnn);
          if (sHsl >= 0.08) {
            let hSeg;
            if (mx === r) hSeg = (gn - bn) / dn + (gn < bn ? 6 : 0);
            else if (mx === g) hSeg = (bn - rn) / dn + 2;
            else hSeg = (rn - gn) / dn + 4;
            const hDeg = (hSeg * 60 + 360) % 360;

            let iA = nBands - 1, iB = 0, span = wrapSpan;
            let dist = hDeg >= lastCenter ? hDeg - lastCenter : hDeg + (360 - lastCenter);
            for (let i = 0; i < nBands - 1; i++) {
              const c0 = HSL_CENTERS[i], c1 = HSL_CENTERS[i + 1];
              if (hDeg >= c0 && hDeg < c1) {
                iA = i; iB = i + 1; span = c1 - c0; dist = hDeg - c0; break;
              }
            }
            const t = span > 0 ? clamp(dist / span, 0, 1) : 0;
            const wB = 0.5 * (1 - Math.cos(Math.PI * t));
            const wA = 1 - wB;
            bandWeight[iA] += wA; bandWeight[iB] += wB;
            bandSatSum[iA] += wA * sHsl; bandSatSum[iB] += wB * sHsl;
          }
        }

        const nx = (px + 0.5 - cx) / cx;
        const dNorm = Math.hypot(nx, ny);
        if (dNorm <= 0.55) {
          centerCnt++; centerSumY += yF; centerSumSat += satHsv;
        } else if (dNorm >= 0.85) {
          edgeCnt++; edgeSumY += yF; edgeSumSat += satHsv;
        }

        const bIdx = by * blockW + Math.floor(px / 10);
        blockSumY[bIdx] += yF;
        blockCnt[bIdx]++;
      }
    }

    if (total === 0) return out;

    const p5U8 = percentileFromHist(histY, total, 0.05);
    const p50U8 = percentileFromHist(histY, total, 0.50);
    const p95U8 = percentileFromHist(histY, total, 0.95);
    let rbBias = 0, gmBias = 0;
    if (midCnt > 40) {
      const mR = midSumR / midCnt, mG = midSumG / midCnt, mB = midSumB / midCnt;
      const mY = Math.max(32, (mR + mG + mB) / 3);
      rbBias = clamp((mR - mB) / mY, -1, 1);
      gmBias = clamp((mG - (mR + mB) * 0.5) / mY, -1, 1);
    }

    let k = 0;
    out[k++] = p5U8 / 255;
    out[k++] = p50U8 / 255;
    out[k++] = p95U8 / 255;
    out[k++] = (p95U8 - p5U8) / 255;
    out[k++] = darkCnt / total;
    out[k++] = brightCnt / total;
    out[k++] = sumSat / total;
    out[k++] = rbBias;
    out[k++] = gmBias;

    const meanYRaw = sumYFloat / total;
    const variance = Math.max(0, sumY2Float / total - meanYRaw * meanYRaw);
    out[k++] = percentileFromHist(histY, total, 0.01) / 255;
    out[k++] = percentileFromHist(histY, total, 0.10) / 255;
    out[k++] = percentileFromHist(histY, total, 0.25) / 255;
    out[k++] = percentileFromHist(histY, total, 0.75) / 255;
    out[k++] = percentileFromHist(histY, total, 0.90) / 255;
    out[k++] = meanYRaw / 255;
    out[k++] = clamp(Math.sqrt(variance) / 128, 0, 2);

    for (let i = 0; i < 16; i++) out[k++] = hist16[i] / total;

    for (let z = 0; z < 3; z++) {
      const cnt = zCnt[z];
      out[k++] = cnt / total;
      if (cnt >= 16) {
        const mr = zR[z] / cnt, mg = zG[z] / cnt, mb = zB[z] / cnt;
        const my = Math.max(16, (mr + mg + mb) / 3);
        out[k++] = clamp((mr - mb) / my, -1, 1);
        out[k++] = clamp((mg - 0.5 * (mr + mb)) / my, -1, 1);
      } else {
        out[k++] = 0; out[k++] = 0;
      }
    }

    out[k++] = percentileFromHist(histSat, total, 0.25) / 255;
    out[k++] = percentileFromHist(histSat, total, 0.50) / 255;
    out[k++] = percentileFromHist(histSat, total, 0.90) / 255;
    out[k++] = skinCnt / total;
    if (skinCnt >= 16) {
      const sr = skinSumR / skinCnt, sg = skinSumG / skinCnt, sb = skinSumB / skinCnt;
      const sy = Math.max(16, (sr + sg + sb) / 3);
      out[k++] = (skinSumY / skinCnt) / 255;
      out[k++] = clamp((sr - sb) / sy, -1, 1);
      out[k++] = skinSumSat / skinCnt;
    } else {
      out[k++] = 0; out[k++] = 0; out[k++] = 0;
    }

    for (let i = 0; i < 8; i++) out[k++] = bandWeight[i] / total;
    for (let i = 0; i < 8; i++) out[k++] = bandWeight[i] >= 1.0 ? bandSatSum[i] / bandWeight[i] : 0;

    let edgeCenterLumaRatio = 0, edgeCenterSatRatio = 0;
    if (centerCnt > 0 && edgeCnt > 0) {
      edgeCenterLumaRatio = clamp(((edgeSumY / edgeCnt) + 1) / ((centerSumY / centerCnt) + 1) - 1, -1, 1);
      edgeCenterSatRatio = clamp(((edgeSumSat / edgeCnt) + 0.05) / ((centerSumSat / centerCnt) + 0.05) - 1, -1, 1);
    }
    out[k++] = edgeCenterLumaRatio;
    out[k++] = edgeCenterSatRatio;

    const blockMean = new Float64Array(blockCount);
    for (let bi = 0; bi < blockCount; bi++) {
      if (blockCnt[bi] > 0) blockMean[bi] = blockSumY[bi] / blockCnt[bi];
    }
    let lcSum = 0;
    for (let py = 0; py < height; py++) {
      const by = Math.floor(py / 10);
      for (let px = 0; px < width; px++) {
        const idx = py * width + px;
        if (!validGrid[idx]) continue;
        lcSum += Math.abs(yFloatGrid[idx] - blockMean[by * blockW + Math.floor(px / 10)]);
      }
    }
    out[k++] = clamp((lcSum / total / 255) * 4.0, 0, 1);

    let edgeSum = 0, edgePxCnt = 0;
    for (let py = 1; py < height - 1; py++) {
      for (let px = 1; px < width - 1; px++) {
        const idx = py * width + px;
        if (!validGrid[idx] || !validGrid[idx - 1] || !validGrid[idx + 1] || !validGrid[idx - width] || !validGrid[idx + width]) continue;
        const avg = 0.25 * (yFloatGrid[idx - 1] + yFloatGrid[idx + 1] + yFloatGrid[idx - width] + yFloatGrid[idx + width]);
        edgeSum += Math.abs(yFloatGrid[idx] - avg);
        edgePxCnt++;
      }
    }
    out[k++] = edgePxCnt > 0 ? clamp((edgeSum / edgePxCnt / 255) * 4.0, 0, 1) : 0;

    return out;
  }

  function computeHeuristicBase(rgba, w, h) {
    const width = w || 160;
    const height = h || 120;
    const nPx = width * height;
    const base = {
      exp: 0, con: 0, high: 0, shad: 0, white: 0, black: 0,
      temp: 0, tint: 0, vib: 0, sat: 0, clarity: 0, sharp: 0, vig: 0
    };
    const hist = new Uint32Array(256);
    let total = 0, darkCnt = 0, brightCnt = 0, midCnt = 0, sumR = 0, sumG = 0, sumB = 0, sumSat = 0;
    for (let i = 0; i < nPx * 4; i += 4) {
      if (rgba[i + 3] < 128) continue;
      const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
      const y = clamp(jsRound(0.299 * r + 0.587 * g + 0.114 * b), 0, 255);
      hist[y]++; total++;
      if (y < 16) darkCnt++;
      if (y > 242) brightCnt++;
      if (y > 28 && y < 228) { sumR += r; sumG += g; sumB += b; midCnt++; }
      const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
      const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
      if (mx > 0) sumSat += (mx - mn) / mx;
    }
    if (!total) return base;
    const p5 = percentileFromHist(hist, total, 0.05);
    const p50 = percentileFromHist(hist, total, 0.50);
    const p95 = percentileFromHist(hist, total, 0.95);
    const darkPct = (darkCnt * 100) / total;
    const brightPct = (brightCnt * 100) / total;
    const dr = p95 - p5;
    const avgSat = sumSat / total;
    base.exp = clamp(jsRound((124 - p50) * 0.48), -28, 32);
    if (brightPct > 1.5 || p95 > 236) base.high = clamp(-jsRound(12 + brightPct * 3.2 + (p95 - 232) * 0.6), -46, -10);
    if (darkPct > 2.5 || p5 < 22) base.shad = clamp(jsRound(10 + darkPct * 2.4 + (22 - p5) * 0.5), 10, 38);
    if (dr < 145) base.con = clamp(jsRound((145 - dr) * 0.22), 6, 20);
    else if (dr > 228) base.con = -6;
    if (midCnt > 40) {
      const mR = sumR / midCnt, mG = sumG / midCnt, mB = sumB / midCnt;
      const mY = Math.max(32, (mR + mG + mB) / 3);
      base.temp = clamp(jsRound(-((mR - mB) / mY) * 52), -30, 30);
      base.tint = clamp(jsRound(-((mG - (mR + mB) * 0.5) / mY) * 42), -16, 16);
    }
    if (avgSat < 0.22) base.vib = clamp(jsRound((0.24 - avgSat) * 90), 6, 18);
    else if (avgSat > 0.48) base.vib = -6;
    return base;
  }

  function extractStyleFeaturesFromElement(img, width, height) {
    const { iw, ih } = _imgDims(img);
    if (!iw || !ih) return null;
    const sw = width || 160;
    const sh = height || 120;
    const c = makeCanvas(sw, sh);
    if (!c) return null;
    try {
      const ctx = c.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.imageSmoothingEnabled = true;
      if ('imageSmoothingQuality' in ctx) ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, sw, sh);
      const id = ctx.getImageData(0, 0, sw, sh);
      return extractFeaturesFromRGBA(id.data, sw, sh);
    } catch {
      return null;
    } finally {
      releaseCanvas(c);
    }
  }

  /* =========================================================================
   * 3. Manifest Loader (Drop-In Replacement Ready)
   * ========================================================================= */
  function _manifestUrlFor(kind) {
    return kind === 'hd_policy' ? _cfg.hdPolicyManifestUrl : _cfg.stylePortraitManifestUrl;
  }

  function _validateManifest(mf) {
    if (!mf || typeof mf !== 'object') return 'INVALID_MANIFEST';
    if (!mf.model || typeof mf.model.file !== 'string' || !mf.model.file) return 'MISSING_MODEL_FILE';
    if (!mf.input || !Array.isArray(mf.input.shape) || mf.input.shape.length < 2) return 'MISSING_INPUT_SHAPE';
    if (!mf.output || !Array.isArray(mf.output.keys) || !mf.output.keys.length) return 'MISSING_OUTPUT_KEYS';
    if (!mf.output.ranges || typeof mf.output.ranges !== 'object') return 'MISSING_OUTPUT_RANGES';
    return '';
  }

  async function loadManifest(kind) {
    if (_manifests.has(kind)) {
      const cached = _manifests.get(kind);
      return cached.available ? cached : null;
    }
    if (_manifestInFlight.has(kind)) {
      return await _manifestInFlight.get(kind);
    }
    const url = _manifestUrlFor(kind);
    const prom = (async () => {
      if (typeof fetch !== 'function' || (typeof location !== 'undefined' && location.protocol === 'file:')) {
        const miss = { available: false, reason: 'FETCH_UNAVAILABLE' };
        _manifests.set(kind, miss);
        return null;
      }
      try {
        const base = typeof location !== 'undefined' ? location.href : '';
        const absManifestUrl = base ? new URL(url, base).href : url;
        const fetchManifestOnce = async (targetUrl, cacheMode) => {
          const res = await fetch(targetUrl, { cache: cacheMode });
          if (!res.ok) return { ok: false, reason: 'HTTP_' + res.status };
          const ct = (res.headers.get('content-type') || '').toLowerCase();
          if (ct.includes('text/html')) return { ok: false, reason: 'HTML_RESPONSE' };
          const mf = await res.json();
          const err = _validateManifest(mf);
          if (err) return { ok: false, reason: err };
          return { ok: true, mf };
        };
        let loaded = await fetchManifestOnce(absManifestUrl, 'no-cache');
        if (!loaded.ok) {
          // One-shot cache-busting retry for transient/stale 404 or corrupt manifest cache
          try {
            if (typeof caches !== 'undefined') {
              const names = await caches.keys().catch(() => []);
              for (const n of names) {
                if (/aw|onnx|r2|model|ai/i.test(n)) {
                  const c = await caches.open(n);
                  await c.delete(absManifestUrl).catch(() => {});
                }
              }
            }
          } catch {}
          const retryU = new URL(absManifestUrl);
          retryU.searchParams.set('retry', String(Date.now()));
          loaded = await fetchManifestOnce(retryU.href, 'no-store');
        }
        if (!loaded.ok) {
          _manifests.set(kind, { available: false, reason: loaded.reason });
          return null;
        }
        const mf = loaded.mf;
        let modelUrl = new URL(mf.model.file, absManifestUrl).href;
        const hashTag = typeof mf.model.sha256 === 'string' && mf.model.sha256.length >= 8
          ? 'h=' + encodeURIComponent(mf.model.sha256.slice(0, 12))
          : (mf.model.size_bytes ? 's=' + encodeURIComponent(String(mf.model.size_bytes)) : '');
        if (hashTag) modelUrl += (modelUrl.includes('?') ? '&' : '?') + hashTag;
        const rec = { available: true, manifest: mf, manifestUrl: absManifestUrl, modelUrl, reason: '' };
        _manifests.set(kind, rec);
        return rec;
      } catch (e) {
        _manifests.set(kind, { available: false, reason: e?.message || 'MANIFEST_FETCH_ERROR' });
        return null;
      } finally {
        _manifestInFlight.delete(kind);
      }
    })();
    _manifestInFlight.set(kind, prom);
    return await prom;
  }

  /* =========================================================================
   * 4. Guarded Vector Inference (Timeout + NaN/Inf/Shape Defense)
   * ========================================================================= */
  async function _runInferenceGuarded(kind, mfRec, features) {
    const mf = mfRec.manifest;
    const shape = mf.input.shape;
    const expectedIn = Number(shape[shape.length - 1] || 0);
    const keys = mf.output.keys;

    if (!features || features.length !== expectedIn) {
      return { ok: false, reason: 'INPUT_DIM_MISMATCH' };
    }
    const cleanIn = new Float32Array(expectedIn);
    for (let i = 0; i < expectedIn; i++) {
      const v = Number(features[i]);
      cleanIn[i] = Number.isFinite(v) ? v : 0;
    }

    const timeoutMs = Math.max(20, Number(_cfg.timeoutMs) || 4000);
    const runPromise = (async () => {
      if (typeof _cfg.inferFn === 'function') {
        const res = await _cfg.inferFn({
          kind,
          manifest: mf,
          modelUrl: mfRec.modelUrl,
          inputName: mf.input.name,
          inputShape: shape,
          inputData: cleanIn,
          outputName: mf.output.name
        });
        if (res instanceof Float32Array) return { arr: res, provider: 'custom', ms: 0 };
        if (ArrayBuffer.isView(res)) return { arr: new Float32Array(res.buffer, res.byteOffset, res.byteLength / 4), provider: 'custom', ms: 0 };
        if (Array.isArray(res)) return { arr: Float32Array.from(res), provider: 'custom', ms: 0 };
        if (res && res.output) {
          const buf = res.output;
          const outArr = buf instanceof Float32Array ? buf : new Float32Array(buf);
          return { arr: outArr, provider: res.provider || 'custom', ms: Number(res.ms) || 0 };
        }
        throw new Error('INVALID_INFER_RETURN');
      }
      if (!AW.AiClient?.canUseWorker?.() || typeof AW.AiClient.runVector !== 'function') {
        throw new Error('WORKER_UNAVAILABLE');
      }
      const wRes = await AW.AiClient.runVector({
        modelKey: 'policy:' + kind + ':' + (mf.policy_name || mf.style_name || kind),
        modelUrl: mfRec.modelUrl,
        inputName: mf.input.name,
        inputShape: shape,
        inputData: cleanIn,
        outputName: mf.output.name,
        timeoutMs
      });
      const arr = wRes.output instanceof Float32Array ? wRes.output : new Float32Array(wRes.output);
      return { arr, provider: wRes.provider || 'wasm', ms: Number(wRes.ms) || 0 };
    })();

    let timer = null;
    try {
      const result = await Promise.race([
        runPromise,
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error('TIMEOUT')), timeoutMs);
        })
      ]);
      if (!result || !result.arr || result.arr.length !== keys.length) {
        return { ok: false, reason: 'OUTPUT_DIM_MISMATCH' };
      }
      const outCopy = new Float32Array(keys.length);
      const rawMap = {};
      for (let i = 0; i < keys.length; i++) {
        const val = Number(result.arr[i]);
        if (!Number.isFinite(val)) {
          return { ok: false, reason: 'NON_FINITE_OUTPUT_' + keys[i] };
        }
        outCopy[i] = val;
        rawMap[keys[i]] = val;
      }
      return { ok: true, output: outCopy, rawMap, provider: result.provider, ms: result.ms };
    } catch (e) {
      return { ok: false, reason: e?.message || 'INFERENCE_ERROR' };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  /* =========================================================================
   * 5. Safety Rails & Output Mapping
   * ========================================================================= */
  function _rangeFor(mf, key, fallbackLo, fallbackHi) {
    const r = mf?.output?.ranges?.[key];
    if (Array.isArray(r) && r.length === 2) return [Number(r[0]), Number(r[1])];
    return [fallbackLo, fallbackHi];
  }

  function applyHdPolicyWithSafetyRails(baseRoute, diag, rawMap, manifest) {
    const a = diag?.axes || {};
    const m = diag?.metrics || {};
    const maxDim = Number(m.maxDim) || 0;
    const baseline = diag ? computeBaselineHdPolicyFromDiag(diag) : {
      nrStrength: 0, fgRatio: 50, hdStrength: 32, skinProt: 60, skinHlf: 75,
      eye: 72, hair: 72, sharp: 12, clarity: 0, eyebrow: 58, lip: 30,
      irisLift: 52, bgCalm: 58, nrCol: 24, nrLum: 18
    };
    const isResidual = manifest?.output?.mode === 'baseline_residual';
    const keys = manifest?.output?.keys || Object.keys(baseline);
    const merged = { ...baseline };

    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      if (!Object.prototype.hasOwnProperty.call(rawMap, k)) continue;
      const v = Number(rawMap[k]);
      if (!Number.isFinite(v)) continue;
      const [lo, hi] = _rangeFor(manifest, k, k === 'clarity' ? -100 : 0, 100);
      const val = isResidual ? (baseline[k] || 0) + v : v;
      merged[k] = clamp(Math.round(val), lo, hi);
    }

    const runNr = baseRoute ? !!baseRoute.runNr : (maxDim >= 256 ? (a.noise >= 30 || a.noiseChroma >= 38) : (a.noise >= 55));
    let nrStrength = runNr ? clamp(Math.round(merged.nrStrength), 20, 96) : 0;
    const fgRatio = runNr ? clamp(Math.round(merged.fgRatio), 20, 95) : clamp(Math.round(merged.fgRatio), 0, 100);
    let hdStrength = clamp(Math.round(merged.hdStrength), 0, 100);
    let eye = clamp(Math.round(merged.eye), 0, 100);
    let hair = clamp(Math.round(merged.hair), 0, 100);
    let eyebrow = clamp(Math.round(merged.eyebrow), 0, 100);
    let lip = clamp(Math.round(merged.lip), 0, 100);
    let sharp = clamp(Math.round(merged.sharp), 0, 100);
    let clarity = clamp(Math.round(merged.clarity), -100, 100);
    const skinProt = clamp(Math.round(merged.skinProt), 0, 100);
    const skinHlf = clamp(Math.round(merged.skinHlf), 0, 100);
    const irisLift = clamp(Math.round(merged.irisLift), 0, 100);
    const bgCalm = clamp(Math.round(merged.bgCalm), 0, 100);
    const nrCol = clamp(Math.round(merged.nrCol), 0, 100);
    const nrLum = clamp(Math.round(merged.nrLum), 0, 100);

    // P0-1: NEVER amplify high-ISO noise with SR on >= 400px images
    if (runNr && (a.noise || 0) >= 42 && maxDim >= 400) {
      hdStrength = 0;
    }

    // Oversharpening attenuation guard
    const over = Number(a.oversharpen) || 0;
    const sharpenAtten = over >= 30 ? clamp(1.0 - (over - 20) / 100, 0.35, 0.9) : 1.0;
    if (over >= 30) {
      sharp = Math.min(sharp, Math.round(32 * sharpenAtten));
      eye = clamp(Math.round(eye * sharpenAtten), 20, Math.round(92 * sharpenAtten));
      hair = clamp(Math.round(hair * sharpenAtten), 20, Math.round(90 * sharpenAtten));
      eyebrow = clamp(Math.round(eyebrow * sharpenAtten), 18, Math.round(82 * sharpenAtten));
      lip = clamp(Math.round(lip * sharpenAtten), 10, Math.round(55 * sharpenAtten));
      hdStrength = Math.min(hdStrength, Math.round(92 * sharpenAtten));
    }
    if (over >= 45) {
      clarity = Math.min(clarity, 0);
      sharp = Math.min(sharp, Math.round(12 * sharpenAtten));
      if (baseRoute && baseRoute.hdStrength === 0) hdStrength = 0;
    }

    const glassesProtect = Number(manifest?.output?.safety_guards?.glassesProtect ?? 85);

    return {
      nrStrength,
      fgRatio,
      hdStrength,
      portraitParams: {
        skinProt,
        skinHlf,
        eye,
        hair,
        eyebrow,
        lip,
        irisLift,
        bgCalm,
        glassesProtect
      },
      detailParams: {
        sharp,
        clarity,
        nrCol,
        nrLum
      },
      rawParams: merged
    };
  }

  function parseStyleOutputToTargets(rawMap, manifest, heuristicBase) {
    const keys = manifest?.output?.keys || GLOBAL_KEYS;
    const isResidual = manifest?.output?.mode === 'residual';
    const targetG = {};
    for (let i = 0; i < GLOBAL_KEYS.length; i++) {
      const k = GLOBAL_KEYS[i];
      const base = isResidual && heuristicBase ? (Number(heuristicBase[k]) || 0) : 0;
      const raw = Object.prototype.hasOwnProperty.call(rawMap, k) ? Number(rawMap[k]) : 0;
      const [lo, hi] = _rangeFor(manifest, k, k === 'sharp' ? 0 : -100, 100);
      targetG[k] = clamp(Math.round(base + (Number.isFinite(raw) ? raw : 0)), lo, hi);
    }

    let hasAnyHsl = false;
    const targetHsl = { h: [0, 0, 0, 0, 0, 0, 0, 0], s: [0, 0, 0, 0, 0, 0, 0, 0], l: [0, 0, 0, 0, 0, 0, 0, 0] };
    for (const ch of ['h', 's', 'l']) {
      for (let bi = 0; bi < HSL_BAND_IDS.length; bi++) {
        const key = 'hsl_' + ch + '_' + HSL_BAND_IDS[bi];
        if (keys.includes(key) && Object.prototype.hasOwnProperty.call(rawMap, key)) {
          hasAnyHsl = true;
          const [lo, hi] = _rangeFor(manifest, key, -100, 100);
          targetHsl[ch][bi] = clamp(Math.round(Number(rawMap[key]) || 0), lo, hi);
        }
      }
    }

    let hasAnyCurve = false;
    const targetCurve = { hl: 0, lt: 0, dk: 0 };
    for (const ck of ['hl', 'lt', 'dk']) {
      const key = 'curve_' + ck;
      if (keys.includes(key) && Object.prototype.hasOwnProperty.call(rawMap, key)) {
        hasAnyCurve = true;
        const [lo, hi] = _rangeFor(manifest, key, -100, 100);
        targetCurve[ck] = clamp(Math.round(Number(rawMap[key]) || 0), lo, hi);
      }
    }

    return {
      targetG,
      targetHsl: hasAnyHsl ? targetHsl : null,
      targetCurve: hasAnyCurve ? targetCurve : null
    };
  }

  /* =========================================================================
   * 6. Per-Photo Cache & Public Async API
   * ========================================================================= */
  function _getEntry(pid) {
    let e = _photoCache.get(pid);
    if (!e) {
      e = {
        styleKey: '', styleResult: null, styleInFlight: null, styleInFlightKey: '',
        hdKey: '', hdResult: null, hdInFlight: null, hdInFlightKey: ''
      };
      _photoCache.set(pid, e);
    }
    return e;
  }

  function _styleCacheKey(img) {
    const { iw, ih } = _imgDims(img);
    const mfState = _manifests.get('style_portrait');
    const tag = mfState?.available ? (mfState.manifest.model.sha256 || mfState.manifest.style_name || 'onnx').slice(0, 12) : 'auto';
    return iw + 'x' + ih + ':' + tag;
  }

  function _hdCacheKey(img, opts) {
    const { iw, ih } = _imgDims(img);
    const o = opts || {};
    const iso = Math.round(Number(o.iso) || 0);
    const fb = Array.isArray(o.faceBox) && o.faceBox.length === 4
      ? o.faceBox.map(v => Math.round(Number(v) || 0)).join(',')
      : '';
    const mode = o.baseRoute?.primaryScaleMode || o.scaleMode || 'auto';
    const mfState = _manifests.get('hd_policy');
    const tag = mfState?.available ? (mfState.manifest.model.sha256 || mfState.manifest.policy_name || 'onnx').slice(0, 12) : 'auto';
    return iw + 'x' + ih + ':' + iso + ':' + fb + ':' + mode + ':' + tag;
  }

  function getCachedStylePortrait(p, img) {
    const pid = p?.id;
    if (pid == null || !img) return null;
    const e = _photoCache.get(pid);
    if (!e || !e.styleResult) return null;
    const { iw, ih } = _imgDims(img);
    if (!e.styleKey.startsWith(iw + 'x' + ih + ':')) return null;
    return e.styleResult;
  }

  async function predictStylePortrait(p, img, opts) {
    const pid = p?.id;
    const o = opts || {};
    if (!img) {
      _stats.styleFallbackCount++;
      _stats.styleLastFallback = 'NO_IMAGE';
      return { source: 'heuristic', targets: null, fallbackReason: 'NO_IMAGE' };
    }
    const { iw, ih } = _imgDims(img);
    if (!iw || !ih) {
      _stats.styleFallbackCount++;
      _stats.styleLastFallback = 'EMPTY_IMAGE';
      return { source: 'heuristic', targets: null, fallbackReason: 'EMPTY_IMAGE' };
    }

    const e = pid != null ? _getEntry(pid) : null;
    const mfRec = await loadManifest('style_portrait');
    const key = _styleCacheKey(img);

    if (e && !o.force && e.styleResult && e.styleKey === key) {
      _stats.styleCacheHit++;
      return e.styleResult;
    }
    if (e && !o.force && e.styleInFlight && e.styleInFlightKey === key) {
      _stats.styleCoalesced++;
      return await e.styleInFlight;
    }

    const run = (async () => {
      if (!mfRec) {
        const reason = _manifests.get('style_portrait')?.reason || 'MANIFEST_UNAVAILABLE';
        _stats.styleFallbackCount++;
        _stats.styleLastFallback = reason;
        const fb = { source: 'heuristic', targets: null, fallbackReason: reason };
        if (e) { e.styleKey = key; e.styleResult = fb; }
        return fb;
      }
      const resizeW = Number(mfRec.manifest?.input?.resize?.width) || 160;
      const resizeH = Number(mfRec.manifest?.input?.resize?.height) || 120;
      const features = o.features instanceof Float32Array ? o.features : extractStyleFeaturesFromElement(img, resizeW, resizeH);
      if (!features) {
        _stats.styleFallbackCount++;
        _stats.styleLastFallback = 'FEATURE_EXTRACT_FAILED';
        const fb = { source: 'heuristic', targets: null, fallbackReason: 'FEATURE_EXTRACT_FAILED' };
        if (e) { e.styleKey = key; e.styleResult = fb; }
        return fb;
      }
      _stats.styleInferCount++;
      const inf = await _runInferenceGuarded('style_portrait', mfRec, features);
      if (!inf.ok) {
        _stats.styleFallbackCount++;
        _stats.styleLastFallback = inf.reason;
        const fb = { source: 'heuristic', targets: null, fallbackReason: inf.reason };
        if (e) { e.styleKey = key; e.styleResult = fb; }
        return fb;
      }
      const targets = parseStyleOutputToTargets(inf.rawMap, mfRec.manifest, o.heuristicBase || null);
      const res = {
        source: 'onnx',
        styleName: mfRec.manifest.style_name || 'style_portrait',
        profile: mfRec.manifest.profile || 'full40',
        provider: inf.provider,
        ms: inf.ms,
        targets,
        rawFeatures: features,
        rawOutput: inf.output,
        fallbackReason: ''
      };
      if (e) { e.styleKey = key; e.styleResult = res; }
      return res;
    })();

    if (e) {
      e.styleInFlight = run;
      e.styleInFlightKey = key;
      try {
        return await run;
      } finally {
        if (e.styleInFlight === run) { e.styleInFlight = null; e.styleInFlightKey = ''; }
      }
    }
    return await run;
  }

  function warmupStylePortrait(p, img) {
    if (!p || !img) return;
    if (getCachedStylePortrait(p, img)) return;
    predictStylePortrait(p, img).catch(() => {});
  }

  function getCachedHdPolicy(p, img, opts) {
    const pid = p?.id;
    if (pid == null || !img) return null;
    const e = _photoCache.get(pid);
    if (!e || !e.hdResult) return null;
    const { iw, ih } = _imgDims(img);
    if (!e.hdKey.startsWith(iw + 'x' + ih + ':')) return null;
    if (opts && e.hdKey !== _hdCacheKey(img, opts)) return null;
    return e.hdResult;
  }

  async function predictHdPolicy(p, img, opts) {
    const pid = p?.id;
    const o = opts || {};
    if (!img) {
      _stats.hdFallbackCount++;
      _stats.hdLastFallback = 'NO_IMAGE';
      return { source: 'heuristic', applied: null, fallbackReason: 'NO_IMAGE' };
    }
    const { iw, ih } = _imgDims(img);
    if (!iw || !ih) {
      _stats.hdFallbackCount++;
      _stats.hdLastFallback = 'EMPTY_IMAGE';
      return { source: 'heuristic', applied: null, fallbackReason: 'EMPTY_IMAGE' };
    }

    const e = pid != null ? _getEntry(pid) : null;
    const mfRec = await loadManifest('hd_policy');
    const key = _hdCacheKey(img, o);

    if (e && !o.force && e.hdResult && e.hdKey === key) {
      _stats.hdCacheHit++;
      return e.hdResult;
    }
    if (e && !o.force && e.hdInFlight && e.hdInFlightKey === key) {
      _stats.hdCoalesced++;
      return await e.hdInFlight;
    }

    const run = (async () => {
      if (!mfRec) {
        const reason = _manifests.get('hd_policy')?.reason || 'MANIFEST_UNAVAILABLE';
        _stats.hdFallbackCount++;
        _stats.hdLastFallback = reason;
        const fb = { source: 'heuristic', applied: null, fallbackReason: reason };
        if (e) { e.hdKey = key; e.hdResult = fb; }
        return fb;
      }
      const extracted = o.features36 instanceof Float32Array
        ? { features36: o.features36, diag36: o.diag || null }
        : extractHdFeaturesFromElement(img, { iso: o.iso || 0, faceBox: o.faceBox || null });
      if (!extracted || !extracted.features36) {
        _stats.hdFallbackCount++;
        _stats.hdLastFallback = 'FEATURE_EXTRACT_FAILED';
        const fb = { source: 'heuristic', applied: null, fallbackReason: 'FEATURE_EXTRACT_FAILED' };
        if (e) { e.hdKey = key; e.hdResult = fb; }
        return fb;
      }
      _stats.hdInferCount++;
      const inf = await _runInferenceGuarded('hd_policy', mfRec, extracted.features36);
      if (!inf.ok) {
        _stats.hdFallbackCount++;
        _stats.hdLastFallback = inf.reason;
        const fb = { source: 'heuristic', applied: null, fallbackReason: inf.reason };
        if (e) { e.hdKey = key; e.hdResult = fb; }
        return fb;
      }
      const guardDiag = extracted.diag36 || o.diag || null;
      const applied = applyHdPolicyWithSafetyRails(o.baseRoute || null, guardDiag, inf.rawMap, mfRec.manifest);
      const res = {
        source: 'onnx',
        policyName: mfRec.manifest.policy_name || 'hd_policy',
        profile: mfRec.manifest.profile || 'hd_full15',
        provider: inf.provider,
        ms: inf.ms,
        applied,
        diag36: extracted.diag36,
        rawFeatures: extracted.features36,
        rawOutput: inf.output,
        fallbackReason: ''
      };
      if (e) { e.hdKey = key; e.hdResult = res; }
      return res;
    })();

    if (e) {
      e.hdInFlight = run;
      e.hdInFlightKey = key;
      try {
        return await run;
      } finally {
        if (e.hdInFlight === run) { e.hdInFlight = null; e.hdInFlightKey = ''; }
      }
    }
    return await run;
  }

  function configure(opts) {
    if (!opts || typeof opts !== 'object') return;
    let resetMf = false;
    if ('hdPolicyManifestUrl' in opts && opts.hdPolicyManifestUrl !== _cfg.hdPolicyManifestUrl) {
      _cfg.hdPolicyManifestUrl = opts.hdPolicyManifestUrl || DEFAULT_HD_MANIFEST_URL;
      resetMf = true;
    }
    if ('stylePortraitManifestUrl' in opts && opts.stylePortraitManifestUrl !== _cfg.stylePortraitManifestUrl) {
      _cfg.stylePortraitManifestUrl = opts.stylePortraitManifestUrl || DEFAULT_STYLE_MANIFEST_URL;
      resetMf = true;
    }
    if ('timeoutMs' in opts && Number.isFinite(Number(opts.timeoutMs))) {
      _cfg.timeoutMs = Math.max(20, Number(opts.timeoutMs));
    }
    if ('inferFn' in opts) {
      _cfg.inferFn = typeof opts.inferFn === 'function' ? opts.inferFn : null;
    }
    if (resetMf) resetManifestCache();
    clearCache();
  }

  function resetManifestCache() {
    _manifests.clear();
    _manifestInFlight.clear();
  }

  function invalidate(pid) {
    if (pid == null) return;
    _photoCache.delete(pid);
  }

  function prune(validIds) {
    const set = validIds instanceof Set ? validIds : new Set(validIds || []);
    for (const pid of _photoCache.keys()) {
      if (!set.has(pid)) _photoCache.delete(pid);
    }
  }

  function clearCache() {
    _photoCache.clear();
  }

  function getStatus() {
    const hdMf = _manifests.get('hd_policy');
    const stMf = _manifests.get('style_portrait');
    return {
      config: {
        hdPolicyManifestUrl: _cfg.hdPolicyManifestUrl,
        stylePortraitManifestUrl: _cfg.stylePortraitManifestUrl,
        timeoutMs: _cfg.timeoutMs,
        hasCustomInferFn: !!_cfg.inferFn
      },
      manifests: {
        hd_policy: hdMf ? { available: hdMf.available, reason: hdMf.reason, policyName: hdMf.manifest?.policy_name || '' } : null,
        style_portrait: stMf ? { available: stMf.available, reason: stMf.reason, styleName: stMf.manifest?.style_name || '' } : null
      },
      cachedPhotos: _photoCache.size,
      stats: { ..._stats }
    };
  }

  AW.AiPolicyEngine = {
    analyzePatchRGBA,
    analyzeImageRGBA,
    diagToFeatures36,
    extractHdFeaturesFromRGBA,
    extractHdFeaturesFromElement,
    computeBaselineHdPolicyFromDiag,
    extractFeaturesFromRGBA,
    extractStyleFeaturesFromElement,
    computeHeuristicBase,
    applyHdPolicyWithSafetyRails,
    parseStyleOutputToTargets,
    loadManifest,
    getCachedStylePortrait,
    predictStylePortrait,
    warmupStylePortrait,
    getCachedHdPolicy,
    predictHdPolicy,
    configure,
    resetManifestCache,
    invalidate,
    prune,
    clearCache,
    getStatus
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.AiPolicyEngine;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
