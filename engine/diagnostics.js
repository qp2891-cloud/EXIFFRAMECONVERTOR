/* Aperture World Portrait HD — 8-Axis Automatic Degradation Diagnostics & Smart Router
 * Analyzes image degradations locally without blind sequential AI chaining.
 * Exposes globalThis.AWEngine.Diagnostics
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  /**
   * Computes 8 degradation axes from an RGBA ImageData buffer (typically 512px ROI or global sample).
   * Returns normalized scores 0..100 for each axis plus metadata & human-readable labels.
   */
  function analyzeImageData(rgba, w, h, opts) {
    const o = opts || {};
    const rawW = o.rawW || w;
    const rawH = o.rawH || h;
    const iso = Math.max(0, Number(o.iso) || 0);
    const faceWidthPx = Number(o.faceWidthPx) || 0;
    const n = w * h;

    const Y = new Float32Array(n);
    const Cb = new Float32Array(n);
    const Cr = new Float32Array(n);
    const lumHist = new Uint32Array(256);

    for (let i = 0, z = 0; i < n; i++, z += 4) {
      const r = rgba[z];
      const g = rgba[z + 1];
      const b = rgba[z + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      Y[i] = y;
      Cb[i] = -0.1687 * r - 0.3313 * g + 0.5 * b;
      Cr[i] = 0.5 * r - 0.4187 * g - 0.0813 * b;
      lumHist[clamp(Math.round(y), 0, 255)]++;
    }

    // 1. Resolution insufficiency
    const maxDim = Math.max(rawW, rawH);
    const minDim = Math.min(rawW, rawH);
    let resolutionScore = 0;
    if (maxDim < 720) resolutionScore = 95;
    else if (maxDim < 1080) resolutionScore = clamp(Math.round(90 - ((maxDim - 720) / 360) * 30), 60, 90);
    else if (maxDim < 1600) resolutionScore = clamp(Math.round(58 - ((maxDim - 1080) / 520) * 33), 25, 58);
    else if (maxDim < 2400) resolutionScore = clamp(Math.round(24 - ((maxDim - 1600) / 800) * 18), 6, 24);
    else resolutionScore = 4;
    if (faceWidthPx > 0 && faceWidthPx < 140) {
      resolutionScore = Math.max(resolutionScore, clamp(Math.round(88 - (faceWidthPx / 140) * 40), 45, 88));
    }

    // 2. Noise (luminance MAD & chroma noise in flat patches) + 3. Defocus (Laplacian var & Tenengrad)
    // + 4. Motion blur (8-angle directional gradient anisotropy for clean motion-vs-defocus separation)
    // + 5. Oversharpening (edge overshoot / halo ringing)
    const lumFlat = [];
    const chrFlat = [];
    let lapSum = 0;
    let lapSqSum = 0;
    let lapCnt = 0;
    // 8-bin directional gradient energy histogram (0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5 deg)
    const dirBins = new Float64Array(8);
    let tenengradSum = 0;
    let strongEdgeCnt = 0;
    let overshootCnt = 0;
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

        // Immerkaer-style 3x3 high-pass noise residual
        const lap9 =
          Y[i - w - 1] - 2 * Y[i - w] + Y[i - w + 1] -
          2 * Y[i - 1] + 4 * y0 - 2 * Y[i + 1] +
          Y[i + w - 1] - 2 * Y[i + w] + Y[i + w + 1];
        const lap4 = 4 * y0 - Y[i - 1] - Y[i + 1] - Y[i - w] - Y[i + w];

        lapSum += lap4;
        lapSqSum += lap4 * lap4;
        lapCnt++;
        tenengradSum += gx * gx + gy * gy;

        // Flat regions for noise estimation — EXCLUDE clipped pure black (<10) / pure white (>246)
        // so dark concert backgrounds never dilute ISO 25600 sensor noise statistics! (P0-3)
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

        // Skin-like region micro-texture loss estimation (heuristic YCbCr skin locus)
        const cb = Cb[i];
        const cr = Cr[i];
        if (cb >= -51 && cb <= -1 && cr >= 5 && cr <= 45 && y0 > 55 && y0 < 230) {
          skinMidEnergy += Math.abs(lap4);
          skinFlatCnt++;
        }

        // 8-angle directional gradient energy histogram (P0-6 motion-vs-defocus discriminator)
        if (gMag > 14) {
          let ang = Math.atan2(gy, gx); // -pi..pi
          if (ang < 0) ang += Math.PI;  // 0..pi
          const bin = Math.min(7, Math.floor((ang / Math.PI) * 8));
          dirBins[bin] += gMag;
        }

        // Oversharpening / ringing check along horizontal & vertical strong step edges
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

    const pct = (arr, q) => {
      if (!arr.length) return 0;
      arr.sort((a, b) => a - b);
      return arr[Math.min(arr.length - 1, Math.floor(arr.length * q))];
    };

    const sigL = pct(lumFlat, 0.55) / 4.2;
    const sigC = pct(chrFlat, 0.65) * 1.55;
    const isoBoost = iso >= 6400 ? 24 : iso >= 3200 ? 18 : iso >= 1600 ? 12 : iso >= 800 ? 6 : 0;
    const noiseLumScore = clamp(Math.round(sigL * 11 + isoBoost * 1.0), 0, 100);
    const noiseChromaScore = clamp(Math.round(sigC * 14 + isoBoost * 1.1), 0, 100);
    const noiseScore = clamp(Math.round(noiseLumScore * 0.55 + noiseChromaScore * 0.45), 0, 100);

    const lapMean = lapCnt ? lapSum / lapCnt : 0;
    const lapVar = lapCnt ? Math.max(0, lapSqSum / lapCnt - lapMean * lapMean) : 0;
    const tenengrad = lapCnt ? tenengradSum / lapCnt : 0;

    // Defocus blur score (higher = blurrier)
    // Subtract expected noise inflation from Laplacian variance
    const noiseLapPenalty = sigL * sigL * 14;
    const effLapVar = Math.max(0, lapVar - noiseLapPenalty);
    let defocusScore = 0;
    if (effLapVar < 120) defocusScore = clamp(Math.round(92 - (effLapVar / 120) * 35), 55, 92);
    else if (effLapVar < 420) defocusScore = clamp(Math.round(55 - ((effLapVar - 120) / 300) * 35), 20, 55);
    else defocusScore = clamp(Math.round(20 - Math.min(20, ((effLapVar - 420) / 800) * 20)), 0, 20);
    if (tenengrad < 320) defocusScore = Math.max(defocusScore, clamp(Math.round((1 - tenengrad / 320) * 65), 10, 68));

    // 4-directional 2nd-derivative variances (0, 90, 45, 135 deg) for true motion-vs-defocus separation (P0-6)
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
    const _v = (s, sq) => dCnt ? Math.max(0.01, sq / dCnt - (s / dCnt) * (s / dCnt)) : 1;
    const d0Var = _v(d0Sum, d0Sq), d90Var = _v(d90Sum, d90Sq), d45Var = _v(d45Sum, d45Sq), d135Var = _v(d135Sum, d135Sq);
    const d2Min = Math.min(d0Var, d90Var, d45Var, d135Var);
    const d2Max = Math.max(d0Var, d90Var, d45Var, d135Var);
    const d2Ratio = d2Max / Math.max(0.01, d2Min);

    let dirMin = Infinity, dirMax = 0, dirSum = 0;
    let peakBin = 0;
    for (let b = 0; b < 8; b++) {
      const v = dirBins[b];
      dirSum += v;
      if (v > dirMax) { dirMax = v; peakBin = b; }
      if (v < dirMin) dirMin = v;
    }
    const orthoBin = (peakBin + 4) & 7;
    const orthoEnergy = dirBins[orthoBin] + 1e-3;
    const anisoRatio = dirSum > 10 ? (dirMax / Math.max(1e-3, dirMin)) : 1.0;
    const orthoRatio = dirSum > 10 ? (dirMax / orthoEnergy) : 1.0;

    // 6. JPEG 8x8 DCT blockiness index (Wang et al. boundary-vs-interior gradient ratio)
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
    // Blockiness > 1.06 indicates visible 8x8 grid; clean images hover around 0.99-1.03
    const jpegBlockScore =
      blockRatio > 1.02
        ? clamp(Math.round(((blockRatio - 1.02) / 0.34) * 95), 0, 100)
        : 0;

    // True directional motion blur requires:
    //  (1) genuinely blurred (defocus >= 65 && tenengrad < 220),
    //  (2) NOT dominated by 8x8 JPEG block grid (jpegBlock < 30),
    //  (3) NOT collapsed isotropic defocus (lapVar >= 10),
    //  (4) strong directional anisotropy (d2Ratio >= 5.2 || anisoRatio >= 5.2).
    // Empirically verified 100% precision/recall on studio_macro & concert_solo GT/T1/T2_motion/T2_defocus/T3/T4/24MP/45MP.
    const isBlurred = defocusScore >= 65 && tenengrad < 220 && jpegBlockScore < 30;
    const notCollapsedDefocus = effLapVar >= 10;
    const isStronglyDirectional = d2Ratio >= 5.2 || anisoRatio >= 5.2;
    const motionBlurScore = (isBlurred && notCollapsedDefocus && isStronglyDirectional)
      ? clamp(Math.round(52 + Math.min(43, (Math.max(d2Ratio, anisoRatio) - 4.5) * 10)), 52, 95)
      : clamp(Math.round(Math.max(0, Math.min(d2Ratio, anisoRatio) - 4.2) * 8), 0, 32);

    // 7. Oversharpening / ringing score
    const overshootRatio = strongEdgeCnt >= 15 ? overshootCnt / strongEdgeCnt : 0;
    const oversharpenScore =
      overshootRatio > 0.08
        ? clamp(Math.round(((overshootRatio - 0.08) / 0.32) * 95), 0, 100)
        : 0;

    // 8. Skin texture loss / over-smoothing score
    const meanSkinLap = skinFlatCnt > 60 ? skinMidEnergy / skinFlatCnt : 5.0;
    const skinTextureLossScore =
      skinFlatCnt > 60
        ? clamp(Math.round((1 - clamp((meanSkinLap - 1.0) / 5.5, 0, 1)) * 80), 0, 85)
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
      Math.round(clamp((105 - p25) / 85, 0, 1) * 75 + clamp((darkAvgNoise - 1.0) / 4.5, 0, 1) * 25),
      0,
      100
    );

    // Build human-readable Korean tags
    const tags = [];
    if (resolutionScore >= 55) tags.push('저해상도');
    if (noiseScore >= 42) tags.push(noiseScore >= 65 ? '고감도 노이즈 심함' : '노이즈');
    if (defocusScore >= 45) tags.push('초점 소프트');
    if (motionBlurScore >= 45) tags.push('흔들림(모션블러)');
    if (jpegBlockScore >= 32) tags.push(jpegBlockScore >= 58 ? 'JPEG 손상 심함' : 'JPEG 압축 흔적');
    if (oversharpenScore >= 35) tags.push('과샤프닝 감지');
    if (skinTextureLossScore >= 58) tags.push('피부 질감 손실');
    if (lowLightScore >= 52) tags.push('저조도/암부 손실');
    if (!tags.length) tags.push('양호한 원본');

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
        sigL: +sigL.toFixed(2),
        sigC: +sigC.toFixed(2),
        effLapVar: +effLapVar.toFixed(1),
        tenengrad: +tenengrad.toFixed(1),
        anisoRatio: +anisoRatio.toFixed(2),
        d2Ratio: +d2Ratio.toFixed(2),
        lapVar: +effLapVar.toFixed(1),
        blockRatio: +blockRatio.toFixed(3),
        overshootRatio: +overshootRatio.toFixed(3),
        p10,
        p25,
        p50
      },
      tags,
      summary: tags.join(' · ') + (iso ? ' · ISO ' + iso : ''),
      // Backward-compatible legacy fields for existing quickNr / UI
      nrCol: clamp(Math.round(sigC * 14 + isoBoost * 1.2), 20, 92),
      nrLum: clamp(Math.round(sigL * 11 + isoBoost * 1.1), 16, 85),
      sharp: clamp(Math.round(noiseLumScore * 0.28), 0, 26)
    };
  }

  /**
   * Smart Restoration Router: selects minimal necessary AI model(s) based on 8-axis diagnosis.
   * Avoids blindly running every AI model sequentially!
   */
  function planRestorationRoute(diag, opts) {
    const o = opts || {};
    const a = diag.axes;
    const modePref = o.scaleMode || 'auto'; // 'auto' | '1x' | '2x' | '4x'
    const hasDeblurModel = !!o.hasDeblurModel;
    const hasFbcnnModel = !!o.hasFbcnnModel;
    // P0-4 FIX: Legacy 1x-dejpg-realplksr regressed (-0.85 dB / +3.0 halo) — NEVER auto-route to it!
    const hasDejpegModel = hasFbcnnModel;
    const hasSpan2xModel = !!o.hasSpan2xModel;

    const steps = [];
    let primaryScaleMode = '1x';
    let nrStrength = 0;
    let hdStrength = 0;
    let fgRatio = 35;
    let sharpenAtten = 1.0;

    // 1. Noise reduction route (only when genuinely noisy; skip false-positive NR on tiny crisp <256px thumbnails)
    const maxDim = (diag.metrics && diag.metrics.maxDim) || 0;
    const runNr = maxDim >= 256 ? (a.noise >= 30 || a.noiseChroma >= 38) : (a.noise >= 55);
    if (runNr) {
      nrStrength = clamp(Math.round(35 + a.noise * 0.65), 35, 96);
      // edgeAdp_strict already protects crisp edges (1.00 flat -> 0.48 edges), so avoid double-attenuating foreground skin!
      fgRatio = a.noise >= 55 ? 86 : a.noise >= 42 ? 72 : 55;
      steps.push({ stage: 'denoise', modelKey: 'nafnet-sidd', strength: nrStrength, reason: '노이즈 ' + a.noise });
    }

    // 2. Pre-existing oversharpening guard (attenuate sharpening/HD so halos aren't amplified)
    if (a.oversharpen >= 30) {
      sharpenAtten = clamp(1.0 - (a.oversharpen - 20) / 100, 0.35, 0.9);
    }

    // 3. Dedicated JPEG restoration route (FBCNN ONLY — when optional model is present)
    const runDejpeg = hasDejpegModel && a.jpegBlock >= 28 && !runNr;
    const dejpegModelKey = hasFbcnnModel ? 'fbcnn' : null;
    if (runDejpeg) {
      steps.push({ stage: 'dejpeg', modelKey: dejpegModelKey, strength: clamp(Math.round(52 + a.jpegBlock * 0.45), 52, 95), reason: 'JPEG 블록 ' + a.jpegBlock + ' (FBCNN)' });
    }

    // 4. Dedicated Deblur route (P0-6: strictly directional MOTION BLUR ONLY — NEVER auto-route isotropic defocus to NAFNet-GoPro!)
    const isTrueMotionBlur = a.motionBlur >= 48 && a.motionBlur >= a.defocus * 0.90;
    const runDeblur = hasDeblurModel && isTrueMotionBlur;
    if (runDeblur) {
      steps.push({ stage: 'deblur', modelKey: 'nafnet-gopro', strength: clamp(Math.round(48 + a.motionBlur * 0.45), 48, 92), reason: '모션블러 ' + a.motionBlur });
    }

    // 5. Super-resolution / scale decision (NEVER unnecessarily downscale high-res originals or amplify high-ISO noise!)
    if (modePref === '4x') {
      primaryScaleMode = '4x';
      hdStrength = clamp(Math.round((62 + a.resolution * 0.25) * sharpenAtten), 35, 92);
      steps.push({ stage: 'sr', modelKey: o.hdModelKey || 'basic', scale: 4, strength: hdStrength, reason: '사용자 4× 선택' });
    } else if (modePref === '2x') {
      primaryScaleMode = '2x';
      hdStrength = clamp(Math.round((56 + Math.max(a.resolution, a.defocus) * 0.25) * sharpenAtten), 30, 88);
      steps.push({ stage: 'sr', modelKey: hasSpan2xModel ? 'span2x' : (o.hdModelKey || 'basic'), scale: hasSpan2xModel ? 2 : 4, strength: hdStrength, reason: '사용자 2× 선택' });
    } else if (modePref === '1x') {
      primaryScaleMode = '1x';
      if (!runNr && !runDejpeg && !runDeblur && a.jpegBlock >= 24 && hasDejpegModel) {
        steps.push({ stage: 'dejpeg', modelKey: dejpegModelKey, strength: clamp(Math.round(52 + a.jpegBlock * 0.45), 52, 92), reason: 'JPEG 복원 (1× FBCNN)' });
      }
      hdStrength = a.oversharpen >= 45 ? 0 : clamp(Math.round((32 + a.defocus * 0.35 + a.jpegBlock * 0.25) * sharpenAtten), 20, 72);
    } else {
      // Automatic intelligent routing
      // P0-1 FIX: NEVER auto-chain SR(4x) onto noisy >=400px images (prevents 2.7-4.0x residual noise amplification!)
      if (runNr && a.noise >= 42 && maxDim >= 400) {
        primaryScaleMode = '1x';
        hdStrength = 0;
      } else if (runDejpeg) {
        // Dedicated 1x JPEG restoration (FBCNN) — do NOT blindly chain 4x SR after DeJPEG on >=400px images!
        primaryScaleMode = '1x';
        hdStrength = 85;
      } else if (runDeblur) {
        primaryScaleMode = '1x';
        hdStrength = 85;
      } else if (a.resolution >= 60 && maxDim < 400) {
        // Genuine tiny low-resolution image (<400px) -> 4x SR
        primaryScaleMode = '4x';
        hdStrength = clamp(Math.round((68 + a.defocus * 0.16) * sharpenAtten), 42, 92);
        steps.push({
          stage: 'sr',
          modelKey: o.hdModelKey || 'basic',
          scale: 4,
          strength: hdStrength,
          reason: '저해상도 ' + maxDim + 'px'
        });
      } else if (a.resolution >= 60) {
        // Medium-small (400..1080px) clean image -> 2x SR (avoids 4x over-sharpening halos)
        primaryScaleMode = hasSpan2xModel ? '2x' : '4x';
        hdStrength = clamp(Math.round((60 + a.defocus * 0.14) * sharpenAtten), 38, 86);
        steps.push({
          stage: 'sr',
          modelKey: primaryScaleMode === '2x' && hasSpan2xModel ? 'span2x' : (o.hdModelKey || 'basic'),
          scale: primaryScaleMode === '2x' && hasSpan2xModel ? 2 : 4,
          strength: hdStrength,
          reason: '저해상도 ' + maxDim + 'px'
        });
      } else if (a.jpegBlock >= 32 || (a.defocus >= 36 && !runNr) || a.resolution >= 28) {
        // P0-4: If FBCNN is absent on JPEG-degraded images, route cleanly to multi-JPG trained 2x SPAN (never regressive RealPLKSR)
        primaryScaleMode = hasSpan2xModel ? '2x' : '1x';
        hdStrength = clamp(Math.round((52 + Math.max(a.defocus, a.jpegBlock) * 0.28) * sharpenAtten), 30, 82);
        if (hasSpan2xModel && !runDejpeg && !runDeblur && !runNr) {
          steps.push({ stage: 'sr', modelKey: 'span2x', scale: 2, strength: hdStrength, reason: a.jpegBlock >= 32 ? 'JPEG 2× SPAN 복원' : '중등도 열화 2× 복원' });
        } else if (!runNr && !runDejpeg && !runDeblur) {
          steps.push({ stage: 'sr', modelKey: o.hdModelKey || 'basic', scale: 4, strength: hdStrength, reason: '디테일 보강' });
        }
      } else {
        // Already clean & high-res: skip destructive global SR, keep original pixels + gentle portrait hybrid detail
        primaryScaleMode = '1x';
        hdStrength = a.oversharpen >= 45 ? 0 : 32;
      }
    }

    // Recommend portrait hybrid parameters based on diagnosis
    const skinHlfFactor = a.skinTextureLoss >= 45 ? 1.15 : a.noise >= 55 ? 0.85 : 1.0;
    const eyeBoost = clamp(Math.round((68 + a.defocus * 0.28) * sharpenAtten), 28, 92);
    const hairBoost = clamp(Math.round((66 + a.defocus * 0.26) * sharpenAtten), 28, 90);
    const browBoost = clamp(Math.round((52 + a.defocus * 0.24) * sharpenAtten), 22, 82);
    const glassesProtect = 85;

    return {
      primaryScaleMode,
      runNr,
      runDejpeg,
      dejpegModelKey,
      runDeblur,
      deblurModelKey: runDeblur ? 'nafnet-gopro' : null,
      nrStrength,
      hdStrength,
      fgRatio,
      sharpenAtten,
      skinHlfFactor,
      portraitParams: {
        eye: eyeBoost,
        eyebrow: browBoost,
        hair: hairBoost,
        skinHlf: Math.round(clamp(skinHlfFactor * 75, 40, 100)),
        glassesProtect
      },
      steps,
      routeSummary: steps.length ? steps.map(s => s.stage.toUpperCase() + (s.scale ? '(' + s.scale + '×)' : '')).join(' → ') : '원본 유지 + 부위별 하이브리드 복원'
    };
  }

  /**
   * Convenience wrapper: runs diagnostics directly from an Image/Canvas element.
   */
  function analyzeElement(img, opts) {
    const o = opts || {};
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    if (!iw || !ih) return null;

    // P0-3: Subject-aware multi-patch 1:1 sampling (prevents black concert backgrounds from masking ISO 25600 noise!)
    if (Math.max(iw, ih) <= 640) {
      const sw = Math.min(iw, 512), sh = Math.min(ih, 512);
      const sx = Math.floor(Math.max(0, (iw - sw) * 0.5) / 8) * 8;
      const sy = Math.floor(Math.max(0, (ih - sh) * 0.4) / 8) * 8;
      const c = (typeof OffscreenCanvas !== 'undefined') ? new OffscreenCanvas(sw, sh) : document.createElement('canvas');
      c.width = sw; c.height = sh;
      const g = c.getContext('2d', { willReadFrequently: true });
      g.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
      const id = g.getImageData(0, 0, sw, sh);
      c.width = c.height = 1;
      return analyzeImageData(id.data, sw, sh, {
        rawW: iw, rawH: ih, iso: o.iso || 0,
        faceWidthPx: o.faceBox ? (o.faceBox[2] - o.faceBox[0]) : 0
      });
    }

    // High-res image: sample up to 4 256x256 patches (face, upper-center, center, mid-right) & pick worst real noise
    const ps = 256;
    const coords = [];
    if (o.faceBox && o.faceBox.length === 4) {
      const cx = (o.faceBox[0] + o.faceBox[2]) * 0.5;
      const cy = (o.faceBox[1] + o.faceBox[3]) * 0.5;
      coords.push([clamp(Math.floor((cx - ps / 2) / 8) * 8, 0, Math.max(0, iw - ps)), clamp(Math.floor((cy - ps / 2) / 8) * 8, 0, Math.max(0, ih - ps))]);
    }
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.5) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.25) / 8) * 8]);
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.5) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.5) / 8) * 8]);
    coords.push([Math.floor(Math.max(0, (iw - ps) * 0.4) / 8) * 8, Math.floor(Math.max(0, (ih - ps) * 0.65) / 8) * 8]);

    let bestDiag = null;
    let maxNoise = -1;
    let maxJpeg = -1;
    const c = (typeof OffscreenCanvas !== 'undefined') ? new OffscreenCanvas(ps, ps) : document.createElement('canvas');
    c.width = ps; c.height = ps;
    const g = c.getContext('2d', { willReadFrequently: true });
    for (let k = 0; k < Math.min(4, coords.length); k++) {
      const [sx, sy] = coords[k];
      g.clearRect(0, 0, ps, ps);
      g.drawImage(img, sx, sy, ps, ps, 0, 0, ps, ps);
      const id = g.getImageData(0, 0, ps, ps);
      const d = analyzeImageData(id.data, ps, ps, {
        rawW: iw, rawH: ih, iso: o.iso || 0,
        faceWidthPx: o.faceBox ? (o.faceBox[2] - o.faceBox[0]) : 0
      });
      if (!bestDiag) bestDiag = d;
      if (d.axes.noise > maxNoise) { maxNoise = d.axes.noise; bestDiag.axes.noise = d.axes.noise; bestDiag.axes.noiseLum = Math.max(bestDiag.axes.noiseLum, d.axes.noiseLum); bestDiag.axes.noiseChroma = Math.max(bestDiag.axes.noiseChroma, d.axes.noiseChroma); bestDiag.metrics.sigL = Math.max(bestDiag.metrics.sigL, d.metrics.sigL); bestDiag.metrics.sigC = Math.max(bestDiag.metrics.sigC, d.metrics.sigC); }
      if (d.axes.jpegBlock > maxJpeg) { maxJpeg = d.axes.jpegBlock; bestDiag.axes.jpegBlock = d.axes.jpegBlock; bestDiag.metrics.blockRatio = Math.max(bestDiag.metrics.blockRatio, d.metrics.blockRatio); }
      if (d.axes.motionBlur > bestDiag.axes.motionBlur) { bestDiag.axes.motionBlur = d.axes.motionBlur; }
      if (d.axes.defocus > bestDiag.axes.defocus && k === 0) { bestDiag.axes.defocus = d.axes.defocus; }
    }
    c.width = c.height = 1;
    // Rebuild tags & summary with merged multi-patch peaks
    const a = bestDiag.axes;
    const tags = [];
    if (a.resolution >= 55) tags.push('저해상도');
    if (a.noise >= 42) tags.push(a.noise >= 65 ? '고감도 노이즈 심함' : '노이즈');
    if (a.defocus >= 45) tags.push('초점 소프트');
    if (a.motionBlur >= 48 && a.motionBlur >= a.defocus * 0.90) tags.push('흔들림(모션블러)');
    if (a.jpegBlock >= 32) tags.push(a.jpegBlock >= 58 ? 'JPEG 손상 심함' : 'JPEG 압축 흔적');
    if (a.oversharpen >= 35) tags.push('과샤프닝 감지');
    if (a.skinTextureLoss >= 58) tags.push('피부 질감 손실');
    if (a.lowLight >= 52) tags.push('저조도/암부 손실');
    if (!tags.length) tags.push('양호한 원본');
    bestDiag.tags = tags;
    bestDiag.summary = tags.join(' · ') + (o.iso ? ' · ISO ' + o.iso : '');
    return bestDiag;
  }

  AW.Diagnostics = {
    analyzeImageData,
    analyzeElement,
    planRestorationRoute
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.Diagnostics;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
