/* Aperture World Portrait HD — Experimental Hybrid ROI Generative Portrait Engine (Phase 5/8/9)
 *
 * IMPORTANT:
 *  - Strictly OPT-IN (OFF by default). Never alters the default real-restoration pipeline.
 *  - All synthesized pixels are explicitly labeled "추정 디테일 (생성형)" — NOT recovered optical ground truth.
 *  - Uses ONLY Apache-2.0 RestoreFormer++ (int8w 74.4 MB / fp16w 147.5 MB, [-1, 1] input)
 *    and optional 2-stage CC-BY-4.0 2x NomosUni SPAN SR (512->1024px on Local GPU Backend), via:
 *      (B) Browser High-Quality Mode: Web Worker (WebGPU -> WASM fallback), 512x512 aligned face ROI
 *      (C) Optional Local GPU Backend: http://127.0.0.1:8799 (DirectML/CUDA/CPU, zero cloud upload)
 *
 * Fusion Strategy: Phase 8 8-Region Anatomical Hue-Locked Fusion (engine/portrait-hd-fusion.js)
 *   - Supports 3 profiles: Natural | Portrait HD | Ultra HD + 8 manual per-region sliders
 *   - Falls back cleanly to legacy Phase 4 fuseAdaptive512 if PortraitHdFusion is absent.
 *   - Caches raw generative ROIs so switching profiles/sliders re-fuses in <40ms without re-running ONNX!
 *
 * Exposes globalThis.AWEngine.GenerativeHybrid
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const DEFAULT_LOCAL_BACKEND = 'http://127.0.0.1:8799';
  const FFHQ_512 = [
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118]
  ];

  // MediaPipe 478-pt -> canonical 5-point landmarks [left_eye(img-left), right_eye(img-right), nose_tip, mouth_l, mouth_r]
  function extract5PtsFromMediaPipe(lm, iw, ih) {
    if (!lm || lm.length < 468) return null;
    const avg = idxs => {
      let sx = 0, sy = 0;
      for (const i of idxs) { sx += lm[i].x * iw; sy += lm[i].y * ih; }
      return [sx / idxs.length, sy / idxs.length];
    };
    let eyeL = (lm.length >= 478) ? [lm[468].x * iw, lm[468].y * ih] : avg([33, 133, 159, 145]);
    let eyeR = (lm.length >= 478) ? [lm[473].x * iw, lm[473].y * ih] : avg([362, 263, 386, 374]);
    const nose = [lm[1].x * iw, lm[1].y * ih];
    let mouthL = [lm[61].x * iw, lm[61].y * ih];
    let mouthR = [lm[291].x * iw, lm[291].y * ih];
    if (eyeL[0] > eyeR[0]) { const t = eyeL; eyeL = eyeR; eyeR = t; }
    if (mouthL[0] > mouthR[0]) { const t = mouthL; mouthL = mouthR; mouthR = t; }
    return [eyeL, eyeR, nose, mouthL, mouthR];
  }

  /**
   * Least-squares 2D similarity transform (4-DOF: s*cos, s*sin, tx, ty) mapping srcPts -> dstPts.
   * Returns [a, b, tx, ty] such that x' = a*x - b*y + tx, y' = b*x + a*y + ty.
   */
  function estimateSimilarityTransform(srcPts, dstPts) {
    const n = srcPts.length;
    let mx = 0, my = 0, ux = 0, uy = 0;
    for (let i = 0; i < n; i++) {
      mx += srcPts[i][0]; my += srcPts[i][1];
      ux += dstPts[i][0]; uy += dstPts[i][1];
    }
    mx /= n; my /= n; ux /= n; uy /= n;
    let numA = 0, numB = 0, den = 0;
    for (let i = 0; i < n; i++) {
      const dx = srcPts[i][0] - mx, dy = srcPts[i][1] - my;
      const ex = dstPts[i][0] - ux, ey = dstPts[i][1] - uy;
      numA += dx * ex + dy * ey;
      numB += dx * ey - dy * ex;
      den += dx * dx + dy * dy;
    }
    const a = den > 1e-6 ? numA / den : 1;
    const b = den > 1e-6 ? numB / den : 0;
    const tx = ux - (a * mx - b * my);
    const ty = uy - (b * mx + a * my);
    return { a, b, tx, ty };
  }

  function invertSimilarity(m) {
    const det = m.a * m.a + m.b * m.b;
    if (det < 1e-9) return { a: 1, b: 0, tx: 0, ty: 0 };
    const ia = m.a / det, ib = -m.b / det;
    return {
      a: ia,
      b: ib,
      tx: -(ia * m.tx - ib * m.ty),
      ty: -(ib * m.tx + ia * m.ty)
    };
  }

  function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

  // Fast separable 1D box-blur approximation of Gaussian blur (2 passes) for Y channel frequency separation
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

  function gaussEll(x, y, cx, cy, rx, ry) {
    const dx = (x - cx) / rx, dy = (y - cy) / ry;
    return Math.exp(-0.5 * (dx * dx + dy * dy));
  }

  /**
   * Pure JS part_confidence_adaptive YCrCb multi-scale frequency fusion on aligned 512x512 RGBA buffers.
   * Returns new Uint8ClampedArray (512x512 RGBA).
   */
  function fuseAdaptive512(baseRGBA, genRGBA, strength01) {
    const W = 512, H = 512, N = W * H;
    const st = clamp(strength01 ?? 0.85, 0, 1);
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

    const bS1 = blurFloatPlane(bY, W, H, 2);
    const gS1 = blurFloatPlane(gY, W, H, 2);
    const bS2 = blurFloatPlane(bY, W, H, 7);
    const gS2 = blurFloatPlane(gY, W, H, 7);

    const out = new Uint8ClampedArray(N * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const z = i * 4;

        const eyeL = gaussEll(x, y, 193, 240, 34, 18);
        const eyeR = gaussEll(x, y, 319, 240, 34, 18);
        const browL = gaussEll(x, y, 193, 200, 42, 13);
        const browR = gaussEll(x, y, 319, 200, 42, 13);
        const lips = gaussEll(x, y, 257, 371, 48, 22);
        const nose = gaussEll(x, y, 257, 308, 24, 18);
        const pupL = gaussEll(x, y, 193, 240, 9, 9);
        const pupR = gaussEll(x, y, 319, 240, 9, 9);

        const oval = clamp(1 - Math.max(0, Math.hypot((x - 256) / 195, (y - 270) / 215) - 0.68) / 0.30, 0, 1);
        const hairT = clamp((178 - y) / 55, 0, 1) * oval;
        const hairS = clamp((Math.abs(x - 256) - 135) / 55, 0, 1) * oval;

        let w = 0.22; // conservative skin baseline (keeps pores & moles!)
        w = Math.max(w, 0.58 * Math.max(hairT, hairS));
        w = Math.max(w, 0.55 * lips);
        w = Math.max(w, 0.38 * nose);
        w = Math.max(w, 0.72 * Math.max(browL, browR));
        w = Math.max(w, 0.85 * Math.max(eyeL, eyeR));
        w *= (1 - 0.65 * clamp(Math.max(pupL, pupR), 0, 1));

        // Low-frequency consistency gate (protects identity, glasses frames & birthmarks)
        const diffLow = Math.abs(gS2[i] - bS2[i]);
        const conf = clamp(1 - Math.max(0, diffLow - 12) / 30, 0.25, 1);
        const effW = clamp(w * oval * conf * st, 0, 1);

        const wLow = effW * 0.15;
        const wMid = effW * 0.68;
        const wHi = clamp(effW * 1.05, 0, 0.92);

        const bHi = bY[i] - bS1[i], gHi = gY[i] - gS1[i];
        const bMid = bS1[i] - bS2[i], gMid = gS1[i] - gS2[i];

        const oY = (bS2[i] * (1 - wLow) + gS2[i] * wLow) + (bMid * (1 - wMid) + gMid * wMid) + (bHi * (1 - wHi) + gHi * wHi);
        const wChr = clamp(effW * 0.12, 0, 0.12);
        const oCb = bCb[i] * (1 - wChr) + gCb[i] * wChr;
        const oCr = bCr[i] * (1 - wChr) + gCr[i] * wChr;

        out[z] = clamp(Math.round(oY + 1.402 * oCr), 0, 255);
        out[z + 1] = clamp(Math.round(oY - 0.344136 * oCb - 0.714136 * oCr), 0, 255);
        out[z + 2] = clamp(Math.round(oY + 1.772 * oCb), 0, 255);
        out[z + 3] = Math.round(oval * 255);
      }
    }
    return out;
  }

  async function probeLocalBackend(baseUrl) {
    const url = (baseUrl || DEFAULT_LOCAL_BACKEND).replace(/\/$/, '') + '/health';
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 900);
      const r = await fetch(url, { signal: ctrl.signal });
      clearTimeout(t);
      if (!r.ok) return { ok: false };
      return await r.json();
    } catch {
      return { ok: false };
    }
  }

  async function restoreFaceViaLocalBackend(canvas512, opts, baseUrl) {
    const o = typeof opts === 'string' ? { model: opts } : (opts || {});
    const url = (baseUrl || DEFAULT_LOCAL_BACKEND).replace(/\/$/, '') + '/restore_face';
    const b64 = canvas512.toDataURL('image/png');
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_b64: b64,
        model: o.model || 'rfpp_int8w',
        two_stage_sr: !!o.twoStageSr,
        fuse: false
      })
    });
    if (!r.ok) throw new Error('Local HQ backend HTTP ' + r.status);
    const data = await r.json();
    if (!data.ok || !data.image_b64) throw new Error(data.error || 'Local HQ inference failed');
    const img = new Image();
    img.src = data.image_b64;
    await img.decode();
    const outSz = data.out_size || img.naturalWidth || 512;
    const outCv = document.createElement('canvas');
    outCv.width = outSz; outCv.height = outSz;
    const og = outCv.getContext('2d', { willReadFrequently: true });
    og.drawImage(img, 0, 0, outSz, outSz);
    return {
      rgba: og.getImageData(0, 0, outSz, outSz).data,
      outSize: outSz,
      provider: 'local-backend',
      activeEp: data.provider || 'local',
      twoStageSr: !!data.two_stage_sr,
      ms: data.ms,
      model: data.model,
      licenseWarning: data.license_warning || ''
    };
  }

  /**
   * Composites ONLY transparent feathered face ROI patches onto target ctx (ZERO full-frame canvas copy!).
   * Scales Minv proportionally so it works at drag-preview resolution, viewport res, and 45MP export res.
   */
  function compositePatchesToCtx(ctx, patches, dstW, dstH, strength01) {
    if (!ctx || !Array.isArray(patches) || !patches.length) return;
    const alpha = clamp(strength01 ?? 1.0, 0, 1);
    if (alpha <= 0.001) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    for (let i = 0; i < patches.length; i++) {
      const pt = patches[i];
      if (!pt || !pt.canvas) continue;
      const sc = (pt.outSize || 512) / 512;
      const sx = dstW / Math.max(1, pt.origW || dstW);
      const sy = dstH / Math.max(1, pt.origH || dstH);
      const Minv = pt.Minv;
      ctx.setTransform(
        (Minv.a / sc) * sx,
        (Minv.b / sc) * sy,
        (-Minv.b / sc) * sx,
        (Minv.a / sc) * sy,
        Minv.tx * sx,
        Minv.ty * sy
      );
      ctx.drawImage(pt.canvas, 0, 0);
    }
    ctx.restore();
  }

  /**
   * Re-fuses cached raw face ROIs into lightweight transparent face ROI patches (ZERO full-frame copy!).
   * Caller composites via compositePatchesToCtx() so existing DENOISE / HD / SkinRetouch stay 100% intact outside face!
   */
  function refuseCachedFaces(srcW, srcH, rawFaces, opts) {
    // Backward compatibility: if caller passes a canvas as 1st arg, extract dims
    let origW = srcW, origH = srcH, fallbackCanvas = null;
    if (srcW && typeof srcW === 'object' && 'width' in srcW) {
      fallbackCanvas = srcW;
      origW = srcW.width;
      origH = srcW.height;
      opts = rawFaces;
      rawFaces = srcH;
    }
    const o = opts || {};
    const PHF = AW.PortraitHdFusion;
    const profileKey = o.profile || 'portrait_hd';
    const overrides = o.overrides || null;
    const usePreview = !!o.usePreview;
    const patches = [];
    const stats = [];

    for (const f of (rawFaces || [])) {
      const sz = f.outSize || 512;
      let fusedRGBA;
      let patchSz = sz;
      let fMeta = { profile: profileKey, yawRatio: 0, poseGate: 1, estimatedDetail: true };
      if (PHF && typeof PHF.fuseFromCache === 'function') {
        if (!f.fusionCache) {
          const pvSz = o.previewSizeOverride || AW.AdaptivePerf?.getPolicy?.()?.genDragPreviewPx || 256;
          f.fusionCache = PHF.prepareFaceCache(f.baseRGBA, f.genRGBA, sz, f.kps5, pvSz);
        }
        const res = PHF.fuseFromCache(f.fusionCache, profileKey, overrides, usePreview);
        fusedRGBA = res.rgba;
        patchSz = res.size;
        fMeta = res.meta;
      } else if (PHF && typeof PHF.fuseAnatomical === 'function') {
        const res = PHF.fuseAnatomical(f.baseRGBA, f.genRGBA, sz, profileKey, overrides, f.kps5);
        fusedRGBA = res.rgba;
        fMeta = res.meta;
      } else {
        const b512 = sz === 512 ? f.baseRGBA : f.baseRGBA512;
        const g512 = sz === 512 ? f.genRGBA : f.genRGBA512;
        fusedRGBA = fuseAdaptive512(b512, g512, 1.0);
      }

      const cvKey = usePreview ? 'previewCanvas' : 'patchCanvas';
      const fCv = (f[cvKey] && f[cvKey].width === patchSz)
        ? f[cvKey]
        : (AW.BufferPool?.acquireCanvas ? AW.BufferPool.acquireCanvas(patchSz, patchSz) : document.createElement('canvas'));
      if (fCv.width !== patchSz || fCv.height !== patchSz) { fCv.width = patchSz; fCv.height = patchSz; }
      fCv.getContext('2d').putImageData(new ImageData(fusedRGBA, patchSz, patchSz), 0, 0);
      f[cvKey] = fCv;

      patches.push({ canvas: fCv, Minv: f.Minv, outSize: patchSz, origW, origH });
      stats.push(Object.assign({}, f.stat, fMeta, { outSize: patchSz, isPreview: usePreview }));
    }

    const result = { patches, facesProcessed: stats.length, stats, estimatedDetail: true };
    if (fallbackCanvas && o.returnFullCanvas !== false) {
      const outCv = document.createElement('canvas');
      outCv.width = origW; outCv.height = origH;
      const outCtx = outCv.getContext('2d');
      outCtx.drawImage(fallbackCanvas, 0, 0);
      compositePatchesToCtx(outCtx, patches, origW, origH, clamp(o.strength01 ?? 1.0, 0, 1));
      result.canvas = outCv;
    }
    return result;
  }

  /**
   * Executes full ROI hybrid generative detail pass onto targetCanvas (mutates a clone and returns it).
   * opts: { landmarksList, strength01, profile, overrides, modelUrl, localModelKey, twoStageSr, backendMode: 'auto'|'browser'|'local', localBackendUrl }
   */
  async function applyToCanvas(srcCanvas, opts) {
    const o = opts || {};
    const iw = srcCanvas.width, ih = srcCanvas.height;
    const lms = Array.isArray(o.landmarksList) ? o.landmarksList : [];
    if (!lms.length) {
      throw new Error('검출된 얼굴 랜드마크가 없습니다 (생성형 ROI 적용 생략)');
    }

    const backendPref = o.backendMode || 'auto';
    let useLocal = false;
    let healthInfo = null;
    if (backendPref === 'local' || backendPref === 'auto') {
      healthInfo = await probeLocalBackend(o.localBackendUrl);
      if (healthInfo && healthInfo.ok && Array.isArray(healthInfo.models) && healthInfo.models.length > 0) useLocal = true;
      else if (backendPref === 'local') throw new Error('로컬 고품질 백엔드(127.0.0.1:8799)에 연결할 수 없습니다.');
    }

    const pol = AW.AdaptivePerf?.getPolicy?.() || null;
    const maxFaces = Math.max(1, o.maxFaces || pol?.genMaxFaces || 4);
    const allowTwoStage = o.forceTwoStageSr ? true : (pol ? !!pol.genAllowTwoStageSr : true);
    const useTwoStage = !!(o.twoStageSr && allowTwoStage);
    const rawFaces = [];
    for (let fIdx = 0; fIdx < Math.min(maxFaces, lms.length); fIdx++) {
      const kps = extract5PtsFromMediaPipe(lms[fIdx], iw, ih);
      if (!kps) continue;
      const M = estimateSimilarityTransform(kps, FFHQ_512);
      const Minv = invertSimilarity(M);

      // Warp 512x512 aligned ROI
      const roiCv = document.createElement('canvas');
      roiCv.width = 512; roiCv.height = 512;
      let base512RGBA, genRes;
      try {
        const rg = roiCv.getContext('2d', { willReadFrequently: true });
        rg.imageSmoothingEnabled = true;
        rg.imageSmoothingQuality = 'high';
        rg.setTransform(M.a, M.b, -M.b, M.a, M.tx, M.ty);
        rg.drawImage(srcCanvas, 0, 0);
        rg.setTransform(1, 0, 0, 1, 0, 0);
        base512RGBA = rg.getImageData(0, 0, 512, 512).data;

        if (useLocal) {
          genRes = await restoreFaceViaLocalBackend(roiCv, {
            model: o.localModelKey || 'rfpp_int8w',
            twoStageSr: useTwoStage
          }, o.localBackendUrl);
        } else {
          if (!AW.AiClient?.canUseWorker?.()) throw new Error('브라우저 Web Worker를 사용할 수 없습니다.');
          const mUrl = o.modelUrl || './ai-models/optional/restoreformer_pp_int8w.onnx';
          const wRes = await AW.AiClient.runTiled({
            modelKey: 'restoreformer-pp-opt',
            modelUrl: mUrl,
            scale: 1,
            fixedHW: 512,
            alignTo: 16,
            heavy: true,
            inputRange: [-1, 1],
            isMob: false,
            srcW: 512,
            srcH: 512,
            srcRGBA: base512RGBA
          }, o.onProgress);
          genRes = {
            rgba: new Uint8ClampedArray(wRes.outRGBA),
            outSize: 512,
            provider: wRes.provider,
            activeEp: wRes.provider,
            twoStageSr: false,
            ms: wRes.ms,
            model: 'restoreformer_pp'
          };
        }
      } finally {
        try { roiCv.width = roiCv.height = 1; } catch {}
      }

      // If local backend returned 1024x1024 (two-stage SR), sample native base at 1024x1024 for crisp fusion!
      const outSz = genRes.outSize || 512;
      let baseForFusion = base512RGBA;
      if (outSz !== 512) {
        const sc = outSz / 512;
        const hiCv = document.createElement('canvas');
        hiCv.width = outSz; hiCv.height = outSz;
        try {
          const hg = hiCv.getContext('2d', { willReadFrequently: true });
          hg.imageSmoothingEnabled = true;
          hg.imageSmoothingQuality = 'high';
          hg.setTransform(M.a * sc, M.b * sc, -M.b * sc, M.a * sc, M.tx * sc, M.ty * sc);
          hg.drawImage(srcCanvas, 0, 0);
          hg.setTransform(1, 0, 0, 1, 0, 0);
          baseForFusion = hg.getImageData(0, 0, outSz, outSz).data;
        } finally {
          try { hiCv.width = hiCv.height = 1; } catch {}
        }
      }

      // Pre-prepare quantized fusion cache OFF the main thread via fusion-worker.js when available!
      const PHF = AW.PortraitHdFusion;
      let fusionCache = null;
      if (PHF && typeof PHF.prepareFaceCacheAsync === 'function') {
        const pvSz = o.previewSizeOverride || AW.AdaptivePerf?.getPolicy?.()?.genDragPreviewPx || 256;
        try {
          fusionCache = await PHF.prepareFaceCacheAsync(baseForFusion, genRes.rgba, outSz, kps, pvSz);
        } catch {}
      }

      rawFaces.push({
        kps5: kps,
        Minv,
        outSize: outSz,
        fusionCache,
        baseRGBA: baseForFusion,
        genRGBA: genRes.rgba,
        baseRGBA512: base512RGBA,
        genRGBA512: outSz === 512 ? genRes.rgba : null,
        stat: {
          face: fIdx,
          provider: genRes.provider,
          activeEp: genRes.activeEp,
          model: genRes.model,
          twoStageSr: genRes.twoStageSr,
          ms: genRes.ms,
          licenseWarning: genRes.licenseWarning || ''
        }
      });
    }

    const fused = o.returnFullCanvas === false
      ? refuseCachedFaces(iw, ih, rawFaces, o)
      : refuseCachedFaces(srcCanvas, rawFaces, o);
    fused.rawFaces = rawFaces;
    fused.health = healthInfo;
    return fused;
  }

  function releaseRawFaces(rawFaces) {
    if (!Array.isArray(rawFaces)) return;
    const PHF = AW.PortraitHdFusion;
    for (const f of rawFaces) {
      if (!f) continue;
      if (f.patchCanvas) { try { f.patchCanvas.width = f.patchCanvas.height = 1; } catch {} f.patchCanvas = null; }
      if (f.previewCanvas) { try { f.previewCanvas.width = f.previewCanvas.height = 1; } catch {} f.previewCanvas = null; }
      if (f.fusionCache && PHF?.disposeFaceCache) PHF.disposeFaceCache(f.fusionCache);
      f.fusionCache = null;
      f.baseRGBA = null; f.genRGBA = null; f.baseRGBA512 = null; f.genRGBA512 = null;
    }
  }

  AW.GenerativeHybrid = {
    FFHQ_512,
    DEFAULT_LOCAL_BACKEND,
    extract5PtsFromMediaPipe,
    estimateSimilarityTransform,
    invertSimilarity,
    fuseAdaptive512,
    compositePatchesToCtx,
    refuseCachedFaces,
    releaseRawFaces,
    probeLocalBackend,
    applyToCanvas
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.GenerativeHybrid;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
