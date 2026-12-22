/* Aperture World Portrait HD — Experimental Hybrid ROI Generative Portrait Engine (Phase 5)
 *
 * IMPORTANT:
 *  - Strictly OPT-IN (OFF by default). Never alters the default real-restoration pipeline.
 *  - All synthesized pixels are explicitly labeled "추정 디테일 (생성형)" — NOT recovered optical ground truth.
 *  - Uses ONLY Apache-2.0 RestoreFormer++ (int8w 74.4 MB / fp16w 147.5 MB, [-1, 1] input)
 *    via either:
 *      (B) Browser High-Quality Mode: Web Worker (WebGPU -> WASM fallback), 512x512 aligned face ROI
 *      (C) Optional Local HQ Backend: http://127.0.0.1:8799 (100% localhost, zero cloud upload)
 *
 * Fusion Strategy: part_confidence_adaptive (Phase 4 benchmark winner)
 *   - 5-point canonical FFHQ-512 similarity transform (4-DOF) from MediaPipe 478-pt landmarks
 *   - Multi-scale frequency separation in YCrCb (low-freq strictly faithful to base; high-freq detail injected)
 *   - Anatomical confidence map: high on eyes/lashes/brows/lips, conservative on skin (preserves pores & moles),
 *     pupil core protected, glasses/edge-erase consistency gate.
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

  async function restoreFaceViaLocalBackend(canvas512, modelKey, baseUrl) {
    const url = (baseUrl || DEFAULT_LOCAL_BACKEND).replace(/\/$/, '') + '/restore_face';
    const b64 = canvas512.toDataURL('image/png');
    const r = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_b64: b64, model: modelKey || 'rfpp_int8w' })
    });
    if (!r.ok) throw new Error('Local HQ backend HTTP ' + r.status);
    const data = await r.json();
    if (!data.ok || !data.image_b64) throw new Error(data.error || 'Local HQ inference failed');
    const img = new Image();
    img.src = data.image_b64;
    await img.decode();
    const outCv = document.createElement('canvas');
    outCv.width = 512; outCv.height = 512;
    const og = outCv.getContext('2d', { willReadFrequently: true });
    og.drawImage(img, 0, 0, 512, 512);
    return { rgba: og.getImageData(0, 0, 512, 512).data, provider: 'local-backend', ms: data.ms, model: data.model };
  }

  /**
   * Executes full ROI hybrid generative detail pass onto targetCanvas (mutates a clone and returns it).
   * opts: { landmarksList, strength01, modelUrl, backendMode: 'auto'|'browser'|'local', localBackendUrl }
   */
  async function applyToCanvas(srcCanvas, opts) {
    const o = opts || {};
    const iw = srcCanvas.width, ih = srcCanvas.height;
    const lms = Array.isArray(o.landmarksList) ? o.landmarksList : [];
    if (!lms.length) {
      throw new Error('검출된 얼굴 랜드마크가 없습니다 (생성형 ROI 적용 생략)');
    }

    const outCv = document.createElement('canvas');
    outCv.width = iw; outCv.height = ih;
    const outCtx = outCv.getContext('2d', { willReadFrequently: true });
    outCtx.drawImage(srcCanvas, 0, 0);

    const backendPref = o.backendMode || 'auto';
    let useLocal = false;
    if (backendPref === 'local' || backendPref === 'auto') {
      const h = await probeLocalBackend(o.localBackendUrl);
      if (h && h.ok && Array.isArray(h.models) && h.models.length > 0) useLocal = true;
      else if (backendPref === 'local') throw new Error('로컬 고품질 백엔드(127.0.0.1:8799)에 연결할 수 없습니다.');
    }

    const stats = [];
    for (let fIdx = 0; fIdx < Math.min(4, lms.length); fIdx++) {
      const kps = extract5PtsFromMediaPipe(lms[fIdx], iw, ih);
      if (!kps) continue;
      const M = estimateSimilarityTransform(kps, FFHQ_512);
      const Minv = invertSimilarity(M);

      // Warp 512x512 aligned ROI
      const roiCv = document.createElement('canvas');
      roiCv.width = 512; roiCv.height = 512;
      const rg = roiCv.getContext('2d', { willReadFrequently: true });
      rg.imageSmoothingEnabled = true;
      rg.imageSmoothingQuality = 'high';
      rg.setTransform(M.a, M.b, -M.b, M.a, M.tx, M.ty);
      rg.drawImage(srcCanvas, 0, 0);
      rg.setTransform(1, 0, 0, 1, 0, 0);
      const baseRGBA = rg.getImageData(0, 0, 512, 512).data;

      let genRes;
      if (useLocal) {
        genRes = await restoreFaceViaLocalBackend(roiCv, o.localModelKey || 'rfpp_int8w', o.localBackendUrl);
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
          srcRGBA: baseRGBA
        }, o.onProgress);
        genRes = { rgba: new Uint8ClampedArray(wRes.outRGBA), provider: wRes.provider, ms: wRes.ms, model: 'restoreformer_pp' };
      }

      const fusedRGBA = fuseAdaptive512(baseRGBA, genRes.rgba, o.strength01 ?? 0.85);
      const fCv = document.createElement('canvas');
      fCv.width = 512; fCv.height = 512;
      fCv.getContext('2d').putImageData(new ImageData(fusedRGBA, 512, 512), 0, 0);

      // Inverse warp back onto full-resolution output canvas (feathered oval alpha stored in fusedRGBA A channel!)
      outCtx.save();
      outCtx.imageSmoothingEnabled = true;
      outCtx.imageSmoothingQuality = 'high';
      outCtx.setTransform(Minv.a, Minv.b, -Minv.b, Minv.a, Minv.tx, Minv.ty);
      outCtx.drawImage(fCv, 0, 0);
      outCtx.restore();

      roiCv.width = roiCv.height = 1;
      fCv.width = fCv.height = 1;
      stats.push({ face: fIdx, provider: genRes.provider, model: genRes.model, ms: genRes.ms });
    }

    return { canvas: outCv, facesProcessed: stats.length, stats, estimatedDetail: true };
  }

  AW.GenerativeHybrid = {
    FFHQ_512,
    DEFAULT_LOCAL_BACKEND,
    extract5PtsFromMediaPipe,
    estimateSimilarityTransform,
    invertSimilarity,
    fuseAdaptive512,
    probeLocalBackend,
    applyToCanvas
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.GenerativeHybrid;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
