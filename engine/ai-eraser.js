/* Aperture World Portrait HD — Phase C 2-Tier Hybrid AI Eraser
 *
 * Tier 1 (Default · 0MB · <50ms): Smart Healing
 *   - Tight stroke ROI + boundary-ring donor patch search + frequency separation (LF/HF)
 *   - Fast Gauss-Seidel SOR harmonic/Poisson seamless LF diffusion + donor HF pore/grain transfer
 *
 * Tier 2 (Optional R2 · Apache-2.0): LaMa ONNX 512x512 ROI Inpainting
 *   - Crops only a 512x512 square context around the stroke bbox
 *   - Runs inference via AWEngine.AiClient.runInpaint (engine/ai-worker.js)
 *   - Composites back ONLY inside the feathered stroke mask (outerChanged === 0!)
 *
 * Exposes globalThis.AWEngine.AiEraser
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function acqCanvas(w, h) {
    if (AW.BufferPool?.acquireCanvas) return AW.BufferPool.acquireCanvas(w, h);
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    return c;
  }

  function relCanvas(c) {
    if (!c) return;
    if (AW.BufferPool?.releaseCanvas) AW.BufferPool.releaseCanvas(c);
    else try { c.width = c.height = 1; } catch {}
  }

  function _sampleBilinearRGB(arr, sw, sh, fx, fy, out) {
    const cx = clamp(fx, 0, sw - 1);
    const cy = clamp(fy, 0, sh - 1);
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const x1 = x0 + 1 < sw ? x0 + 1 : x0;
    const y1 = y0 + 1 < sh ? y0 + 1 : y0;
    const tx = cx - x0;
    const ty = cy - y0;
    const i00 = (y0 * sw + x0) * 4;
    const i10 = (y0 * sw + x1) * 4;
    const i01 = (y1 * sw + x0) * 4;
    const i11 = (y1 * sw + x1) * 4;
    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;
    out[0] = arr[i00] * w00 + arr[i10] * w10 + arr[i01] * w01 + arr[i11] * w11;
    out[1] = arr[i00 + 1] * w00 + arr[i10 + 1] * w10 + arr[i01 + 1] * w01 + arr[i11 + 1] * w11;
    out[2] = arr[i00 + 2] * w00 + arr[i10 + 2] * w10 + arr[i01 + 2] * w01 + arr[i11 + 2] * w11;
  }

  function _sampleBilinearCh(arr, sw, sh, fx, fy) {
    const cx = clamp(fx, 0, sw - 1);
    const cy = clamp(fy, 0, sh - 1);
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const x1 = x0 + 1 < sw ? x0 + 1 : x0;
    const y1 = y0 + 1 < sh ? y0 + 1 : y0;
    const tx = cx - x0;
    const ty = cy - y0;
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    return (arr[r0 + x0] * (1 - tx) + arr[r0 + x1] * tx) * (1 - ty) +
           (arr[r1 + x0] * (1 - tx) + arr[r1 + x1] * tx) * ty;
  }

  function _boxBlurCh(src, dst, tmp, w, h, radius) {
    const r = Math.max(0, radius | 0);
    if (r === 0) { if (dst !== src) dst.set(src); return; }
    const inv = 1 / (r * 2 + 1);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let dx = -r; dx <= r; dx++) acc += src[row + (dx < 0 ? 0 : dx >= w ? w - 1 : dx)];
      for (let x = 0; x < w; x++) {
        tmp[row + x] = acc * inv;
        const xr = x + r + 1;
        const xl = x - r;
        acc += src[row + (xr >= w ? w - 1 : xr)] - src[row + (xl < 0 ? 0 : xl)];
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let dy = -r; dy <= r; dy++) acc += tmp[(dy < 0 ? 0 : dy >= h ? h - 1 : dy) * w + x];
      for (let y = 0; y < h; y++) {
        dst[y * w + x] = acc * inv;
        const yd = y + r + 1;
        const yu = y - r;
        acc += tmp[(yd >= h ? h - 1 : yd) * w + x] - tmp[(yu < 0 ? 0 : yu) * w + x];
      }
    }
  }

  function computeStrokeBounds(pts, brushRadiusPx, imgW, imgH) {
    let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
    for (let i = 0; i < pts.length; i++) {
      const px = pts[i].x * imgW;
      const py = pts[i].y * imgH;
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
    }
    const r = Math.max(2, brushRadiusPx);
    const featherPx = clamp(Math.round(r * 0.42), 2, 18);
    const pad = Math.ceil(r + featherPx + 1);
    const rx = Math.max(0, Math.floor(minX - pad));
    const ry = Math.max(0, Math.floor(minY - pad));
    const rx2 = Math.min(imgW, Math.ceil(maxX + pad));
    const ry2 = Math.min(imgH, Math.ceil(maxY + pad));
    return {
      rx,
      ry,
      rw: Math.max(1, rx2 - rx),
      rh: Math.max(1, ry2 - ry),
      featherPx
    };
  }

  function rasterizeStrokeMask(pts, brushRadiusPx, rx, ry, rw, rh, featherPx, imgW, imgH) {
    const n = rw * rh;
    const hardMask = new Uint8Array(n);
    const softAlpha = new Uint8Array(n);
    const coreR = Math.max(1.5, brushRadiusPx);
    const outerR = coreR + Math.max(1, featherPx);
    const outerR2 = outerR * outerR;
    const fInv = 1 / Math.max(1, outerR - coreR);

    // Distance-to-polyline per segment bbox for speed
    const segs = [];
    if (pts.length === 1) {
      const x = pts[0].x * imgW - rx;
      const y = pts[0].y * imgH - ry;
      segs.push([x, y, x, y, 0]);
    } else {
      for (let i = 0; i < pts.length - 1; i++) {
        const ax = pts[i].x * imgW - rx;
        const ay = pts[i].y * imgH - ry;
        const bx = pts[i + 1].x * imgW - rx;
        const by = pts[i + 1].y * imgH - ry;
        const abx = bx - ax, aby = by - ay;
        segs.push([ax, ay, bx, by, abx * abx + aby * aby]);
      }
    }

    for (let s = 0; s < segs.length; s++) {
      const [ax, ay, bx, by, len2] = segs[s];
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - outerR - 1));
      const x1 = Math.min(rw - 1, Math.ceil(Math.max(ax, bx) + outerR + 1));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by) - outerR - 1));
      const y1 = Math.min(rh - 1, Math.ceil(Math.max(ay, by) + outerR + 1));
      const abx = bx - ax, aby = by - ay;
      for (let y = y0; y <= y1; y++) {
        const row = y * rw;
        const py = y + 0.5;
        for (let x = x0; x <= x1; x++) {
          const px = x + 0.5;
          let d2;
          if (len2 <= 1e-6) {
            const dx = px - ax, dy = py - ay;
            d2 = dx * dx + dy * dy;
          } else {
            const t = clamp(((px - ax) * abx + (py - ay) * aby) / len2, 0, 1);
            const dx = px - (ax + abx * t);
            const dy = py - (ay + aby * t);
            d2 = dx * dx + dy * dy;
          }
          if (d2 >= outerR2) continue;
          const idx = row + x;
          const d = Math.sqrt(d2);
          if (d <= coreR) {
            hardMask[idx] = 255;
            softAlpha[idx] = 255;
          } else {
            const u = clamp((d - coreR) * fInv, 0, 1);
            // Smooth cosine falloff -> strictly 0 at u === 1
            const a = Math.round(0.5 * (1 + Math.cos(Math.PI * u)) * 255);
            if (a > softAlpha[idx]) softAlpha[idx] = a;
            if (a >= 128) hardMask[idx] = 255;
          }
        }
      }
    }
    return { hardMask, softAlpha };
  }

  function _brushPxFromPct(brushSizePct, imgW, imgH) {
    return Math.max(3, (clamp(Number(brushSizePct) || 3.5, 0.5, 20) * 0.01) * Math.min(imgW, imgH));
  }

  /**
   * Tier 1: Smart Healing (0MB, <50ms)
   * Boundary-ring donor search + SOR harmonic/Poisson LF fill + donor HF pore/grain transfer.
   * Guarantees alpha === 0 strictly outside feathered brush stroke (outerChanged === 0).
   */
  function runSmartHeal(srcCanvasOrImg, imgW, imgH, pts, brushSizePct) {
    const t0 = performance.now();
    if (!srcCanvasOrImg || !pts?.length || imgW < 4 || imgH < 4) return null;

    const brushPx = _brushPxFromPct(brushSizePct, imgW, imgH);
    const bounds = computeStrokeBounds(pts, brushPx, imgW, imgH);
    const { rx, ry, rw, rh, featherPx } = bounds;

    // Context window around ROI for donor patch search & boundary solving
    const ctxPad = clamp(Math.round(brushPx * 2.2), 18, 96);
    const cx0 = Math.max(0, rx - ctxPad);
    const cy0 = Math.max(0, ry - ctxPad);
    const cx1 = Math.min(imgW, rx + rw + ctxPad);
    const cy1 = Math.min(imgH, ry + rh + ctxPad);
    const cw = Math.max(4, cx1 - cx0);
    const ch = Math.max(4, cy1 - cy0);

    // Work grid capped at 320px long side so even huge 24MP brush strokes finish well under 50ms
    const scale = Math.min(1, 320 / Math.max(cw, ch));
    const gw = Math.max(8, Math.round(cw * scale));
    const gh = Math.max(8, Math.round(ch * scale));
    const gn = gw * gh;

    const workCv = acqCanvas(gw, gh);
    let srcData;
    try {
      const wg = workCv.getContext('2d', { willReadFrequently: true });
      wg.clearRect(0, 0, gw, gh);
      wg.imageSmoothingEnabled = true;
      wg.imageSmoothingQuality = 'high';
      wg.drawImage(srcCanvasOrImg, cx0, cy0, cw, ch, 0, 0, gw, gh);
      srcData = wg.getImageData(0, 0, gw, gh).data;
    } finally {
      relCanvas(workCv);
    }

    // Rasterize stroke mask in work-grid coordinates
    const gPts = pts.map(pt => ({ x: (pt.x * imgW - cx0) * (gw / cw) / gw, y: (pt.y * imgH - cy0) * (gh / ch) / gh }));
    const gBrush = Math.max(1.5, brushPx * scale);
    const gFeather = Math.max(1.5, featherPx * scale);
    const { hardMask, softAlpha } = rasterizeStrokeMask(gPts, gBrush, 0, 0, gw, gh, gFeather, gw, gh);

    // Build boundary collar (unmasked pixels within 1..4px of mask) for donor matching + initial fill
    const maskList = [];
    const collarList = [];
    let meanR = 0, meanG = 0, meanB = 0, collarCnt = 0;
    let mMinX = gw, mMinY = gh, mMaxX = 0, mMaxY = 0;
    for (let y = 0; y < gh; y++) {
      const row = y * gw;
      for (let x = 0; x < gw; x++) {
        const i = row + x;
        if (softAlpha[i] > 0) {
          maskList.push(i);
          if (x < mMinX) mMinX = x;
          if (y < mMinY) mMinY = y;
          if (x > mMaxX) mMaxX = x;
          if (y > mMaxY) mMaxY = y;
        } else {
          // Check 4-ring neighbor inside 3px
          let near = false;
          for (let dy = -3; dy <= 3 && !near; dy += 2) {
            const ny = y + dy;
            if (ny < 0 || ny >= gh) continue;
            const nrow = ny * gw;
            for (let dx = -3; dx <= 3; dx += 2) {
              const nx = x + dx;
              if (nx < 0 || nx >= gw) continue;
              if (hardMask[nrow + nx] > 0) { near = true; break; }
            }
          }
          if (near) {
            collarList.push(i);
            const si = i * 4;
            meanR += srcData[si]; meanG += srcData[si + 1]; meanB += srcData[si + 2];
            collarCnt++;
          }
        }
      }
    }
    if (!maskList.length) return null;
    if (collarCnt > 0) { meanR /= collarCnt; meanG /= collarCnt; meanB /= collarCnt; }
    else { meanR = meanG = meanB = 128; }

    // 1. Boundary-ring donor patch search (16 radial candidate offsets strictly outside mask)
    const bw = Math.max(4, mMaxX - mMinX + 1);
    const bh = Math.max(4, mMaxY - mMinY + 1);
    const stepR = Math.max(gBrush * 1.45, Math.min(bw, bh) * 0.65);
    let bestDx = 0, bestDy = 0, bestScore = 1e18;
    const collarStep = Math.max(1, Math.floor(collarList.length / 48));

    for (let ring = 0; ring < 2; ring++) {
      const dist = stepR * (ring === 0 ? 1.0 : 1.55);
      for (let k = 0; k < 8; k++) {
        const ang = (k / 8) * Math.PI * 2 + ring * 0.39;
        const odx = Math.round(Math.cos(ang) * dist);
        const ody = Math.round(Math.sin(ang) * dist);
        // Ensure donor region stays within grid and mostly avoids the masked object
        let outHits = 0, maskHits = 0, err = 0, cnt = 0;
        const checkStep = Math.max(1, Math.floor(maskList.length / 32));
        for (let q = 0; q < maskList.length; q += checkStep) {
          const idx = maskList[q];
          const x = (idx % gw) + odx;
          const y = ((idx / gw) | 0) + ody;
          if (x < 0 || y < 0 || x >= gw || y >= gh) { outHits++; continue; }
          if (hardMask[y * gw + x] > 0) maskHits++;
        }
        if (outHits > 4 || maskHits > 2) continue;
        for (let q = 0; q < collarList.length; q += collarStep) {
          const idx = collarList[q];
          const x = clamp((idx % gw) + odx, 0, gw - 1);
          const y = clamp(((idx / gw) | 0) + ody, 0, gh - 1);
          const si = idx * 4;
          const di = (y * gw + x) * 4;
          err += Math.abs(srcData[si] - srcData[di]) +
                 Math.abs(srcData[si + 1] - srcData[di + 1]) +
                 Math.abs(srcData[si + 2] - srcData[di + 2]);
          cnt++;
        }
        const score = cnt > 0 ? err / cnt : 1e12;
        if (score < bestScore) { bestScore = score; bestDx = odx; bestDy = ody; }
      }
    }

    // 2. Frequency separation: extract high-frequency donor texture (pores/grain)
    const chR = new Float32Array(gn);
    const chG = new Float32Array(gn);
    const chB = new Float32Array(gn);
    const lfR = new Float32Array(gn);
    const lfG = new Float32Array(gn);
    const lfB = new Float32Array(gn);
    const tmp = new Float32Array(gn);

    for (let i = 0, k = 0; i < gn; i++, k += 4) {
      chR[i] = srcData[k];
      chG[i] = srcData[k + 1];
      chB[i] = srcData[k + 2];
    }
    const rSep = clamp(Math.round(gBrush * 0.35), 2, 7);
    _boxBlurCh(chR, lfR, tmp, gw, gh, rSep);
    _boxBlurCh(chG, lfG, tmp, gw, gh, rSep);
    _boxBlurCh(chB, lfB, tmp, gw, gh, rSep);

    // 3. Fast Gauss-Seidel SOR harmonic/Poisson LF diffusion inside mask (zero seam!)
    const solR = new Float32Array(chR);
    const solG = new Float32Array(chG);
    const solB = new Float32Array(chB);
    const hasDonor = (bestDx !== 0 || bestDy !== 0) && bestScore < 180;
    for (let q = 0; q < maskList.length; q++) {
      const i = maskList[q];
      if (hasDonor) {
        const dx = clamp((i % gw) + bestDx, 0, gw - 1);
        const dy = clamp(((i / gw) | 0) + bestDy, 0, gh - 1);
        const di = dy * gw + dx;
        if (hardMask[di] === 0) {
          solR[i] = lfR[di];
          solG[i] = lfG[di];
          solB[i] = lfB[di];
          continue;
        }
      }
      solR[i] = meanR;
      solG[i] = meanG;
      solB[i] = meanB;
    }

    const iters = maskList.length > 2500 ? 32 : 48;
    const omega = 1.70;
    const invO = 1 - omega;
    for (let it = 0; it < iters; it++) {
      for (let q = 0; q < maskList.length; q++) {
        const i = maskList[q];
        const x = i % gw;
        const y = (i / gw) | 0;
        let sR = 0, sG = 0, sB = 0, c = 0;
        if (x > 0) { sR += solR[i - 1]; sG += solG[i - 1]; sB += solB[i - 1]; c++; }
        if (x + 1 < gw) { sR += solR[i + 1]; sG += solG[i + 1]; sB += solB[i + 1]; c++; }
        if (y > 0) { sR += solR[i - gw]; sG += solG[i - gw]; sB += solB[i - gw]; c++; }
        if (y + 1 < gh) { sR += solR[i + gw]; sG += solG[i + gw]; sB += solB[i + gw]; c++; }
        if (c > 0) {
          const ic = 1 / c;
          solR[i] = invO * solR[i] + omega * sR * ic;
          solG[i] = invO * solG[i] + omega * sG * ic;
          solB[i] = invO * solB[i] + omega * sB * ic;
        }
      }
    }

    // 4. Combine solved seamless LF + donor HF texture (only if valid donor found)
    const healedRGBA = new Uint8ClampedArray(gn * 4);
    for (let i = 0, k = 0; i < gn; i++, k += 4) {
      if (softAlpha[i] === 0) {
        healedRGBA[k] = srcData[k];
        healedRGBA[k + 1] = srcData[k + 1];
        healedRGBA[k + 2] = srcData[k + 2];
        healedRGBA[k + 3] = 255;
        continue;
      }
      let hr = 0, hg = 0, hb = 0;
      if (hasDonor) {
        const dx = clamp((i % gw) + bestDx, 0, gw - 1);
        const dy = clamp(((i / gw) | 0) + bestDy, 0, gh - 1);
        const di = dy * gw + dx;
        if (hardMask[di] === 0) {
          hr = (chR[di] - lfR[di]) * 0.85;
          hg = (chG[di] - lfG[di]) * 0.85;
          hb = (chB[di] - lfB[di]) * 0.85;
        }
      }
      healedRGBA[k] = clamp(Math.round(solR[i] + hr), 0, 255);
      healedRGBA[k + 1] = clamp(Math.round(solG[i] + hg), 0, 255);
      healedRGBA[k + 2] = clamp(Math.round(solB[i] + hb), 0, 255);
      healedRGBA[k + 3] = 255;
    }

    // 5. Build tight rw x rh patch canvas strictly masked by exact full-res softAlpha (outerChanged === 0!)
    const { softAlpha: outAlpha } = rasterizeStrokeMask(pts, brushPx, rx, ry, rw, rh, featherPx, imgW, imgH);
    const patchCv = document.createElement('canvas');
    patchCv.width = rw;
    patchCv.height = rh;
    const pCtx = patchCv.getContext('2d', { willReadFrequently: true });
    const outImg = pCtx.createImageData(rw, rh);
    const od = outImg.data;
    const rgbTmp = [0, 0, 0];
    const gxScale = gw / cw;
    const gyScale = gh / ch;

    for (let y = 0; y < rh; y++) {
      const fy = (ry + y - cy0 + 0.5) * gyScale - 0.5;
      const row = y * rw;
      for (let x = 0; x < rw; x++) {
        const idx = row + x;
        const a = outAlpha[idx];
        const di = idx * 4;
        if (a === 0) {
          od[di] = 0; od[di + 1] = 0; od[di + 2] = 0; od[di + 3] = 0;
          continue;
        }
        const fx = (rx + x - cx0 + 0.5) * gxScale - 0.5;
        if (scale === 1) {
          const sx = clamp(Math.round(fx), 0, gw - 1);
          const sy = clamp(Math.round(fy), 0, gh - 1);
          const si = (sy * gw + sx) * 4;
          od[di] = healedRGBA[si];
          od[di + 1] = healedRGBA[si + 1];
          od[di + 2] = healedRGBA[si + 2];
        } else {
          _sampleBilinearRGB(healedRGBA, gw, gh, fx, fy, rgbTmp);
          od[di] = clamp(Math.round(rgbTmp[0]), 0, 255);
          od[di + 1] = clamp(Math.round(rgbTmp[1]), 0, 255);
          od[di + 2] = clamp(Math.round(rgbTmp[2]), 0, 255);
        }
        od[di + 3] = a;
      }
    }
    pCtx.putImageData(outImg, 0, 0);

    return {
      rx, ry, rw, rh, imgW, imgH,
      mode: 'smart',
      canvas: patchCv,
      ms: +(performance.now() - t0).toFixed(2)
    };
  }

  /**
   * Maps a 512x512 LaMa inpainted RGBA buffer into a tight rw x rh ROI patch canvas
   * strictly masked by softAlpha so pixels outside the brushed stroke NEVER change.
   */
  function buildPatchFromInpaint512(inpaintRGBA, cropBox, imgW, imgH, pts, brushSizePct) {
    const brushPx = _brushPxFromPct(brushSizePct, imgW, imgH);
    const bounds = computeStrokeBounds(pts, brushPx, imgW, imgH);
    const { rx, ry, rw, rh, featherPx } = bounds;
    const { softAlpha } = rasterizeStrokeMask(pts, brushPx, rx, ry, rw, rh, featherPx, imgW, imgH);

    const sz = 512;
    const patchCv = document.createElement('canvas');
    patchCv.width = rw;
    patchCv.height = rh;
    const pCtx = patchCv.getContext('2d', { willReadFrequently: true });
    const outImg = pCtx.createImageData(rw, rh);
    const od = outImg.data;
    const rgbTmp = [0, 0, 0];
    const { cx, cy, side } = cropBox;
    const invSide = sz / Math.max(1, side);

    for (let y = 0; y < rh; y++) {
      const fy = (ry + y - cy + 0.5) * invSide - 0.5;
      const row = y * rw;
      for (let x = 0; x < rw; x++) {
        const idx = row + x;
        const a = softAlpha[idx];
        const di = idx * 4;
        if (a === 0) {
          od[di] = 0; od[di + 1] = 0; od[di + 2] = 0; od[di + 3] = 0;
          continue;
        }
        const fx = (rx + x - cx + 0.5) * invSide - 0.5;
        _sampleBilinearRGB(inpaintRGBA, sz, sz, fx, fy, rgbTmp);
        od[di] = clamp(Math.round(rgbTmp[0]), 0, 255);
        od[di + 1] = clamp(Math.round(rgbTmp[1]), 0, 255);
        od[di + 2] = clamp(Math.round(rgbTmp[2]), 0, 255);
        od[di + 3] = a;
      }
    }
    pCtx.putImageData(outImg, 0, 0);
    return { rx, ry, rw, rh, imgW, imgH, mode: 'lama', canvas: patchCv };
  }

  /**
   * Tier 2: R2 LaMa ONNX 512x512 ROI Inpainting (Apache-2.0)
   */
  async function runLamaInpaint(srcCanvasOrImg, imgW, imgH, pts, brushSizePct, opts) {
    const t0 = performance.now();
    if (!AW.AiClient?.runInpaint) {
      throw new Error('AI 워커 클라이언트가 준비되지 않았습니다.');
    }
    const brushPx = _brushPxFromPct(brushSizePct, imgW, imgH);
    const bounds = computeStrokeBounds(pts, brushPx, imgW, imgH);
    const minDim = Math.min(imgW, imgH);
    const side = Math.round(clamp(Math.max(bounds.rw, bounds.rh) * 2.4, minDim * 0.20, minDim));
    const midX = bounds.rx + bounds.rw * 0.5;
    const midY = bounds.ry + bounds.rh * 0.5;
    const cx = clamp(Math.round(midX - side * 0.5), 0, Math.max(0, imgW - side));
    const cy = clamp(Math.round(midY - side * 0.5), 0, Math.max(0, imgH - side));
    const cropBox = { cx, cy, side };

    const sz = 512;
    const inCv = acqCanvas(sz, sz);
    let imageRGBA;
    try {
      const ig = inCv.getContext('2d', { willReadFrequently: true });
      ig.clearRect(0, 0, sz, sz);
      ig.imageSmoothingEnabled = true;
      ig.imageSmoothingQuality = 'high';
      ig.drawImage(srcCanvasOrImg, cx, cy, side, side, 0, 0, sz, sz);
      imageRGBA = ig.getImageData(0, 0, sz, sz).data;
    } finally {
      relCanvas(inCv);
    }

    const sPts = pts.map(pt => ({ x: ((pt.x * imgW - cx) / side), y: ((pt.y * imgH - cy) / side) }));
    const sBrush = Math.max(2, (brushPx / side) * sz);
    const { hardMask } = rasterizeStrokeMask(sPts, sBrush, 0, 0, sz, sz, 2, sz, sz);

    const res = await AW.AiClient.runInpaint({
      modelKey: 'lama-inpaint',
      modelUrl: '/r2-models/lama_fp16.onnx',
      size: sz,
      imageRGBA,
      maskAlpha: hardMask,
      forceProvider: opts?.forceProvider || null,
      preferWasm: !!opts?.preferWasm
    }, opts?.onProgress);

    const outRGBA = new Uint8ClampedArray(res.outRGBA);
    const patch = buildPatchFromInpaint512(outRGBA, cropBox, imgW, imgH, pts, brushSizePct);
    patch.ms = +(performance.now() - t0).toFixed(1);
    patch.provider = res.provider || '';
    return patch;
  }

  /**
   * Composites all saved ROI patches onto target context.
   * Uses exact integer drawImage when iw === imgW && ih === imgH (outerChanged === 0!).
   */
  function compositePatches(ctx, iw, ih, patches) {
    if (!ctx || !Array.isArray(patches) || !patches.length) return false;
    let drawn = false;
    for (let i = 0; i < patches.length; i++) {
      const p = patches[i];
      if (!p?.canvas) continue;
      if (iw === p.imgW && ih === p.imgH) {
        ctx.drawImage(p.canvas, p.rx, p.ry);
      } else {
        const sx = iw / Math.max(1, p.imgW);
        const sy = ih / Math.max(1, p.imgH);
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(p.canvas, 0, 0, p.rw, p.rh, p.rx * sx, p.ry * sy, p.rw * sx, p.rh * sy);
        ctx.restore();
      }
      drawn = true;
    }
    return drawn;
  }

  AW.AiEraser = {
    computeStrokeBounds,
    rasterizeStrokeMask,
    runSmartHeal,
    runLamaInpaint,
    buildPatchFromInpaint512,
    compositePatches,
    _sampleBilinearCh
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.AiEraser;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
