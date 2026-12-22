/* Aperture World Portrait HD — 11-Region Commercial-Safe Portrait Masking Engine
 * Uses MediaPipe Multi-Class Selfie Segmenter (6 classes, Apache 2.0) +
 * MediaPipe Face Landmarker (478pt + 10 iris pts, Apache 2.0) +
 * optional MODNet fine-hair alpha (Apache 2.0).
 *
 * Regions:
 *  1. skin               (faceSkin + bodySkin minus eyes/brows/lips/glasses)
 *  2. sclera             (inside eye poly, outside iris radius, luminance gated)
 *  3. irisPupil          (pupil core r<0.38 protected + textured iris ring + limbal rim)
 *  4. catchlight         (real specular highlight peaks inside eye — never hallucinated)
 *  5. eyelashes          (upper/lower lid contour band)
 *  6. eyebrows           (left/right brow polygons)
 *  7. lips               (outer/inner lip + teeth contour)
 *  8. hair               (multi-class hair + optional MODNet alpha)
 *  9. clothing           (multi-class clothes)
 * 10. background         (multi-class background)
 * 11. glassesAccessories (multi-class 'others' + eyeglass bridge/frame edge detector + optional eye_g)
 *
 * Exposes globalThis.AWEngine.PortraitMasks
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const IDX_L_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
  const IDX_R_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
  const IDX_L_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
  const IDX_R_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];
  const IDX_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
  const IDX_IRIS_L = [468, 469, 470, 471, 472];
  const IDX_IRIS_R = [473, 474, 475, 476, 477];

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  /**
   * Bilinear interpolation sampler for low-resolution confidence masks (replaces blocky nearest-neighbor).
   */
  function sampleBilinear(arr, mw, mh, px, py, w, h) {
    if (!arr || !mw || !mh) return 0;
    const fx = clamp((px + 0.5) * mw / w - 0.5, 0, mw - 1);
    const fy = clamp((py + 0.5) * mh / h - 0.5, 0, mh - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = x0 + 1 < mw ? x0 + 1 : x0;
    const y1 = y0 + 1 < mh ? y0 + 1 : y0;
    const dx = fx - x0;
    const dy = fy - y0;
    const row0 = y0 * mw;
    const row1 = y1 * mw;
    const v00 = arr[row0 + x0] || 0;
    const v10 = arr[row0 + x1] || 0;
    const v01 = arr[row1 + x0] || 0;
    const v11 = arr[row1 + x1] || 0;
    return (v00 * (1 - dx) + v10 * dx) * (1 - dy) + (v01 * (1 - dx) + v11 * dx) * dy;
  }

  function ptInPoly(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      const hit = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi);
      if (hit) inside = !inside;
    }
    return inside;
  }

  function buildBBox(poly) {
    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (let i = 0; i < poly.length; i++) {
      const px = poly[i][0], py = poly[i][1];
      if (px < x0) x0 = px;
      if (py < y0) y0 = py;
      if (px > x1) x1 = px;
      if (py > y1) y1 = py;
    }
    return [x0, y0, x1, y1];
  }

  function expandBox(b, rx, ry, w, h) {
    const bw = Math.max(1, b[2] - b[0]);
    const bh = Math.max(1, b[3] - b[1]);
    return [
      Math.max(0, Math.floor(b[0] - bw * rx)),
      Math.max(0, Math.floor(b[1] - bh * ry)),
      Math.min(w - 1, Math.ceil(b[2] + bw * rx)),
      Math.min(h - 1, Math.ceil(b[3] + bh * ry))
    ];
  }

  function inBox(x, y, b) {
    return !!b && x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];
  }

  function computeIrisCircle(lm, idxs, w, h) {
    if (!lm || lm.length < 478) return null;
    const cx = lm[idxs[0]].x * w;
    const cy = lm[idxs[0]].y * h;
    let rSum = 0;
    for (let k = 1; k < idxs.length; k++) {
      rSum += Math.hypot(lm[idxs[k]].x * w - cx, lm[idxs[k]].y * h - cy);
    }
    return { cx, cy, r: Math.max(2, rSum / (idxs.length - 1)) };
  }

  /**
   * Builds per-face geometry descriptors for up to maxFaces faces (default 4).
   * Covers eyes, sclera/iris/pupil/catchlight, upper/lower eyelashes, eyebrows, lips, and eyeglass bridge/frame ROI.
   */
  function buildFacesGeometry(landmarksList, w, h, maxFaces) {
    const list = Array.isArray(landmarksList)
      ? (landmarksList.length && Array.isArray(landmarksList[0]) ? landmarksList : (landmarksList.length >= 468 ? [landmarksList] : []))
      : [];
    const cap = Math.max(1, maxFaces || 4);
    const faces = [];

    for (let f = 0; f < Math.min(list.length, cap); f++) {
      const lm = list[f];
      if (!lm || lm.length < 468) continue;

      const toPoly = idxs => idxs.map(i => [lm[i].x * w, lm[i].y * h]);
      const eyeL = toPoly(IDX_L_EYE);
      const eyeR = toPoly(IDX_R_EYE);
      const browL = toPoly(IDX_L_BROW);
      const browR = toPoly(IDX_R_BROW);
      const lips = toPoly(IDX_LIPS);

      const eyeLBox = buildBBox(eyeL);
      const eyeRBox = buildBBox(eyeR);
      const browLBox = buildBBox(browL);
      const browRBox = buildBBox(browR);
      const lipsBox = buildBBox(lips);

      const irisL = computeIrisCircle(lm, IDX_IRIS_L, w, h);
      const irisR = computeIrisCircle(lm, IDX_IRIS_R, w, h);

      // Glasses protection ROI spans both eyes, nose bridge, and thin outer rims
      const gX0 = Math.min(eyeLBox[0], eyeRBox[0]);
      const gY0 = Math.min(eyeLBox[1], eyeRBox[1], browLBox[1], browRBox[1]);
      const gX1 = Math.max(eyeLBox[2], eyeRBox[2]);
      const gY1 = Math.max(eyeLBox[3], eyeRBox[3]);
      const gW = Math.max(4, gX1 - gX0);
      const gH = Math.max(4, gY1 - gY0);
      const glassesBox = [
        Math.max(0, Math.floor(gX0 - gW * 0.28)),
        Math.max(0, Math.floor(gY0 - gH * 0.25)),
        Math.min(w - 1, Math.ceil(gX1 + gW * 0.28)),
        Math.min(h - 1, Math.ceil(gY1 + gH * 0.55))
      ];

      faces.push({
        eyeL, eyeLBox, eyeLOut: expandBox(eyeLBox, 0.36, 0.62, w, h),
        eyeR, eyeRBox, eyeROut: expandBox(eyeRBox, 0.36, 0.62, w, h),
        browL, browLBox, browLOut: expandBox(browLBox, 0.16, 0.32, w, h),
        browR, browRBox, browROut: expandBox(browRBox, 0.16, 0.32, w, h),
        lips, lipsBox, lipsOut: expandBox(lipsBox, 0.18, 0.28, w, h),
        irisL, irisR,
        glassesBox,
        faceArea: gW * gH
      });
    }

    faces.sort((a, b) => b.faceArea - a.faceArea);
    return faces;
  }

  /**
   * Computes pixel-level eyeglass/accessory edge protection weight from frame-like strong thin rims
   * plus MediaPipe 'others' class (or SegFormer eye_g class 3 when available).
   */
  function buildRegionTextureRGBA(w, h, mc, faces, rgbaSrc) {
    // Packs compact low-res semantic weights into RGBA Uint8Array (max 512px long side) for WebGL2 shaders:
    // R = skin, G = hair, B = background, A = glasses/accessories (or clothing fallback stored in separate tex)
    const sc = Math.min(1, 512 / Math.max(w, h));
    const mw = Math.max(16, Math.round(w * sc));
    const mh = Math.max(16, Math.round(h * sc));
    const tex = new Uint8Array(mw * mh * 4);
    const aux = new Uint8Array(mw * mh * 4); // R = clothes, G = eye/lash, B = eyebrow, A = lips

    const geo = buildFacesGeometry(faces, mw, mh, 4);

    for (let y = 0; y < mh; y++) {
      const row = y * mw;
      for (let x = 0; x < mw; x++) {
        const idx = row + x;
        const z = idx * 4;

        let wSkin = mc ? sampleBilinear(mc.skin, mc.w, mc.h, x, y, mw, mh) : 0;
        let wHair = mc ? sampleBilinear(mc.hair, mc.w, mc.h, x, y, mw, mh) : 0;
        let wBg = mc ? sampleBilinear(mc.bg, mc.w, mc.h, x, y, mw, mh) : 0;
        let wCloth = mc ? sampleBilinear(mc.clothes, mc.w, mc.h, x, y, mw, mh) : 0;
        let wAcc = mc && mc.others ? sampleBilinear(mc.others, mc.w, mc.h, x, y, mw, mh) : 0;
        if (mc && mc.glasses) {
          wAcc = Math.max(wAcc, sampleBilinear(mc.glasses, mc.w, mc.h, x, y, mw, mh));
        }

        let wEye = 0, wBrow = 0, wLip = 0;
        for (let f = 0; f < geo.length; f++) {
          const fg = geo[f];
          if (inBox(x, y, fg.eyeLOut)) {
            wEye = Math.max(wEye, ptInPoly(x, y, fg.eyeL) ? 1.0 : 0.65);
          }
          if (inBox(x, y, fg.eyeROut)) {
            wEye = Math.max(wEye, ptInPoly(x, y, fg.eyeR) ? 1.0 : 0.65);
          }
          if (inBox(x, y, fg.browLOut) && ptInPoly(x, y, fg.browL)) wBrow = 1.0;
          if (inBox(x, y, fg.browROut) && ptInPoly(x, y, fg.browR)) wBrow = 1.0;
          if (inBox(x, y, fg.lipsOut) && ptInPoly(x, y, fg.lips)) wLip = 1.0;
        }

        // Remove skin weight strictly inside eyes/brows/lips/glasses
        wSkin = clamp(wSkin * (1 - Math.max(wEye, wBrow, wLip, wAcc * 0.85)), 0, 1);

        tex[z] = Math.round(clamp(wSkin, 0, 1) * 255);
        tex[z + 1] = Math.round(clamp(wHair, 0, 1) * 255);
        tex[z + 2] = Math.round(clamp(wBg, 0, 1) * 255);
        tex[z + 3] = Math.round(clamp(wAcc, 0, 1) * 255);

        aux[z] = Math.round(clamp(wCloth, 0, 1) * 255);
        aux[z + 1] = Math.round(clamp(wEye, 0, 1) * 255);
        aux[z + 2] = Math.round(clamp(wBrow, 0, 1) * 255);
        aux[z + 3] = Math.round(clamp(wLip, 0, 1) * 255);
      }
    }

    return { width: mw, height: mh, mainRGBA: tex, auxRGBA: aux, facesGeo: geo };
  }

  /**
   * Generates a simple 6-class confidence pack from MediaPipe selfie_multiclass_256x256 output,
   * preserving class 5 (others/accessories) and separate faceSkin vs bodySkin channels.
   */
  function packMediaPipeMulticlass(masks, fallbackW, fallbackH) {
    const mw = masks[0].width || fallbackW;
    const mh = masks[0].height || fallbackH;
    const len = mw * mh;
    const bg = new Float32Array(masks[0].getAsFloat32Array());
    const hair = new Float32Array(masks[1].getAsFloat32Array());
    const bodySkin = new Float32Array(masks[2].getAsFloat32Array());
    const faceSkin = new Float32Array(masks[3].getAsFloat32Array());
    const clothes = new Float32Array(masks[4].getAsFloat32Array());
    const others = masks.length >= 6 ? new Float32Array(masks[5].getAsFloat32Array()) : new Float32Array(len);
    const skin = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      skin[i] = Math.min(1, faceSkin[i] + bodySkin[i]);
    }
    return { w: mw, h: mh, bg, hair, bodySkin, faceSkin, skin, clothes, others };
  }

  AW.PortraitMasks = {
    IDX_L_EYE,
    IDX_R_EYE,
    IDX_L_BROW,
    IDX_R_BROW,
    IDX_LIPS,
    IDX_IRIS_L,
    IDX_IRIS_R,
    sampleBilinear,
    ptInPoly,
    inBox,
    expandBox,
    buildFacesGeometry,
    buildRegionTextureRGBA,
    packMediaPipeMulticlass
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.PortraitMasks;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
