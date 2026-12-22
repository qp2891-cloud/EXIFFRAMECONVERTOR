/* Aperture World Portrait HD — Verified Commercial-Safe AI Model Registry
 * Separates code license, weight license, scale, input/output specs, and delivery path.
 * Excluded NC-licensed models (GFPGAN, CodeFormer, UltraSharp, SegFormer CelebAMask-HQ)
 * are NEVER registered as default built-in models.
 *
 * Exposes globalThis.AWEngine.Models
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const REGISTRY = {
    'span2x-nomos': {
      id: 'span2x-nomos',
      label: '2× SPAN (NomosUni-multijpg)',
      role: 'sr2x',
      scale: 2,
      url: './ai-models/2x-nomosuni-span-multijpg-fp16.onnx',
      fallbackUrl: './ai-models/2x-nomosuni-span-multijpg-fp32.onnx',
      sizeMB: 0.80,
      license: 'CC-BY-4.0 (weights) / Apache-2.0 (SPAN code)',
      author: 'Philip Hofmann (Helaman / Phips)',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: true,
      fixedHW: null,
      alignTo: 8,
      heavy: false,
      defaultBundled: true,
      desc: '초경량 2× 초해상도 + JPEG/압축/미세블러 복합 복원 (사전 축소 없이 원해상도 디테일 보존)'
    },
    'dejpeg-realplksr': {
      id: 'dejpeg-realplksr',
      label: '1× DeJPG (RealPLKSR-OTF)',
      role: 'dejpeg',
      scale: 1,
      url: './ai-models/1x-dejpg-realplksr-fp16.onnx',
      sizeMB: 14.20,
      license: 'CC-BY-4.0 (weights) / Apache-2.0 (RealPLKSR code)',
      author: 'Philip Hofmann (Helaman / Phips)',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: false,
      fixedHW: 256,
      alignTo: 16,
      heavy: true,
      defaultBundled: true,
      desc: '1× 원본 해상도 유지 JPEG 8×8 블록·모스키토 노이즈 전용 복원'
    },
    'realesr-general-x4v3': {
      id: 'realesr-general-x4v3',
      label: '4× Real-ESRGAN (general-x4v3)',
      role: 'sr4x',
      scale: 4,
      url: './ai-models/realesr-general-x4v3.onnx',
      sizeMB: 4.64,
      license: 'BSD-3-Clause',
      author: 'xinntao / Tencent ARC Lab',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: true,
      fixedHW: null,
      alignTo: 8,
      heavy: false,
      defaultBundled: true,
      desc: '저해상도(<1000px) 전용 경량 4× 초해상도 복원'
    },
    'nafnet-sidd-w32': {
      id: 'nafnet-sidd-w32',
      label: '1× NAFNet-SIDD-w32 (FP16)',
      role: 'denoise',
      scale: 1,
      url: './ai-models/nafnet-sidd-w32.manifest.json',
      sizeMB: 56.23,
      license: 'MIT',
      author: 'Megvii Research (ONNX: tomfl/obscura-models)',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: true,
      fixedHW: null,
      alignTo: 16,
      heavy: true,
      defaultBundled: true,
      desc: '1× 원본 해상도 유지 고감도 센서 노이즈 제거'
    },
    'modnet-fp16': {
      id: 'modnet-fp16',
      label: 'MODNet (FP16)',
      role: 'matting',
      scale: 1,
      url: './ai-models/modnet-fp16.onnx',
      sizeMB: 12.38,
      license: 'Apache-2.0',
      author: 'ZHKKKe / MODNet',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [-1, 1],
      dynamicHW: true,
      fixedHW: 512,
      alignTo: 32,
      heavy: false,
      defaultBundled: true,
      desc: '인물·머리카락 미세 가닥 경계 알파 매팅'
    }
  };

  function getModel(id) {
    return REGISTRY[id] || null;
  }

  function listCommercialSafe() {
    return Object.values(REGISTRY).filter(m => m.commercialSafe);
  }

  AW.Models = {
    REGISTRY,
    getModel,
    listCommercialSafe
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.Models;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
