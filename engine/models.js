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

  const CACHE_NAME = 'aw-onnx-models-v2';
  const LEGACY_CACHE_NAMES = ['aw-onnx-models-v1'];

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
    },
    'realesrgan-x4plus-fp16': {
      id: 'realesrgan-x4plus-fp16',
      label: '4× Real-ESRGAN x4+ (FP16 · 선택)',
      role: 'sr4x',
      scale: 4,
      url: './ai-models/optional/realesrgan_x4plus_fp16.onnx',
      sizeMB: 33.77,
      license: 'BSD-3-Clause',
      author: 'xinntao / Tencent ARC Lab',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: false,
      fixedHW: 128,
      alignTo: 8,
      heavy: true,
      forceProvider: null,
      defaultBundled: false,
      optionalDownload: true,
      desc: '선택 고품질 4× SR (WebGPU 검증: 368ms/타일, CPU 대비 50.08 dB)'
    },
    'fbcnn-color': {
      id: 'fbcnn-color',
      label: '1× FBCNN Color (JPEG · 선택)',
      role: 'dejpeg',
      scale: 1,
      url: './ai-models/optional/fbcnn_color.onnx',
      sizeMB: 143.89,
      license: 'Apache-2.0',
      author: 'Jiaxi Jiang / K. Zhang et al.',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: true,
      fixedHW: 256,
      alignTo: 16,
      heavy: true,
      forceProvider: null,
      defaultBundled: false,
      optionalDownload: true,
      desc: '선택 고품질 1× JPEG 복원 (WebGPU 검증: 605ms/타일, CPU 대비 133.35 dB)'
    },
    'nafnet-gopro-fp16': {
      id: 'nafnet-gopro-fp16',
      label: '1× NAFNet-GoPro-w32 (모션블러 · 선택)',
      role: 'deblur',
      scale: 1,
      url: './ai-models/optional/nafnet_fp16.onnx',
      sizeMB: 75.76,
      license: 'MIT',
      author: 'Megvii Research',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: false,
      fixedHW: 256,
      alignTo: 16,
      heavy: true,
      forceProvider: 'wasm',
      defaultBundled: false,
      optionalDownload: true,
      desc: '선택 1× 모션 블러 전용 복원 (WebGPU FP16 오버플로 회피로 WASM 강제: 1.15s/타일, +2.89 dB)'
    },
    'scunet-c25-fp16': {
      id: 'scunet-c25-fp16',
      label: '1× SCUNet-Color-25 (노이즈 · 선택)',
      role: 'denoise',
      scale: 1,
      url: './ai-models/optional/scunet_c25_fp16.onnx',
      sizeMB: 40.33,
      license: 'Apache-2.0',
      author: 'Kai Zhang et al. (CSZN)',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: true,
      fixedHW: 256,
      alignTo: 16,
      heavy: true,
      forceProvider: 'wasm',
      defaultBundled: false,
      optionalDownload: true,
      desc: '선택 고품질 1× 노이즈 제거 (WebGPU FP16 아티팩트 회피로 WASM 강제: 5.5s/타일, 32.97 dB)'
    },
    'lama-inpaint': {
      id: 'lama-inpaint',
      label: 'AI 지우개 (LaMa · 선택)',
      role: 'inpaint',
      scale: 1,
      url: '/r2-models/lama_fp16.onnx',
      sizeMB: 102,
      license: 'Apache-2.0',
      author: 'Roman Suvorov et al. (Samsung AI) / g-ronimo/lama ONNX export',
      commercialSafe: true,
      attributionRequired: true,
      inputRange: [0, 1],
      dynamicHW: false,
      fixedHW: 512,
      alignTo: 8,
      heavy: true,
      forceProvider: null,
      defaultBundled: false,
      optionalDownload: true,
      desc: '512×512 4채널 FP16 ROI 인페인팅(FFT matmul 최적화)으로 잡티·잔머리·오브젝트를 자연스럽게 제거 (R2 선택 다운로드)'
    }
  };

  let _probeCache = null;
  async function probeOptionalModels(baseHref) {
    if (_probeCache) return _probeCache;
    const result = { fbcnn: false, deblur: false, x4plus: false, scunet: false };
    if (typeof fetch !== 'function' || (typeof location !== 'undefined' && location.protocol === 'file:')) {
      _probeCache = result;
      return result;
    }
    const base = baseHref || (typeof location !== 'undefined' ? location.href : '');
    const map = [
      ['fbcnn', 'fbcnn-color'],
      ['deblur', 'nafnet-gopro-fp16'],
      ['x4plus', 'realesrgan-x4plus-fp16'],
      ['scunet', 'scunet-c25-fp16']
    ];
    await Promise.all(map.map(async ([k, id]) => {
      try {
        const u = base ? new URL(REGISTRY[id].url, base).href : REGISTRY[id].url;
        const r = await fetch(u, { method: 'HEAD', cache: 'no-store' });
        result[k] = !!r.ok;
      } catch {
        result[k] = false;
      }
    }));
    _probeCache = result;
    return result;
  }

  function resetOptionalProbe() {
    _probeCache = null;
  }

  function getModel(id) {
    return REGISTRY[id] || null;
  }

  function listCommercialSafe() {
    return Object.values(REGISTRY).filter(m => m.commercialSafe);
  }

  AW.Models = {
    CACHE_NAME,
    LEGACY_CACHE_NAMES,
    REGISTRY,
    getModel,
    listCommercialSafe,
    probeOptionalModels,
    resetOptionalProbe
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.Models;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
