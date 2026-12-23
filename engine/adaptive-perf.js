/* Aperture World Portrait HD — Unified Adaptive Performance Engine
 *
 * Single adaptive engine targeting high-end dGPU PCs, entry dGPU / iGPU laptops,
 * CPU-only environments, Android (mid-range & flagship), and iOS Safari.
 * Zero server cost — 100% local probing, micro-benchmarking, tier selection, and fallback.
 *
 * Exposes globalThis.AWEngine.AdaptivePerf
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const BENCH_CACHE_KEY = 'aw_adaptive_bench_v1';
  const MODE_STORAGE_KEY = 'aw_perf_mode';
  const TIER_ORDER = ['lite', 'balanced', 'ultra'];

  const TIERS = {
    lite: {
      id: 'lite',
      label: 'Lite',
      desc: '저사양 PC · 모바일 · CPU 안전 모드',
      workCaps: { '1x': 1280, '2x': 768, '4x': 512 },
      tileSizes: { 1: 192, 2: 128, 4: 96 },
      overlaps: { 1: 32, 2: 16, 4: 12 },
      maxBufferBytes: 64 * 1024 * 1024,
      previewMaxPx: 960,
      dragProxyMaxPx: 640,
      genRoiMaxPx: 512,
      genDragPreviewPx: 192,
      genMaxFaces: 1,
      genAllowTwoStageSr: false,
      genWarning: true,
      maxSessions: 1,
      maxConcurrency: 1,
      wasmThreads: 2,
      idleReleaseMs: 15000,
      preferLightweightModel: true
    },
    balanced: {
      id: 'balanced',
      label: 'Balanced',
      desc: '일반 PC · 내장 그래픽 · 플래그십 모바일 균형 모드',
      workCaps: { '1x': 2560, '2x': 1536, '4x': 1024 },
      tileSizes: { 1: 320, 2: 224, 4: 144 },
      overlaps: { 1: 48, 2: 24, 4: 16 },
      maxBufferBytes: 160 * 1024 * 1024,
      previewMaxPx: 1490,
      dragProxyMaxPx: 960,
      genRoiMaxPx: 512,
      genDragPreviewPx: 256,
      genMaxFaces: 2,
      genAllowTwoStageSr: false,
      genWarning: false,
      maxSessions: 2,
      maxConcurrency: 1,
      wasmThreads: 4,
      idleReleaseMs: 45000,
      preferLightweightModel: false
    },
    ultra: {
      id: 'ultra',
      label: 'Ultra',
      desc: '고성능 외장 GPU · 최대 해상도 및 2단계 1024px 지원',
      workCaps: { '1x': 4096, '2x': 1920, '4x': 1280 },
      tileSizes: { 1: 512, 2: 320, 4: 224 },
      overlaps: { 1: 64, 2: 32, 4: 24 },
      maxBufferBytes: 256 * 1024 * 1024,
      previewMaxPx: 2200,
      dragProxyMaxPx: 1280,
      genRoiMaxPx: 1024,
      genDragPreviewPx: 256,
      genMaxFaces: 4,
      genAllowTwoStageSr: true,
      genWarning: false,
      maxSessions: 3,
      maxConcurrency: 2,
      wasmThreads: 4,
      idleReleaseMs: 120000,
      preferLightweightModel: false
    }
  };

  // Valid minimal WebAssembly SIMD v128 module (returns v128.const 0)
  const WASM_SIMD_BYTES = new Uint8Array([
    0, 97, 115, 109, 1, 0, 0, 0,
    1, 5, 1, 96, 0, 1, 123,
    3, 2, 1, 0,
    10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11
  ]);

  const SW_REGEX = /swiftshader|llvmpipe|basic render|software|subzero|warp/i;

  let _mode = 'auto';
  let _caps = null;
  let _bench = null;
  let _autoTier = 'balanced';
  let _downshiftSteps = 0;
  let _thermalThrottled = false;
  let _fallbackHistory = [];
  let _listeners = [];
  let _initPromise = null;

  // Thermal / sustained-load watchdog state
  let _tileTimingCount = 0;
  let _baselineMsPerMpix = 0;
  let _slowStreak = 0;

  try {
    const saved = root.localStorage?.getItem(MODE_STORAGE_KEY);
    if (saved && (saved === 'auto' || TIERS[saved])) _mode = saved;
  } catch {}

  function detectDeviceInfo() {
    const nav = root.navigator || {};
    const ua = nav.userAgent || '';
    const platform = nav.platform || '';
    const maxTouch = nav.maxTouchPoints || 0;
    const isIOS = /iPhone|iPad|iPod/i.test(ua) || (platform === 'MacIntel' && maxTouch > 1);
    const isSafari = /^((?!chrome|android|crios|fxios|edgios).)*safari/i.test(ua);
    const isAndroid = /Android/i.test(ua);
    const innerW = typeof root.innerWidth === 'number' ? root.innerWidth : 1280;
    const isMobile = isIOS || isAndroid || innerW <= 820;
    const cores = Math.max(1, nav.hardwareConcurrency || 4);
    const memoryGB = typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null;
    const dpr = typeof root.devicePixelRatio === 'number' ? root.devicePixelRatio : 1;
    return { cores, memoryGB, isMobile, isAndroid, isIOS, isSafari, dpr, ua: ua.slice(0, 140) };
  }

  function detectWasmSimd() {
    try {
      if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') return false;
      return !!WebAssembly.validate(WASM_SIMD_BYTES);
    } catch {
      return false;
    }
  }

  async function probeWebGPU() {
    const info = {
      available: false,
      vendor: '',
      architecture: '',
      device: '',
      description: '',
      shaderF16: false,
      maxBufferSize: 0,
      maxStorageBufferBindingSize: 0,
      isSoftware: false
    };
    try {
      const gpu = root.navigator?.gpu;
      if (!gpu || typeof gpu.requestAdapter !== 'function') return info;
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return info;
      info.available = true;
      info.shaderF16 = !!(adapter.features && adapter.features.has && adapter.features.has('shader-f16'));
      const lim = adapter.limits || {};
      info.maxBufferSize = Number(lim.maxBufferSize || 0);
      info.maxStorageBufferBindingSize = Number(lim.maxStorageBufferBindingSize || 0);
      let ai = adapter.info || null;
      if (!ai && typeof adapter.requestAdapterInfo === 'function') {
        try { ai = await adapter.requestAdapterInfo(); } catch {}
      }
      if (ai) {
        info.vendor = String(ai.vendor || '');
        info.architecture = String(ai.architecture || '');
        info.device = String(ai.device || '');
        info.description = String(ai.description || '');
      }
      const sig = [info.vendor, info.architecture, info.device, info.description].join(' ');
      info.isSoftware = !!(adapter.isFallbackAdapter || SW_REGEX.test(sig));
    } catch {}
    return info;
  }

  function probeWebGL2() {
    const info = {
      available: false,
      maxTextureSize: 0,
      renderer: '',
      vendor: '',
      isSoftware: false
    };
    try {
      if (typeof document === 'undefined') return info;
      const cv = document.createElement('canvas');
      cv.width = 16; cv.height = 16;
      const gl = cv.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
      if (!gl) return info;
      info.available = true;
      info.maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE) || 0);
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      if (ext) {
        info.renderer = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '');
        info.vendor = String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) || '');
      } else {
        info.renderer = String(gl.getParameter(gl.RENDERER) || '');
      }
      info.isSoftware = SW_REGEX.test(info.renderer + ' ' + info.vendor);
      try { gl.getExtension('WEBGL_lose_context')?.loseContext(); } catch {}
      cv.width = cv.height = 1;
    } catch {}
    return info;
  }

  async function probeCapabilities(force) {
    if (_caps && !force) return _caps;
    const [webgpu] = await Promise.all([probeWebGPU()]);
    const webgl2 = probeWebGL2();
    const wasmSimd = detectWasmSimd();
    const wasmThreads = !!(root.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined');
    const device = detectDeviceInfo();
    _caps = { webgpu, webgl2, wasmSimd, wasmThreads, device, probedAt: Date.now() };
    return _caps;
  }

  function runCpuMicroBench() {
    const W = 256, H = 256, N = W * H;
    const src = new Uint8ClampedArray(N * 4);
    for (let i = 0; i < src.length; i += 4) {
      src[i] = (i * 7) & 255;
      src[i + 1] = (i * 13) & 255;
      src[i + 2] = (i * 3) & 255;
      src[i + 3] = 255;
    }
    const y = new Float32Array(N);
    const out = new Float32Array(N);
    const t0 = performance.now();
    for (let iter = 0; iter < 3; iter++) {
      for (let i = 0; i < N; i++) {
        const z = i * 4;
        y[i] = 0.299 * src[z] + 0.587 * src[z + 1] + 0.114 * src[z + 2];
      }
      for (let r = 1; r < H - 1; r++) {
        const row = r * W;
        for (let c = 1; c < W - 1; c++) {
          const i = row + c;
          out[i] = (y[i - 1] + y[i] + y[i + 1] + y[i - W] + y[i + W]) * 0.2;
        }
      }
    }
    // Keep result live against dead-code elimination
    const checksum = out[N >> 1];
    return { cpuMs: +(performance.now() - t0).toFixed(2), checksum: +checksum.toFixed(1) };
  }

  function runWebGL2MicroBench(webgl2Caps) {
    if (!webgl2Caps || !webgl2Caps.available || webgl2Caps.isSoftware || typeof document === 'undefined') {
      return -1;
    }
    let cv = null;
    try {
      cv = document.createElement('canvas');
      cv.width = 256; cv.height = 256;
      const gl = cv.getContext('webgl2', { antialias: false });
      if (!gl) return -1;
      const vs = gl.createShader(gl.VERTEX_SHADER);
      gl.shaderSource(vs, '#version 300 es\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}');
      gl.compileShader(vs);
      const fs = gl.createShader(gl.FRAGMENT_SHADER);
      gl.shaderSource(fs, '#version 300 es\nprecision mediump float;uniform sampler2D u;out vec4 o;void main(){o=texelFetch(u,ivec2(gl_FragCoord.xy),0);}');
      gl.compileShader(fs);
      const pr = gl.createProgram();
      gl.attachShader(pr, vs); gl.attachShader(pr, fs); gl.linkProgram(pr);
      gl.useProgram(pr);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(pr, 'p');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      const px = new Uint8Array(256 * 256 * 4);
      const t0 = performance.now();
      for (let k = 0; k < 2; k++) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 256, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.finish();
      }
      const gpuMs = +(performance.now() - t0).toFixed(2);
      gl.deleteTexture(tex); gl.deleteBuffer(buf); gl.deleteProgram(pr);
      gl.deleteShader(vs); gl.deleteShader(fs);
      try { gl.getExtension('WEBGL_lose_context')?.loseContext(); } catch {}
      cv.width = cv.height = 1;
      return gpuMs;
    } catch {
      if (cv) { try { cv.width = cv.height = 1; } catch {} }
      return -1;
    }
  }

  function classifyTier(caps, bench) {
    const dev = caps?.device || {};
    const gpu = caps?.webgpu || {};
    const gl = caps?.webgl2 || {};
    const cpuMs = bench?.cpuMs ?? 15;
    const gpuMs = bench?.gpuMs ?? -1;

    if (
      dev.isIOS ||
      (dev.memoryGB !== null && dev.memoryGB <= 3) ||
      (!gpu.available && (!gl.available || gl.isSoftware)) ||
      (dev.isMobile && cpuMs >= 20) ||
      cpuMs >= 40
    ) {
      return 'lite';
    }

    if (
      gpu.available &&
      !gpu.isSoftware &&
      !dev.isMobile &&
      cpuMs < 14 &&
      (gpuMs < 0 || gpuMs < 12) &&
      (dev.memoryGB === null || dev.memoryGB >= 8) &&
      (gpu.maxBufferSize === 0 || gpu.maxBufferSize >= 256 * 1024 * 1024)
    ) {
      return 'ultra';
    }

    return 'balanced';
  }

  async function runQuickBenchmark(opts) {
    const force = !!(opts && opts.force);
    if (!force && _bench) return _bench;
    if (!force) {
      try {
        const cached = root.sessionStorage?.getItem(BENCH_CACHE_KEY);
        if (cached) {
          const parsed = JSON.parse(cached);
          if (parsed && typeof parsed.cpuMs === 'number' && typeof parsed.gpuMs === 'number') {
            _bench = parsed;
            return _bench;
          }
        }
      } catch {}
    }

    const caps = _caps || (await probeCapabilities(false));
    const cpu = runCpuMicroBench();
    const gpuMs = runWebGL2MicroBench(caps.webgl2);
    const hiddenSoftware = gpuMs > 28;
    _bench = {
      cpuMs: cpu.cpuMs,
      gpuMs,
      hiddenSoftware,
      ts: Date.now()
    };
    try { root.sessionStorage?.setItem(BENCH_CACHE_KEY, JSON.stringify(_bench)); } catch {}
    return _bench;
  }

  async function probeRealModelCompat(aiClient, modelUrl) {
    const client = aiClient || AW.AiClient;
    if (!client || typeof client.canUseWorker !== 'function' || !client.canUseWorker()) {
      return { ok: false, provider: 'none', ms: 0, error: 'WORKER_UNAVAILABLE' };
    }
    const sz = 64;
    const rgba = new Uint8ClampedArray(sz * sz * 4);
    for (let i = 0; i < rgba.length; i += 4) { rgba[i] = 128; rgba[i + 1] = 112; rgba[i + 2] = 104; rgba[i + 3] = 255; }
    const t0 = performance.now();
    try {
      const res = await client.runTiled({
        modelKey: 'span2x-nomos',
        modelUrl: modelUrl || './ai-models/2x-nomosuni-span-multijpg-fp16.onnx',
        scale: 2,
        alignTo: 8,
        heavy: false,
        isMob: true,
        srcW: sz,
        srcH: sz,
        srcRGBA: rgba,
        tileSizeOverride: 64
      });
      return { ok: res.badTiles === 0 && res.outW === sz * 2, provider: res.provider, ms: +(performance.now() - t0).toFixed(1), error: '' };
    } catch (e) {
      return { ok: false, provider: 'error', ms: +(performance.now() - t0).toFixed(1), error: e?.message || String(e) };
    }
  }

  function notify() {
    const pol = getPolicy();
    for (const fn of _listeners) {
      try { fn(pol); } catch {}
    }
  }

  function getEffectiveTier(modeOverride) {
    const m = modeOverride || _mode;
    const baseTier = (m === 'auto' || !TIERS[m]) ? _autoTier : m;
    const baseIdx = Math.max(0, TIER_ORDER.indexOf(baseTier));
    if (m === 'auto') {
      return TIER_ORDER[Math.max(0, baseIdx - _downshiftSteps)];
    }
    // Even manual mode steps down safely on hard OOM/device-lost/thermal unless already lite
    return TIER_ORDER[Math.max(0, baseIdx - Math.min(_downshiftSteps, baseIdx))];
  }

  function getPolicy(modeOverride) {
    const effectiveTier = getEffectiveTier(modeOverride);
    const tpl = TIERS[effectiveTier] || TIERS.balanced;
    const caps = _caps;
    const canThreads = !!(caps ? (caps.wasmThreads && !caps.device.isIOS) : (root.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'));
    const safeThreads = canThreads ? Math.min(tpl.wasmThreads, caps?.device?.cores || tpl.wasmThreads) : 1;

    return {
      mode: modeOverride || _mode,
      autoTier: _autoTier,
      effectiveTier,
      downshiftSteps: _downshiftSteps,
      thermalThrottled: _thermalThrottled,
      fallbackHistory: _fallbackHistory.slice(-10),
      capabilities: caps,
      bench: _bench,
      id: tpl.id,
      label: tpl.label,
      desc: tpl.desc,
      workCaps: { ...tpl.workCaps },
      tileSizes: { ...tpl.tileSizes },
      overlaps: { ...tpl.overlaps },
      maxBufferBytes: tpl.maxBufferBytes,
      previewMaxPx: tpl.previewMaxPx,
      dragProxyMaxPx: tpl.dragProxyMaxPx,
      genRoiMaxPx: tpl.genRoiMaxPx,
      genDragPreviewPx: tpl.genDragPreviewPx,
      genMaxFaces: tpl.genMaxFaces,
      genAllowTwoStageSr: tpl.genAllowTwoStageSr,
      genWarning: tpl.genWarning,
      maxSessions: tpl.maxSessions,
      maxConcurrency: tpl.maxConcurrency,
      wasmThreads: safeThreads,
      idleReleaseMs: tpl.idleReleaseMs,
      preferLightweightModel: tpl.preferLightweightModel
    };
  }

  function setMode(mode) {
    if (mode !== 'auto' && !TIERS[mode]) return getPolicy();
    _mode = mode;
    _downshiftSteps = 0;
    _thermalThrottled = false;
    _slowStreak = 0;
    try { root.localStorage?.setItem(MODE_STORAGE_KEY, mode); } catch {}
    notify();
    return getPolicy();
  }

  function recordRuntimeEvent(ev) {
    if (!ev || !ev.type) return getPolicy();
    const rec = { type: ev.type, detail: String(ev.detail || '').slice(0, 160), ts: Date.now() };
    _fallbackHistory.push(rec);
    if (_fallbackHistory.length > 20) _fallbackHistory.shift();
    if (ev.type === 'webgpu_device_lost' || ev.type === 'oom' || ev.type === 'webgl_context_lost' || ev.type === 'tile_shrink' || ev.type === 'thermal_throttle') {
      if (_downshiftSteps < 2) _downshiftSteps++;
    }
    notify();
    return getPolicy();
  }

  function recordTileTiming(msPerMpix) {
    const v = Number(msPerMpix);
    if (!Number.isFinite(v) || v <= 0) return { throttled: _thermalThrottled, baseline: _baselineMsPerMpix };
    _tileTimingCount++;
    if (_tileTimingCount <= 2) {
      _baselineMsPerMpix = _tileTimingCount === 1 ? v : (_baselineMsPerMpix + v) * 0.5;
      _slowStreak = 0;
    } else if (v > Math.max(40, _baselineMsPerMpix * 1.65)) {
      _slowStreak++;
      if (_slowStreak >= 3 && !_thermalThrottled) {
        _thermalThrottled = true;
        recordRuntimeEvent({ type: 'thermal_throttle', detail: `Sustained slowdown: ${v.toFixed(1)} vs base ${_baselineMsPerMpix.toFixed(1)} ms/MP` });
      }
    } else {
      _slowStreak = Math.max(0, _slowStreak - 1);
      // Smoothly update baseline only when NOT slowing down
      _baselineMsPerMpix = _baselineMsPerMpix * 0.9 + v * 0.1;
    }
    return { throttled: _thermalThrottled, baseline: +_baselineMsPerMpix.toFixed(1), slowStreak: _slowStreak };
  }

  function resetRuntimeFallback() {
    _downshiftSteps = 0;
    _thermalThrottled = false;
    _fallbackHistory = [];
    _tileTimingCount = 0;
    _baselineMsPerMpix = 0;
    _slowStreak = 0;
    notify();
    return getPolicy();
  }

  function onChange(fn) {
    if (typeof fn === 'function') _listeners.push(fn);
  }

  async function init(opts) {
    const force = !!(opts && opts.force);
    if (_initPromise && !force) return _initPromise;
    _initPromise = (async () => {
      const caps = await probeCapabilities(force);
      const bench = await runQuickBenchmark({ force });
      _autoTier = classifyTier(caps, bench);
      notify();
      return getPolicy();
    })();
    return _initPromise;
  }

  AW.AdaptivePerf = {
    TIERS,
    init,
    probeCapabilities,
    runQuickBenchmark,
    probeRealModelCompat,
    classifyTier,
    setMode,
    getEffectiveTier,
    getPolicy,
    recordRuntimeEvent,
    recordTileTiming,
    resetRuntimeFallback,
    onChange
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.AdaptivePerf;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
