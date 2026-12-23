/* Aperture World Portrait HD — Off-Main-Thread AI Worker Client
 * Dispatches tiled ONNX inference to engine/ai-worker.js on http(s)://
 * Gracefully reports unsupported on file:// so caller can fall back to main-thread execution.
 *
 * Exposes globalThis.AWEngine.AiClient
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  let _worker = null;
  let _workerFailed = false;
  let _workerCrashCount = 0;
  let _lastCrashAt = 0;
  const MAX_WORKER_CRASHES = 3;
  let _seq = 0;
  let _selfHealHandler = null;
  const _jobs = new Map();

  function resetWorkerState() {
    _workerFailed = false;
    _workerCrashCount = 0;
    _lastCrashAt = 0;
  }

  function setSelfHealHandler(fn) {
    _selfHealHandler = typeof fn === 'function' ? fn : null;
  }

  function canUseWorker() {
    if (_workerFailed) return false;
    if (typeof Worker === 'undefined') return false;
    if (typeof location !== 'undefined' && location.protocol === 'file:') return false;
    return true;
  }

  function ensureWorker() {
    if (_worker) return _worker;
    if (!canUseWorker()) return null;
    try {
      const bv = root.__AW_BUILD__ ? ('?v=' + encodeURIComponent(root.__AW_BUILD__)) : '';
      const workerUrl = new URL('./engine/ai-worker.js' + bv, location.href).href;
      _worker = new Worker(workerUrl);
      _worker.onmessage = function (ev) {
        const msg = ev.data || {};
        if (msg.type === 'log') {
          if (msg.level === 'warn') console.warn('[AW-Worker]', msg.msg);
          return;
        }
        if (msg.type === 'idleReleased') {
          AW.AdaptivePerf?.recordRuntimeEvent?.({ type: 'idle_release', detail: `Released ${msg.count || 0} idle session(s)` });
          return;
        }
        if (msg.type === 'modelSelfHeal') {
          try {
            root.__AW_LAST_MODEL_SELF_HEAL__ = {
              source: 'worker',
              url: msg.url || '',
              retryUrl: msg.retryUrl || '',
              reason: msg.reason || '',
              message: msg.message || '모델 캐시를 정리하고 다시 받는 중…',
              at: Date.now()
            };
          } catch {}
          try {
            if (_selfHealHandler) {
              _selfHealHandler(msg);
            } else if (typeof root.say === 'function') {
              root.say(msg.message || '모델 캐시를 정리하고 다시 받는 중…', 3200);
            }
          } catch {}
          const healJob = _jobs.get(msg.jobId);
          if (healJob?.onProgress) {
            healJob.onProgress({ type: 'progress', jobId: msg.jobId, stage: 'self-heal', text: msg.message || '모델 캐시를 정리하고 다시 받는 중…', pct: 0 });
          }
          return;
        }
        const job = _jobs.get(msg.jobId);
        if (!job) return;
        if (msg.type === 'progress') {
          job.onProgress?.(msg);
        } else if (msg.type === 'done') {
          _jobs.delete(msg.jobId);
          job.resolve(msg);
        } else if (msg.type === 'cancelled') {
          _jobs.delete(msg.jobId);
          job.reject(new Error('CANCELLED'));
        } else if (msg.type === 'error') {
          _jobs.delete(msg.jobId);
          const err = new Error(msg.error || 'Worker inference error');
          if (msg.stage) err.stage = msg.stage;
          if (msg.modelKey) err.modelKey = msg.modelKey;
          if (msg.provider) err.provider = msg.provider;
          job.reject(err);
        } else if (msg.type === 'released' || msg.type === 'stats' || msg.type === 'configured') {
          _jobs.delete(msg.jobId);
          job.resolve(msg.type === 'released' ? true : msg);
        }
      };
      _worker.onerror = function (err) {
        const now = Date.now();
        _workerCrashCount = (now - _lastCrashAt > 60000) ? 1 : (_workerCrashCount + 1);
        _lastCrashAt = now;
        _workerFailed = _workerCrashCount >= MAX_WORKER_CRASHES;
        console.warn('[AW-Worker] Error (' + _workerCrashCount + '/' + MAX_WORKER_CRASHES + '):', err?.message || err);
        try { _worker?.terminate?.(); } catch {}
        _worker = null;
        for (const [, job] of _jobs.entries()) {
          job.reject(new Error('WORKER_CRASHED'));
        }
        _jobs.clear();
      };
      return _worker;
    } catch (e) {
      _workerFailed = true;
      return null;
    }
  }

  function runTiled(params, onProgress) {
    const w = ensureWorker();
    if (!w) return Promise.reject(new Error('WORKER_UNAVAILABLE'));
    const jobId = ++_seq;
    const srcCopy = params.srcRGBA instanceof Uint8ClampedArray
      ? params.srcRGBA.buffer.slice(params.srcRGBA.byteOffset, params.srcRGBA.byteOffset + params.srcRGBA.byteLength)
      : params.srcRGBA;

    const absModelUrl = /^https?:\/\//i.test(params.modelUrl)
      ? params.modelUrl
      : new URL(params.modelUrl, location.href).href;

    const payload = {
      type: 'run',
      jobId,
      modelKey: params.modelKey,
      modelUrl: absModelUrl,
      baseHref: new URL('./engine/ai-worker.js', location.href).href,
      scale: params.scale || 1,
      fixedHW: params.fixedHW || null,
      alignTo: params.alignTo || 8,
      heavy: !!params.heavy,
      isMob: !!params.isMob,
      srcW: params.srcW,
      srcH: params.srcH,
      srcRGBA: srcCopy,
      usePreLift: !!params.usePreLift,
      forceProvider: params.forceProvider || null,
      preferWasm: !!params.preferWasm,
      tileSizeOverride: params.tileSizeOverride || 0,
      overlapOverride: params.overlapOverride || 0,
      maxBufferBytes: params.maxBufferBytes || 0,
      wasmThreads: params.wasmThreads || 0,
      idleReleaseMs: params.idleReleaseMs || 0,
      inputRange: params.inputRange || null,
      inputAffine: Array.isArray(params.inputAffine) && params.inputAffine.length === 2 ? params.inputAffine : null,
      maxSessions: params.maxSessions || 2,
      simulateError: params.simulateError || null
    };

    const transfers = [srcCopy];
    if (params.customBytes) {
      const cb = params.customBytes.buffer
        ? params.customBytes.buffer.slice(params.customBytes.byteOffset, params.customBytes.byteOffset + params.customBytes.byteLength)
        : params.customBytes;
      payload.customBytes = cb;
      transfers.push(cb);
    }

    return new Promise((resolve, reject) => {
      _jobs.set(jobId, { resolve, reject, onProgress });
      const handle = { jobId };
      if (params.onJobId) params.onJobId(jobId);
      try {
        w.postMessage(payload, transfers);
      } catch (e) {
        _jobs.delete(jobId);
        reject(e);
      }
      void handle;
    });
  }

  function cancel(jobId) {
    if (_worker && jobId) {
      try { _worker.postMessage({ type: 'cancel', jobId }); } catch {}
    }
  }

  function release(modelKey) {
    if (!_worker) return Promise.resolve(false);
    const jobId = ++_seq;
    return new Promise(resolve => {
      _jobs.set(jobId, { resolve, reject: () => resolve(false) });
      try { _worker.postMessage({ type: 'release', jobId, modelKey: modelKey || '' }); } catch { _jobs.delete(jobId); resolve(false); }
    });
  }

  function configure(opts) {
    const w = ensureWorker();
    if (!w) return Promise.resolve({ ok: false });
    const jobId = ++_seq;
    const o = opts || {};
    return new Promise(resolve => {
      _jobs.set(jobId, { resolve, reject: () => resolve({ ok: false }) });
      try {
        w.postMessage({
          type: 'configure',
          jobId,
          maxSessions: o.maxSessions || 0,
          wasmThreads: o.wasmThreads || 0,
          idleReleaseMs: o.idleReleaseMs || 0
        });
      } catch {
        _jobs.delete(jobId);
        resolve({ ok: false });
      }
    });
  }

  function getStats() {
    if (!_worker) return Promise.resolve({ activeSessions: 0, maxSessions: 0, wasmThreads: 0, idleReleaseMs: 0, sessions: [] });
    const jobId = ++_seq;
    return new Promise(resolve => {
      _jobs.set(jobId, { resolve, reject: () => resolve({ activeSessions: 0, sessions: [] }) });
      try { _worker.postMessage({ type: 'stats', jobId }); } catch { _jobs.delete(jobId); resolve({ activeSessions: 0, sessions: [] }); }
    });
  }

  function runInpaint(params, onProgress) {
    const w = ensureWorker();
    if (!w) return Promise.reject(new Error('WORKER_UNAVAILABLE'));
    const jobId = ++_seq;
    const imgCopy = params.imageRGBA instanceof Uint8ClampedArray
      ? params.imageRGBA.buffer.slice(params.imageRGBA.byteOffset, params.imageRGBA.byteOffset + params.imageRGBA.byteLength)
      : params.imageRGBA;
    const maskCopy = params.maskAlpha instanceof Uint8Array
      ? params.maskAlpha.buffer.slice(params.maskAlpha.byteOffset, params.maskAlpha.byteOffset + params.maskAlpha.byteLength)
      : params.maskAlpha;
    const absModelUrl = /^https?:\/\//i.test(params.modelUrl)
      ? params.modelUrl
      : new URL(params.modelUrl, location.href).href;

    const payload = {
      type: 'inpaint',
      jobId,
      modelKey: params.modelKey || 'lama-inpaint',
      modelUrl: absModelUrl,
      baseHref: new URL('./engine/ai-worker.js', location.href).href,
      size: params.size || 512,
      imageRGBA: imgCopy,
      maskAlpha: maskCopy,
      forceProvider: params.forceProvider || null,
      preferWasm: !!params.preferWasm,
      wasmThreads: params.wasmThreads || 0,
      idleReleaseMs: params.idleReleaseMs || 0,
      maxSessions: params.maxSessions || 2
    };
    return new Promise((resolve, reject) => {
      _jobs.set(jobId, { resolve, reject, onProgress });
      if (params.onJobId) params.onJobId(jobId);
      try {
        w.postMessage(payload, [imgCopy, maskCopy]);
      } catch (e) {
        _jobs.delete(jobId);
        reject(e);
      }
    });
  }

  function runVector(params) {
    const w = ensureWorker();
    if (!w) return Promise.reject(new Error('WORKER_UNAVAILABLE'));
    const jobId = ++_seq;
    const raw = params && params.inputData;
    const f32 = raw instanceof Float32Array ? raw : new Float32Array(raw || 0);
    const inputCopy = f32.buffer.slice(f32.byteOffset, f32.byteOffset + f32.byteLength);
    const absModelUrl = /^https?:\/\//i.test(params.modelUrl)
      ? params.modelUrl
      : new URL(params.modelUrl, location.href).href;
    const timeoutMs = Math.max(100, Number(params.timeoutMs) || 4000);

    const payload = {
      type: 'runVector',
      jobId,
      modelKey: params.modelKey || 'policy-model',
      modelUrl: absModelUrl,
      baseHref: new URL('./engine/ai-worker.js', location.href).href,
      inputName: params.inputName || '',
      inputShape: Array.isArray(params.inputShape) ? params.inputShape.slice() : [1, f32.length],
      inputData: inputCopy,
      outputName: params.outputName || ''
    };

    return new Promise((resolve, reject) => {
      let timer = null;
      const cleanup = () => { if (timer) { clearTimeout(timer); timer = null; } };
      _jobs.set(jobId, {
        resolve: msg => { cleanup(); resolve(msg); },
        reject: err => { cleanup(); reject(err); }
      });
      timer = setTimeout(() => {
        if (_jobs.has(jobId)) {
          _jobs.delete(jobId);
          reject(new Error('TIMEOUT'));
        }
      }, timeoutMs);
      try {
        w.postMessage(payload, [inputCopy]);
      } catch (e) {
        cleanup();
        _jobs.delete(jobId);
        reject(e);
      }
    });
  }

  function runSegFormer(params, onProgress) {
    const w = ensureWorker();
    if (!w) return Promise.reject(new Error('WORKER_UNAVAILABLE'));
    const jobId = ++_seq;
    const rawRgba = params.rgba;
    const rgbaCopy = rawRgba instanceof Uint8ClampedArray
      ? rawRgba.buffer.slice(rawRgba.byteOffset, rawRgba.byteOffset + rawRgba.byteLength)
      : rawRgba;
    const absModelUrl = /^https?:\/\//i.test(params.modelUrl)
      ? params.modelUrl
      : new URL(params.modelUrl, location.href).href;

    const payload = {
      type: 'segformer',
      jobId,
      modelUrl: absModelUrl,
      baseHref: new URL('./engine/ai-worker.js', location.href).href,
      size: params.size || 512,
      rgba: rgbaCopy,
      forceProvider: params.forceProvider || null,
      preferWasm: !!params.preferWasm,
      wasmThreads: params.wasmThreads || 0,
      idleReleaseMs: params.idleReleaseMs || 0,
      maxSessions: params.maxSessions || 2
    };
    return new Promise((resolve, reject) => {
      _jobs.set(jobId, { resolve, reject, onProgress });
      if (params.onJobId) params.onJobId(jobId);
      try {
        w.postMessage(payload, [rgbaCopy]);
      } catch (e) {
        _jobs.delete(jobId);
        reject(e);
      }
    });
  }

  function runMatting(params, onProgress) {
    const w = ensureWorker();
    if (!w) return Promise.reject(new Error('WORKER_UNAVAILABLE'));
    const jobId = ++_seq;
    const rawRgba = params.rgba;
    const rgbaCopy = rawRgba instanceof Uint8ClampedArray
      ? rawRgba.buffer.slice(rawRgba.byteOffset, rawRgba.byteOffset + rawRgba.byteLength)
      : rawRgba;
    const absModelUrl = /^https?:\/\//i.test(params.modelUrl)
      ? params.modelUrl
      : new URL(params.modelUrl, location.href).href;

    const payload = {
      type: 'matting',
      jobId,
      modelUrl: absModelUrl,
      baseHref: new URL('./engine/ai-worker.js', location.href).href,
      size: params.size || 512,
      rgba: rgbaCopy,
      forceProvider: params.forceProvider || null,
      preferWasm: !!params.preferWasm,
      wasmThreads: params.wasmThreads || 0,
      idleReleaseMs: params.idleReleaseMs || 0,
      maxSessions: params.maxSessions || 2
    };
    return new Promise((resolve, reject) => {
      _jobs.set(jobId, { resolve, reject, onProgress });
      if (params.onJobId) params.onJobId(jobId);
      try {
        w.postMessage(payload, [rgbaCopy]);
      } catch (e) {
        _jobs.delete(jobId);
        reject(e);
      }
    });
  }

  AW.AiClient = {
    canUseWorker,
    resetWorkerState,
    setSelfHealHandler,
    runTiled,
    runInpaint,
    runSegFormer,
    runMatting,
    runVector,
    cancel,
    release,
    configure,
    getStats
  };
})(typeof globalThis !== 'undefined' ? globalThis : self);
