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
  let _seq = 0;
  const _jobs = new Map();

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
      const workerUrl = new URL('./engine/ai-worker.js', location.href).href;
      _worker = new Worker(workerUrl);
      _worker.onmessage = function (ev) {
        const msg = ev.data || {};
        const job = _jobs.get(msg.jobId);
        if (!job) return;
        if (msg.type === 'progress') {
          job.onProgress?.(msg);
        } else if (msg.type === 'log') {
          if (msg.level === 'warn') console.warn('[AW-Worker]', msg.msg);
        } else if (msg.type === 'done') {
          _jobs.delete(msg.jobId);
          job.resolve(msg);
        } else if (msg.type === 'cancelled') {
          _jobs.delete(msg.jobId);
          job.reject(new Error('CANCELLED'));
        } else if (msg.type === 'error') {
          _jobs.delete(msg.jobId);
          job.reject(new Error(msg.error || 'Worker inference error'));
        } else if (msg.type === 'released') {
          _jobs.delete(msg.jobId);
          job.resolve(true);
        }
      };
      _worker.onerror = function (err) {
        console.warn('[AW-Worker] Error, disabling worker:', err?.message || err);
        _workerFailed = true;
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
      tileSizeOverride: params.tileSizeOverride || 0,
      maxSessions: params.maxSessions || 2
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
      try { _worker.postMessage({ type: 'release', jobId, modelKey: modelKey || '' }); } catch { resolve(false); }
    });
  }

  AW.AiClient = {
    canUseWorker,
    runTiled,
    cancel,
    release
  };
})(typeof globalThis !== 'undefined' ? globalThis : self);
