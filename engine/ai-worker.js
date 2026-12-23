/* Aperture World Portrait HD — Dedicated Off-Main-Thread AI Inference Worker
 * Runs ONNX Runtime Web (WebGPU -> WASM SIMD+Threads fallback), chunked manifest loading,
 * Cache API caching, adaptive Hann overlap-weighted tiling, tensor disposal, and OOM/device-lost recovery.
 */
'use strict';

(function(){
  let q = '';
  try { const v = new URL(self.location.href).searchParams.get('v'); if (v) q = '?v=' + encodeURIComponent(v); } catch {}
  importScripts('./tiling.js' + q);
})();

const AW_CACHE_NAME = 'aw-onnx-models-v2';
const AW_CACHE_NAMES = [AW_CACHE_NAME, 'aw-onnx-models-v1'];
const AW_SELF_HEAL_TOAST = '모델 캐시를 정리하고 다시 받는 중…';
const AW_MODEL_IDB_RE = /onnx|model[-_]?cache|ai[-_]?model/i;
const WORKERS_LIMIT_BYTES = 25 * 1024 * 1024;
const CDN_ORT_JS = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.js';
const CDN_ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';

let _ort = null;
let _ortInitPromise = null;
let _sessions = new Map(); // modelKey -> { session, provider, lastUsed, url }
let _policySessions = new Map(); // modelKey -> { session, provider, lastUsed, url }
let _maxSessions = 2;
let _wasmThreads = 0;
let _idleReleaseMs = 45000;
let _idleTimer = null;
let _activeJobs = 0;
let _cancelledTokens = new Set();
const _jobAbortControllers = new Map();

function createCancelledError() {
  const e = new Error('CANCELLED');
  e.name = 'AbortError';
  return e;
}

function isJobCancelled(jobId) {
  return !!(jobId && _cancelledTokens.has(jobId));
}

function isCancelError(err, jobId) {
  return err?.name === 'AbortError' || err?.message === 'CANCELLED' || isJobCancelled(jobId);
}

function getJobSignal(jobId) {
  if (!jobId) return undefined;
  if (_cancelledTokens.has(jobId)) throw createCancelledError();
  let ac = _jobAbortControllers.get(jobId);
  if (!ac) {
    ac = new AbortController();
    _jobAbortControllers.set(jobId, ac);
  }
  return ac.signal;
}

function cleanupJobAbort(jobId) {
  if (!jobId) return;
  _jobAbortControllers.delete(jobId);
  _cancelledTokens.delete(jobId);
}

function clearIdleTimer() {
  if (_idleTimer) { clearTimeout(_idleTimer); _idleTimer = null; }
}

function scheduleIdleRelease() {
  clearIdleTimer();
  if (_idleReleaseMs <= 0 || _sessions.size === 0 || _activeJobs > 0) return;
  _idleTimer = setTimeout(async () => {
    _idleTimer = null;
    if (_activeJobs > 0 || _sessions.size === 0) return;
    const count = _sessions.size;
    for (const [k, rec] of Array.from(_sessions.entries())) {
      _sessions.delete(k);
      try { await rec.session?.release?.(); } catch {}
    }
    self.postMessage({ type: 'idleReleased', count });
  }, _idleReleaseMs);
}

function applyWasmThreadLimit() {
  if (!self.ort?.env?.wasm) return;
  try {
    if (self.crossOriginIsolated) {
      const hw = self.navigator?.hardwareConcurrency || 4;
      const cap = _wasmThreads > 0 ? _wasmThreads : Math.max(2, Math.min(4, hw));
      self.ort.env.wasm.numThreads = Math.max(1, Math.min(4, Math.min(cap, hw)));
    } else {
      self.ort.env.wasm.numThreads = 1;
    }
  } catch {}
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

async function urlExists(url) {
  try {
    const r = await fetch(url, { method: 'HEAD', cache: 'no-store' });
    return r.ok;
  } catch {
    return false;
  }
}

async function loadOrt(baseHref) {
  if (_ort) return _ort;
  if (_ortInitPromise) return _ortInitPromise;

  _ortInitPromise = (async () => {
    const localOrtBase = new URL('../ai-models/ort/', baseHref || self.location.href).href;
    let hasLocalWasm = false;
    try {
      const [okJs, okMjs, okWasm] = await Promise.all([
        urlExists(localOrtBase + 'ort.webgpu.min.js'),
        urlExists(localOrtBase + 'ort-wasm-simd-threaded.jsep.mjs'),
        urlExists(localOrtBase + 'ort-wasm-simd-threaded.jsep.wasm')
      ]);
      hasLocalWasm = okMjs && okWasm;
      if (!self.ort && okJs) {
        importScripts(localOrtBase + 'ort.webgpu.min.js');
      }
    } catch {}

    if (!self.ort) {
      importScripts(CDN_ORT_JS);
    }
    if (!self.ort) throw new Error('ONNX Runtime Web 로드 실패');

    const wasmBase = hasLocalWasm ? localOrtBase : CDN_ORT_WASM;
    try {
      self.ort.env.wasm.wasmPaths = wasmBase;
      self.ort.env.wasm.proxy = false; // already inside dedicated Worker
      self.ort.env.wasm.simd = true;
      applyWasmThreadLimit();
    } catch {}

    _ort = self.ort;
    return _ort;
  })();

  try {
    return await _ortInitPromise;
  } catch (e) {
    _ortInitPromise = null;
    throw e;
  }
}

function stripRetryParam(rawUrl) {
  try {
    const u = new URL(rawUrl, self.location.href);
    u.searchParams.delete('retry');
    return u.href;
  } catch {
    return String(rawUrl || '');
  }
}

function buildRetryUrl(rawUrl, ts = Date.now()) {
  try {
    const u = new URL(rawUrl, self.location.href);
    u.searchParams.set('retry', String(ts));
    return u.href;
  } catch {
    const s = String(rawUrl || '');
    return s + (s.includes('?') ? '&' : '?') + 'retry=' + ts;
  }
}

function looksLikeHtmlBytes(u8) {
  if (!u8 || u8.byteLength < 5) return false;
  let head = '';
  const n = Math.min(32, u8.byteLength);
  for (let i = 0; i < n; i++) head += String.fromCharCode(u8[i]);
  return /^\s*(?:<!doctype\s+html|<html\b|<head\b|<body\b)/i.test(head);
}

async function evictModelFromIndexedDB(cleanUrl, rawUrl, targetPath) {
  let deleted = 0;
  if (typeof indexedDB === 'undefined') return deleted;
  try {
    const dbs = typeof indexedDB.databases === 'function' ? await indexedDB.databases() : [];
    const targets = (dbs || []).filter(d => d && d.name && AW_MODEL_IDB_RE.test(d.name));
    for (const info of targets) {
      await new Promise(resolve => {
        let settled = false;
        const done = () => { if (!settled) { settled = true; resolve(); } };
        const timer = setTimeout(done, 1200);
        try {
          const req = indexedDB.open(info.name);
          req.onupgradeneeded = () => {
            try { req.transaction?.abort(); } catch {}
          };
          req.onerror = () => { clearTimeout(timer); done(); };
          req.onsuccess = () => {
            const db = req.result;
            try {
              const storeNames = Array.from(db.objectStoreNames || []);
              if (!storeNames.length) { db.close(); clearTimeout(timer); done(); return; }
              const tx = db.transaction(storeNames, 'readwrite');
              for (const sName of storeNames) {
                const st = tx.objectStore(sName);
                try { st.delete(cleanUrl); } catch {}
                if (rawUrl && rawUrl !== cleanUrl) { try { st.delete(rawUrl); } catch {} }
                try {
                  const curReq = st.openCursor();
                  curReq.onsuccess = () => {
                    const cur = curReq.result;
                    if (!cur) return;
                    const k = typeof cur.key === 'string' ? cur.key : '';
                    const vUrl = (cur.value && typeof cur.value === 'object' && typeof cur.value.url === 'string') ? cur.value.url : '';
                    if ((k && (k === cleanUrl || k === rawUrl || (targetPath && k.includes(targetPath)))) ||
                        (vUrl && (vUrl === cleanUrl || vUrl === rawUrl || (targetPath && vUrl.includes(targetPath))))) {
                      try { cur.delete(); deleted++; } catch {}
                    }
                    cur.continue();
                  };
                } catch {}
              }
              tx.oncomplete = tx.onerror = tx.onabort = () => {
                try { db.close(); } catch {}
                clearTimeout(timer);
                done();
              };
            } catch {
              try { db.close(); } catch {}
              clearTimeout(timer);
              done();
            }
          };
        } catch {
          clearTimeout(timer);
          done();
        }
      });
    }
  } catch {}
  return deleted;
}

async function evictModelCache(rawUrl) {
  const cleanUrl = stripRetryParam(rawUrl);
  let targetPath = '';
  try { targetPath = new URL(cleanUrl, self.location.href).pathname; } catch {}
  let cacheDeleted = 0;
  try {
    if ('caches' in self) {
      const existing = await caches.keys().catch(() => []);
      const names = new Set([...AW_CACHE_NAMES, ...existing.filter(n => /aw|onnx|r2|model|ai/i.test(n))]);
      for (const cName of names) {
        try {
          const c = await caches.open(cName);
          if (await c.delete(cleanUrl)) cacheDeleted++;
          if (rawUrl && rawUrl !== cleanUrl && await c.delete(rawUrl)) cacheDeleted++;
          if (targetPath) {
            const ks = await c.keys();
            for (const req of ks) {
              try {
                if (new URL(req.url).pathname === targetPath) {
                  if (await c.delete(req)) cacheDeleted++;
                }
              } catch {}
            }
          }
        } catch {}
      }
    }
  } catch {}
  const idbDeleted = await evictModelFromIndexedDB(cleanUrl, rawUrl, targetPath);
  return { cleanUrl, cacheDeleted, idbDeleted };
}

function notifyWorkerSelfHeal(jobId, url, retryUrl, reason) {
  try {
    self.postMessage({
      type: 'modelSelfHeal',
      jobId: jobId || 0,
      url,
      retryUrl,
      reason: String(reason || ''),
      message: AW_SELF_HEAL_TOAST
    });
  } catch {}
}

async function fetchCachedBytes(url, onProgress, opts = {}) {
  const minBytes = typeof opts.minBytes === 'number' ? opts.minBytes : 50000;
  const bypassCache = !!opts.bypassCache;
  const isRetry = !!opts.isRetry;
  const allowRetry = opts.allowRetry !== false && !isRetry;
  const jobId = opts.jobId || 0;
  const signal = opts.signal || (jobId ? getJobSignal(jobId) : undefined);
  const cleanUrl = stripRetryParam(url);
  let foundPoisonedCache = false;

  if (signal?.aborted || isJobCancelled(jobId)) throw createCancelledError();

  if (!bypassCache && !isRetry) {
    try {
      if ('caches' in self) {
        for (const cName of AW_CACHE_NAMES) {
          const c = await caches.open(cName);
          const hit = await c.match(cleanUrl);
          if (hit) {
            const buf = new Uint8Array(await hit.arrayBuffer());
            if (buf.byteLength >= minBytes && !looksLikeHtmlBytes(buf)) {
              return { bytes: buf, didRetry: false, fromCache: true, cleanUrl };
            }
            foundPoisonedCache = true;
          }
        }
      }
    } catch {
      foundPoisonedCache = true;
    }
  }

  if (signal?.aborted || isJobCancelled(jobId)) throw createCancelledError();

  if (foundPoisonedCache && allowRetry) {
    await evictModelCache(cleanUrl);
    const retryUrl = buildRetryUrl(cleanUrl);
    notifyWorkerSelfHeal(jobId, cleanUrl, retryUrl, 'corrupt_cache');
    return fetchCachedBytes(cleanUrl, onProgress, { ...opts, signal, bypassCache: true, isRetry: true, allowRetry: false, _retryUrl: retryUrl });
  }

  const fetchUrl = isRetry ? (opts._retryUrl || buildRetryUrl(cleanUrl)) : cleanUrl;
  const fetchCache = isRetry ? 'no-store' : 'default';

  const attemptDownload = async () => {
    let res;
    try {
      res = await fetch(fetchUrl, { cache: fetchCache, signal });
    } catch (netErr) {
      if (isCancelError(netErr, jobId) || signal?.aborted) throw createCancelledError();
      throw new Error('[모델 다운로드] 네트워크 오류 (' + fetchUrl + '): ' + (netErr?.message || String(netErr)));
    }
    if (!res.ok) throw new Error('[모델 다운로드] 실패 (HTTP ' + res.status + '): ' + fetchUrl);
    const ct = (res.headers.get('content-type') || '').toLowerCase();
    if (ct.includes('text/html')) throw new Error('[모델 다운로드] 모델 파일 대신 HTML 응답: ' + fetchUrl);

    const total = parseInt(res.headers.get('content-length') || '0', 10) || 0;
    let bytes;
    if (res.body && typeof res.body.getReader === 'function' && total > 0) {
      const reader = res.body.getReader();
      const chunks = [];
      let got = 0, lastPct = -1;
      while (true) {
        if (signal?.aborted || isJobCancelled(jobId)) {
          try { await reader.cancel(); } catch {}
          throw createCancelledError();
        }
        const { done, value } = await reader.read();
        if (done) break;
        if (signal?.aborted || isJobCancelled(jobId)) {
          try { await reader.cancel(); } catch {}
          throw createCancelledError();
        }
        chunks.push(value);
        got += value.byteLength;
        const pct = Math.min(99, Math.round((got * 100) / total));
        if (pct !== lastPct) { lastPct = pct; onProgress?.(pct); }
      }
      bytes = new Uint8Array(got);
      let off = 0;
      for (const ch of chunks) { bytes.set(ch, off); off += ch.byteLength; }
    } else {
      bytes = new Uint8Array(await res.arrayBuffer());
      if (signal?.aborted || isJobCancelled(jobId)) throw createCancelledError();
    }

    if (bytes.byteLength < minBytes || looksLikeHtmlBytes(bytes)) {
      throw new Error('손상되었거나 비어 있는 모델 파일');
    }
    return bytes;
  };

  try {
    const bytes = await attemptDownload();
    if (signal?.aborted || isJobCancelled(jobId)) throw createCancelledError();
    try {
      if ('caches' in self) {
        const c = await caches.open(AW_CACHE_NAME);
        await c.put(cleanUrl, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } }));
      }
    } catch {}
    return { bytes, didRetry: isRetry, fromCache: false, cleanUrl };
  } catch (err) {
    if (isCancelError(err, jobId) || signal?.aborted) {
      throw createCancelledError();
    }
    if (allowRetry) {
      await evictModelCache(cleanUrl);
      const retryUrl = buildRetryUrl(cleanUrl);
      notifyWorkerSelfHeal(jobId, cleanUrl, retryUrl, err?.message || 'fetch_failed');
      return fetchCachedBytes(cleanUrl, onProgress, { ...opts, signal, bypassCache: true, isRetry: true, allowRetry: false, _retryUrl: retryUrl });
    }
    await evictModelCache(cleanUrl);
    throw err;
  }
}

async function fetchModelBytes(absUrl, jobId, opts = {}) {
  const cleanUrl = stripRetryParam(absUrl);
  const forceRetry = !!opts.forceRetry;
  const signal = jobId ? getJobSignal(jobId) : undefined;
  if (signal?.aborted || isJobCancelled(jobId)) throw createCancelledError();
  if (/\.json(\?|$)/i.test(cleanUrl)) {
    const loadManifestJson = async (isRetry, customRetryUrl) => {
      const mfUrl = isRetry ? (customRetryUrl || buildRetryUrl(cleanUrl)) : cleanUrl;
      const res = await fetch(mfUrl, { cache: isRetry ? 'no-store' : 'default', signal });
      if (!res.ok) throw new Error('매니페스트 로드 실패 (HTTP ' + res.status + ')');
      const ct = (res.headers.get('content-type') || '').toLowerCase();
      if (ct.includes('text/html')) throw new Error('매니페스트 대신 HTML 응답');
      const mf = await res.json();
      if (!mf || !Array.isArray(mf.parts) || !mf.parts.length) throw new Error('잘못된 매니페스트 형식');
      return mf;
    };
    let mf, anyRetry = forceRetry;
    try {
      mf = await loadManifestJson(forceRetry, null);
    } catch (e) {
      if (isCancelError(e, jobId) || signal?.aborted) throw createCancelledError();
      if (forceRetry) throw e;
      await evictModelCache(cleanUrl);
      const retryUrl = buildRetryUrl(cleanUrl);
      notifyWorkerSelfHeal(jobId, cleanUrl, retryUrl, e?.message || 'manifest_failed');
      mf = await loadManifestJson(true, retryUrl);
      anyRetry = true;
    }
    const base = new URL(cleanUrl);
    const chunks = [];
    const urls = [cleanUrl];
    let total = 0;
    for (let i = 0; i < mf.parts.length; i++) {
      if (signal?.aborted || isJobCancelled(jobId)) throw createCancelledError();
      self.postMessage({ type: 'progress', jobId, stage: 'download', text: '모델 수신 중 (' + (i + 1) + '/' + mf.parts.length + ')…', pct: Math.round((i / mf.parts.length) * 100) });
      const partUrl = new URL(mf.parts[i], base).href;
      urls.push(partUrl);
      const pr = await fetchCachedBytes(partUrl, null, {
        jobId,
        signal,
        bypassCache: forceRetry,
        isRetry: forceRetry,
        allowRetry: !forceRetry
      });
      if (pr.didRetry) anyRetry = true;
      if (pr.bytes.byteLength > WORKERS_LIMIT_BYTES) {
        self.postMessage({ type: 'log', level: 'warn', msg: 'Part > 25MiB limit: ' + mf.parts[i] });
      }
      chunks.push(pr.bytes);
      total += pr.bytes.byteLength;
    }
    const merged = new Uint8Array(total);
    let off = 0;
    for (const ch of chunks) { merged.set(ch, off); off += ch.byteLength; }
    return { bytes: merged, didRetry: anyRetry, urls };
  }
  const r = await fetchCachedBytes(cleanUrl, pct => {
    self.postMessage({ type: 'progress', jobId, stage: 'download', text: '모델 다운로드 중… ' + pct + '%', pct });
  }, {
    jobId,
    signal,
    bypassCache: forceRetry,
    isRetry: forceRetry,
    allowRetry: !forceRetry
  });
  return { bytes: r.bytes, didRetry: r.didRetry, urls: [r.cleanUrl] };
}

async function evictOldSessions(keepKey) {
  if (_sessions.size < _maxSessions) return;
  const entries = Array.from(_sessions.entries()).filter(([k]) => k !== keepKey);
  entries.sort((a, b) => a[1].lastUsed - b[1].lastUsed);
  while (_sessions.size >= _maxSessions && entries.length) {
    const [evictKey, rec] = entries.shift();
    _sessions.delete(evictKey);
    try { await rec.session?.release?.(); } catch {}
  }
}

async function ensureSession(modelKey, absUrl, baseHref, forceProvider, jobId, customBytes, preferWasm) {
  const existing = _sessions.get(modelKey);
  const targetEp = forceProvider || (preferWasm ? 'wasm' : null);
  if (existing && existing.url === absUrl && !customBytes && (!targetEp || existing.provider === targetEp)) {
    existing.lastUsed = Date.now();
    return existing;
  }
  if (existing) {
    _sessions.delete(modelKey);
    try { await existing.session?.release?.(); } catch {}
  }

  await evictOldSessions(modelKey);
  const ort = await loadOrt(baseHref);
  const providers = forceProvider ? [forceProvider] : (preferWasm ? ['wasm'] : (self.navigator?.gpu ? ['webgpu', 'wasm'] : ['wasm']));

  const tryCreateSession = async (buf) => {
    let sess = null, usedProvider = '', lastErr = null;
    for (const ep of providers) {
      try {
        self.postMessage({ type: 'progress', jobId, stage: 'init', text: ep.toUpperCase() + ' 세션 초기화 중…', pct: 0 });
        sess = await ort.InferenceSession.create(buf, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all'
        });
        usedProvider = ep;
        break;
      } catch (e) {
        lastErr = e;
        if (ep === 'wasm' && (self.ort?.env?.wasm?.numThreads || 1) > 1) {
          const prevThreads = self.ort.env.wasm.numThreads;
          self.postMessage({
            type: 'log',
            level: 'warn',
            msg: 'WASM 멀티스레드(' + prevThreads + ') 세션 실패 → 싱글스레드(1) 재시도: ' + (e?.message || String(e))
          });
          try {
            _wasmThreads = 1;
            self.ort.env.wasm.numThreads = 1;
            sess = await ort.InferenceSession.create(buf, {
              executionProviders: ['wasm'],
              graphOptimizationLevel: 'all'
            });
            usedProvider = 'wasm';
            break;
          } catch (e1) {
            lastErr = e1;
          }
        }
      }
    }
    return { sess, usedProvider, lastErr };
  };

  let fetched = customBytes
    ? { bytes: new Uint8Array(customBytes), didRetry: true, urls: [] }
    : await fetchModelBytes(absUrl, jobId, { forceRetry: false });
  if (isJobCancelled(jobId)) throw createCancelledError();
  let created = await tryCreateSession(fetched.bytes);

  // Self-heal once if session creation failed on potentially corrupted/stale cached model bytes
  if (!created.sess && !customBytes && !fetched.didRetry && !isJobCancelled(jobId)) {
    const urlsToEvict = fetched.urls?.length ? fetched.urls : [absUrl];
    for (const u of urlsToEvict) await evictModelCache(u);
    const retryUrl = buildRetryUrl(stripRetryParam(absUrl));
    notifyWorkerSelfHeal(jobId, stripRetryParam(absUrl), retryUrl, created.lastErr?.message || 'session_create_failed');
    try {
      fetched = await fetchModelBytes(absUrl, jobId, { forceRetry: true });
      created = await tryCreateSession(fetched.bytes);
    } catch (healErr) {
      if (isCancelError(healErr, jobId)) throw createCancelledError();
      created.lastErr = healErr;
    }
    if (!created.sess && !isJobCancelled(jobId)) {
      for (const u of (fetched.urls?.length ? fetched.urls : [absUrl])) await evictModelCache(u);
    }
  }

  if (!created.sess) {
    throw new Error('[세션 초기화/' + modelKey + '] ' + (created.lastErr?.message || String(created.lastErr)));
  }

  const rec = { session: created.sess, provider: created.usedProvider, lastUsed: Date.now(), url: absUrl };
  _sessions.set(modelKey, rec);
  return rec;
}

async function runTiledInference(msg) {
  const {
    jobId, modelKey, modelUrl, baseHref, scale, fixedHW, alignTo, heavy,
    isMob, srcW, srcH, srcRGBA, usePreLift, tileSizeOverride, overlapOverride,
    maxBufferBytes, wasmThreads, idleReleaseMs, customBytes, maxSessions, inputRange,
    inputAffine, preferWasm, simulateError
  } = msg;
  const isNegOneToOne = Array.isArray(inputRange) && inputRange[0] === -1 && inputRange[1] === 1;
  const hasAffine = Array.isArray(inputAffine) && inputAffine.length === 2 && Number.isFinite(inputAffine[0]) && inputAffine[0] > 0 && Number.isFinite(inputAffine[1]);
  const affA = hasAffine ? inputAffine[0] : 1;
  const affB = hasAffine ? inputAffine[1] : 0;

  if (maxSessions) _maxSessions = Math.max(1, maxSessions);
  if (wasmThreads) { _wasmThreads = Math.max(1, Math.min(4, wasmThreads)); applyWasmThreadLimit(); }
  if (typeof idleReleaseMs === 'number' && idleReleaseMs > 0) _idleReleaseMs = idleReleaseMs;

  clearIdleTimer();
  _activeJobs++;
  const T = self.AWEngine.Tiling;
  const t0 = performance.now();
  let acc = null;
  let fallbackEvents = [];
  let simulatedOnce = false;
  let firstTileError = '';
  let consecErrCount = 0;
  let lastErrSig = '';
  let currentStage = 'session_init';
  let currentProvider = '';

  try {
    let rec = await ensureSession(modelKey, modelUrl, baseHref, msg.forceProvider || null, jobId, customBytes, !!preferWasm);
    if (_cancelledTokens.has(jobId)) {
      _cancelledTokens.delete(jobId);
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    let { session, provider } = rec;
    currentProvider = provider;
    currentStage = 'tile_infer';
    const ort = _ort;

    const srcData = new Uint8ClampedArray(srcRGBA);
    const s = Math.max(1, Math.round(scale || 1));
    const outW = srcW * s;
    const outH = srcH * s;

    // Optional low-light pre-lift gamma + exact inverse LUT
    let preLut = null, invLut = null;
    if (usePreLift && !hasAffine) {
      const lumHist = new Uint32Array(256);
      let lumCnt = 0;
      for (let i = 0; i < srcData.length; i += 16) {
        const lv = Math.round(0.299 * srcData[i] + 0.587 * srcData[i + 1] + 0.114 * srcData[i + 2]);
        if (lv >= 8) { lumHist[clamp(lv, 0, 255)]++; lumCnt++; }
      }
      let p25 = 0.5;
      if (lumCnt > 16) {
        const tgt = lumCnt * 0.25;
        let accH = 0;
        for (let b = 8; b < 256; b++) { accH += lumHist[b]; if (accH >= tgt) { p25 = b / 255; break; } }
      }
      const preGamma = p25 < 0.38 ? clamp(0.66 + (p25 - 0.12) * 1.30, 0.66, 1.0) : 1.0;
      if (preGamma < 0.985) {
        preLut = new Float32Array(256);
        invLut = new Uint8Array(1025);
        const invG = 1 / preGamma;
        for (let k = 0; k < 256; k++) preLut[k] = Math.pow(k / 255, preGamma);
        for (let k = 0; k <= 1024; k++) invLut[k] = clamp(Math.round(Math.pow(k / 1024, invG) * 255), 0, 255);
      }
    }

    let plan = T.computeAdaptiveTilePlan(srcW, srcH, s, {
      isMob: !!isMob,
      heavy: !!heavy,
      provider,
      alignTo: alignTo || 8,
      tileSizeOverride: fixedHW || tileSizeOverride || 0,
      overlapOverride: overlapOverride || 0,
      maxBufferBytes: maxBufferBytes || 0
    });

    acc = new T.WeightedTileAccumulator(outW, outH);
    const inName = session.inputNames?.find(k => k !== 'faithful') || session.inputNames?.[0] || 'input';
    const outName = session.outputNames?.[0] || 'output';
    const hasFaithful = !!(session.inputNames && session.inputNames.includes('faithful'));
    // Default faithful tensor to rank-1 [1] (matches 4xNomosWebPhoto photo-x4.onnx); auto-flip to [] if metadata/error asks for rank-0
    let faithfulDims = [1];
    try {
      const fMeta = session.inputMetadata?.find?.(m => m && m.name === 'faithful');
      const fShape = fMeta?.shape || fMeta?.dimensions || null;
      if (Array.isArray(fShape) && fShape.length === 0) faithfulDims = [];
    } catch {}
    let faithfulFlipped = false;
    let badTiles = 0;
    let deviceLostFallback = false;
    let oomShrinks = 0;

    for (let idx = 0; idx < plan.tiles.length; idx++) {
      if (_cancelledTokens.has(jobId)) {
        _cancelledTokens.delete(jobId);
        self.postMessage({ type: 'cancelled', jobId });
        return;
      }

      const tile = plan.tiles[idx];
      const ts = plan.tileSize;
      const plane = ts * ts;
      const oTile = ts * s;
      const input = new Float32Array(3 * plane);

      for (let y = 0; y < ts; y++) {
        const gy = T.mirrorIdx(tile.ty0 + y, srcH);
        const rOff = y * ts;
        const sOff = gy * srcW;
        for (let x = 0; x < ts; x++) {
          const gx = T.mirrorIdx(tile.tx0 + x, srcW);
          const si = (sOff + gx) * 4;
          const di = rOff + x;
          if (hasAffine) {
            input[di] = (srcData[si] / 255) * affA + affB;
            input[plane + di] = (srcData[si + 1] / 255) * affA + affB;
            input[2 * plane + di] = (srcData[si + 2] / 255) * affA + affB;
          } else if (preLut) {
            input[di] = isNegOneToOne ? preLut[srcData[si]] * 2 - 1 : preLut[srcData[si]];
            input[plane + di] = isNegOneToOne ? preLut[srcData[si + 1]] * 2 - 1 : preLut[srcData[si + 1]];
            input[2 * plane + di] = isNegOneToOne ? preLut[srcData[si + 2]] * 2 - 1 : preLut[srcData[si + 2]];
          } else {
            input[di] = isNegOneToOne ? (srcData[si] / 127.5 - 1) : (srcData[si] / 255);
            input[plane + di] = isNegOneToOne ? (srcData[si + 1] / 127.5 - 1) : (srcData[si + 1] / 255);
            input[2 * plane + di] = isNegOneToOne ? (srcData[si + 2] / 127.5 - 1) : (srcData[si + 2] / 255);
          }
        }
      }

      let inTensor = null, faithfulTensor = null, outMap = null;
      let failed = false;
      try {
        if (simulateError && !simulatedOnce && idx === 0) {
          simulatedOnce = true;
          if (simulateError === 'fatal_tile') {
            throw new Error('Simulated fatal non-recoverable tile schema error');
          }
          throw new Error(simulateError === 'oom_buffer' ? 'Simulated OOM buffer allocation failed' : 'Simulated WebGPU device lost');
        }
        if (simulateError === 'fatal_tile') {
          throw new Error('Simulated fatal non-recoverable tile schema error');
        }
        inTensor = new ort.Tensor('float32', input, [1, 3, ts, ts]);
        const feeds = { [inName]: inTensor };
        if (hasFaithful) {
          faithfulTensor = new ort.Tensor('float32', new Float32Array([0.35]), faithfulDims);
          feeds.faithful = faithfulTensor;
        }
        outMap = await session.run(feeds);
        const outTensor = outMap[outName] || Object.values(outMap)[0];
        const od = (typeof outTensor.getData === 'function') ? await outTensor.getData() : outTensor.data;
        if (!od || od.length !== 3 * oTile * oTile) throw new Error('출력 텐서 크기 불일치 (' + (od?.length || 0) + ' != ' + (3 * oTile * oTile) + ')');

        let bad = false;
        for (let k = 0; k < od.length; k += 257) {
          if (!Number.isFinite(od[k])) { bad = true; break; }
        }
        if (bad) throw new Error('비유한(NaN/Inf) 출력 감지');

        let odNorm = od;
        if (hasAffine) {
          const invA = 1 / affA;
          odNorm = new Float32Array(od.length);
          for (let k = 0; k < od.length; k++) odNorm[k] = (od[k] - affB) * invA;
        } else if (isNegOneToOne) {
          odNorm = new Float32Array(od.length);
          for (let k = 0; k < od.length; k++) odNorm[k] = od[k] * 0.5 + 0.5;
        }

        acc.addTileNCHW(
          odNorm, oTile,
          tile.tx0 * s, tile.ty0 * s,
          tile.validW * s, tile.validH * s,
          plan.overlap * s, tile.edgeFlags, invLut
        );
        consecErrCount = 0;
        lastErrSig = '';
      } catch (err) {
        const em = err?.message || String(err);
        if (!firstTileError) firstTileError = em;
        const sig = em.slice(0, 120);
        if (sig === lastErrSig) consecErrCount++;
        else { lastErrSig = sig; consecErrCount = 1; }
        self.postMessage({ type: 'log', level: 'warn', msg: `[타일 #${idx + 1}/${plan.total}][${modelKey}/${provider}] ${em}` });

        // Auto-adapt faithful rank ([1] <-> []) if model explicitly disagrees
        if (hasFaithful && /faithful/i.test(em) && /rank|shape|dims/i.test(em) && !faithfulFlipped) {
          faithfulDims = faithfulDims.length ? [] : [1];
          faithfulFlipped = true;
          consecErrCount = 0;
          lastErrSig = '';
          idx--;
          continue;
        }

        const isRecoverable = /device|lost|oom|alloc|buffer|webgpu|memory|rangeerror|nan|inf|비유한/i.test(em);
        const isOomOnly = /oom|alloc|buffer|memory|rangeerror/i.test(em) && !/device.*lost|nan|inf|비유한/i.test(em);
        const hitConsecLimit = consecErrCount >= 3;

        // Step 1: WebGPU OOM -> evict unused sessions & halve tile size while staying on WebGPU
        if (isOomOnly && provider === 'webgpu' && oomShrinks === 0 && !fixedHW && plan.tileSize > 128) {
          oomShrinks++;
          consecErrCount = 0;
          lastErrSig = '';
          for (const [k, r0] of Array.from(_sessions.entries())) {
            if (k !== modelKey) { _sessions.delete(k); try { await r0.session?.release?.(); } catch {} }
          }
          const nextTile = Math.max(96, Math.floor((plan.tileSize * 0.5) / (alignTo || 8)) * (alignTo || 8));
          fallbackEvents.push({ from: 'webgpu', to: 'webgpu_smaller_tile', fromTile: plan.tileSize, toTile: nextTile, reason: em });
          self.postMessage({ type: 'log', level: 'warn', msg: `WebGPU OOM 감지 → 타일 축소 (${plan.tileSize}→${nextTile}px)` });
          acc.release();
          acc = new T.WeightedTileAccumulator(outW, outH);
          plan = T.computeAdaptiveTilePlan(srcW, srcH, s, {
            isMob: true, heavy: true, provider, alignTo: alignTo || 8,
            tileSizeOverride: nextTile, overlapOverride: Math.max(12, Math.floor(nextTile * 0.125)), maxBufferBytes: Math.floor((maxBufferBytes || 128 * 1024 * 1024) * 0.5)
          });
          badTiles = 0;
          idx = -1;
          continue;
        }
        // Step 2: WebGPU device lost / NaN / repeated OOM / 3 consecutive failures -> switch session to WASM SIMD & restart cleanly
        if ((isRecoverable || hitConsecLimit) && provider === 'webgpu' && !deviceLostFallback) {
          deviceLostFallback = true;
          fallbackEvents.push({ from: 'webgpu', to: 'wasm', reason: em });
          self.postMessage({ type: 'log', level: 'warn', msg: 'WebGPU 오류 감지 → WASM 폴백 전환: ' + em });
          try {
            rec = await ensureSession(modelKey, modelUrl, baseHref, 'wasm', jobId, customBytes, true);
            session = rec.session;
            provider = rec.provider;
            currentProvider = provider;
            consecErrCount = 0;
            lastErrSig = '';
            // Restart from tile 0 on WASM so previously failed WebGPU tiles are cleanly inferred with badTiles=0
            acc.release();
            acc = new T.WeightedTileAccumulator(outW, outH);
            badTiles = 0;
            idx = -1;
            continue;
          } catch (fbErr) {
            throw new Error('[타일 추론/' + modelKey + '/WASM 폴백 실패] ' + (fbErr?.message || String(fbErr)) + ' (원인: ' + firstTileError + ')');
          }
        }
        // Step 3: WASM OOM -> evict sessions & shrink tile size
        else if (isRecoverable && !/nan|inf|비유한/i.test(em) && provider === 'wasm' && oomShrinks < 2 && !fixedHW && plan.tileSize > 96) {
          oomShrinks++;
          consecErrCount = 0;
          lastErrSig = '';
          for (const [k, r0] of Array.from(_sessions.entries())) {
            if (k !== modelKey) { _sessions.delete(k); try { await r0.session?.release?.(); } catch {} }
          }
          const nextTile = Math.max(64, Math.floor((plan.tileSize * 0.5) / (alignTo || 8)) * (alignTo || 8));
          fallbackEvents.push({ from: 'wasm', to: 'wasm_smaller_tile', fromTile: plan.tileSize, toTile: nextTile, reason: em });
          self.postMessage({ type: 'log', level: 'warn', msg: `WASM 메모리 부족 → 타일 축소 (${plan.tileSize}→${nextTile}px)` });
          acc.release();
          acc = new T.WeightedTileAccumulator(outW, outH);
          plan = T.computeAdaptiveTilePlan(srcW, srcH, s, {
            isMob: true, heavy: true, provider, alignTo: alignTo || 8,
            tileSizeOverride: nextTile, overlapOverride: Math.max(8, Math.floor(nextTile * 0.125))
          });
          badTiles = 0;
          idx = -1;
          continue;
        } else {
          failed = true;
          if (hitConsecLimit) {
            throw new Error('[타일 추론/' + modelKey + '/' + provider.toUpperCase() + '] 연속 ' + consecErrCount + '타일 동일 오류로 중단 (' + (idx + 1) + '/' + plan.total + '): ' + firstTileError);
          }
        }
      } finally {
        try { inTensor?.dispose?.(); } catch {}
        try { faithfulTensor?.dispose?.(); } catch {}
        if (outMap) {
          for (const t of Object.values(outMap)) { try { t?.dispose?.(); } catch {} }
        }
      }

      // Step 4: Graceful tile original fallback
      if (failed) {
        badTiles++;
        acc.addTileRGBAFallback(
          srcData, srcW, srcH,
          tile.tx0, tile.ty0, s,
          tile.tx0 * s, tile.ty0 * s,
          tile.validW * s, tile.validH * s,
          plan.overlap * s, tile.edgeFlags
        );
      }

      self.postMessage({
        type: 'progress',
        jobId,
        stage: 'infer',
        done: idx + 1,
        total: plan.total,
        pct: Math.round(((idx + 1) / plan.total) * 100),
        provider
      });
    }

    const outRGBA = acc.finalizeToRGBA();
    const ms = +(performance.now() - t0).toFixed(1);
    self.postMessage(
      {
        type: 'done',
        jobId,
        outW,
        outH,
        outRGBA: outRGBA.buffer,
        provider,
        ms,
        tiles: plan.total,
        tileSize: plan.tileSize,
        overlap: plan.overlap,
        badTiles,
        firstTileError,
        fallbackEvents,
        activeSessions: _sessions.size
      },
      [outRGBA.buffer]
    );
  } catch (err) {
    if (isCancelError(err, jobId)) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    err.awStage = currentStage;
    err.awModelKey = modelKey;
    err.awProvider = currentProvider;
    throw err;
  } finally {
    cleanupJobAbort(jobId);
    if (acc) { try { acc.release(); } catch {} }
    _activeJobs = Math.max(0, _activeJobs - 1);
    scheduleIdleRelease();
  }
}

function _f32ToF16Arr(f32) {
  const out = new Uint16Array(f32.length);
  const fView = new Float32Array(1);
  const uView = new Uint32Array(fView.buffer);
  for (let i = 0; i < f32.length; i++) {
    fView[0] = f32[i];
    const x = uView[0];
    const sign = (x >>> 16) & 0x8000;
    let exp = ((x >>> 23) & 0xff) - 112;
    let mant = x & 0x7fffff;
    if (exp <= 0) {
      out[i] = exp < -10 ? sign : (sign | (((mant | 0x800000) >>> (1 - exp)) >>> 13));
    } else if (exp >= 31) {
      out[i] = sign | 0x7c00;
    } else {
      out[i] = sign | (exp << 10) | (mant >>> 13);
    }
  }
  return out;
}

function _f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : ((s ? -1 : 1) * Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

async function runInpaintInference(msg) {
  const {
    jobId, modelKey, modelUrl, baseHref, size,
    imageRGBA, maskAlpha, forceProvider, preferWasm,
    wasmThreads, idleReleaseMs, maxSessions
  } = msg;
  const sz = size || 512;
  const plane = sz * sz;
  if (maxSessions) _maxSessions = Math.max(1, maxSessions);
  if (wasmThreads) { _wasmThreads = Math.max(1, Math.min(4, wasmThreads)); applyWasmThreadLimit(); }
  if (typeof idleReleaseMs === 'number' && idleReleaseMs > 0) _idleReleaseMs = idleReleaseMs;

  clearIdleTimer();
  _activeJobs++;
  const t0 = performance.now();
  let currentStage = 'session_init';
  let currentProvider = '';
  let imgTensor = null, maskTensor = null, outMap = null;
  try {
    let rec = await ensureSession(modelKey || 'lama-inpaint', modelUrl, baseHref, forceProvider || null, jobId, null, !!preferWasm);
    if (_cancelledTokens.has(jobId)) {
      _cancelledTokens.delete(jobId);
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    let { session, provider } = rec;
    currentProvider = provider;
    currentStage = 'inpaint_infer';
    const ort = _ort;

    const rgba = new Uint8ClampedArray(imageRGBA);
    const mask = new Uint8Array(maskAlpha);

    const metaFor = (sess, name) => {
      try {
        const md = sess.inputMetadata;
        if (Array.isArray(md)) return md.find(m => m && m.name === name) || null;
        if (md && typeof md === 'object') return md[name] || null;
      } catch {}
      return null;
    };
    const isFp16 = (sess, name) => {
      const m = metaFor(sess, name);
      const t = String(m?.type || '').toLowerCase();
      return t.includes('float16') || t === 'fp16';
    };

    const buildFeeds = (sess) => {
      const names = sess.inputNames || [];
      const outName = sess.outputNames?.[0] || 'output';
      let tImg = null, tMask = null, feeds = {};
      if (names.length === 1) {
        // Single 4-channel tensor [1, 4, sz, sz] (e.g., g-ronimo/lama lama_512_fp16.onnx)
        const inName = names[0] || 'input';
        const inF32 = new Float32Array(4 * plane);
        for (let i = 0; i < plane; i++) {
          const m = mask[i] > 127 ? 1 : 0;
          const si = i * 4;
          if (m) {
            inF32[i] = 0;
            inF32[plane + i] = 0;
            inF32[2 * plane + i] = 0;
          } else {
            inF32[i] = rgba[si] / 255;
            inF32[plane + i] = rgba[si + 1] / 255;
            inF32[2 * plane + i] = rgba[si + 2] / 255;
          }
          inF32[3 * plane + i] = m;
        }
        tImg = isFp16(sess, inName)
          ? new ort.Tensor('float16', _f32ToF16Arr(inF32), [1, 4, sz, sz])
          : new ort.Tensor('float32', inF32, [1, 4, sz, sz]);
        feeds = { [inName]: tImg };
      } else {
        // Dual-input model (image [1, 3, sz, sz] + mask [1, 1, sz, sz])
        const imgName = names.find(k => /img|image/i.test(k)) || names[0] || 'image';
        const maskName = names.find(k => /mask/i.test(k)) || names[1] || 'mask';
        const imgF32 = new Float32Array(3 * plane);
        const maskF32 = new Float32Array(plane);
        for (let i = 0; i < plane; i++) {
          const m = mask[i] > 127 ? 1 : 0;
          maskF32[i] = m;
          const si = i * 4;
          if (m) {
            imgF32[i] = 0;
            imgF32[plane + i] = 0;
            imgF32[2 * plane + i] = 0;
          } else {
            imgF32[i] = rgba[si] / 255;
            imgF32[plane + i] = rgba[si + 1] / 255;
            imgF32[2 * plane + i] = rgba[si + 2] / 255;
          }
        }
        tImg = isFp16(sess, imgName)
          ? new ort.Tensor('float16', _f32ToF16Arr(imgF32), [1, 3, sz, sz])
          : new ort.Tensor('float32', imgF32, [1, 3, sz, sz]);
        tMask = isFp16(sess, maskName)
          ? new ort.Tensor('float16', _f32ToF16Arr(maskF32), [1, 1, sz, sz])
          : new ort.Tensor('float32', maskF32, [1, 1, sz, sz]);
        feeds = { [imgName]: tImg, [maskName]: tMask };
      }
      return { feeds, outName, tImg, tMask };
    };

    const runOnce = async (sess) => {
      const built = buildFeeds(sess);
      imgTensor = built.tImg;
      maskTensor = built.tMask;
      const om = await sess.run(built.feeds);
      const outTensor = om[built.outName] || om[Object.keys(om)[0]];
      const oData = (typeof outTensor?.getData === 'function') ? await outTensor.getData() : outTensor?.data;
      return { om, outTensor, oData };
    };

    self.postMessage({ type: 'progress', jobId, stage: 'infer', done: 0, total: 1, pct: 35, provider });
    let outTensor = null, oData = null;
    try {
      const r1 = await runOnce(session);
      outMap = r1.om; outTensor = r1.outTensor; oData = r1.oData;
    } catch (runErr) {
      if (provider === 'webgpu' && !forceProvider) {
        self.postMessage({ type: 'log', level: 'warn', msg: 'LaMa WebGPU 오류 감지 → WASM 폴백 전환: ' + (runErr?.message || String(runErr)) });
        try { imgTensor?.dispose?.(); } catch {}
        try { maskTensor?.dispose?.(); } catch {}
        imgTensor = null; maskTensor = null;
        if (outMap) {
          try { for (const k of Object.keys(outMap)) outMap[k]?.dispose?.(); } catch {}
          outMap = null;
        }
        rec = await ensureSession(modelKey || 'lama-inpaint', modelUrl, baseHref, 'wasm', jobId, null, true);
        session = rec.session;
        provider = rec.provider;
        currentProvider = provider;
        self.postMessage({ type: 'progress', jobId, stage: 'infer', done: 0, total: 1, pct: 45, provider });
        const r2 = await runOnce(session);
        outMap = r2.om; outTensor = r2.outTensor; oData = r2.oData;
      } else {
        throw runErr;
      }
    }

    if (!oData || oData.length < 3 * plane) {
      throw new Error('인페인팅 출력 텐서 형식이 올바르지 않습니다.');
    }

    const outType = String(outTensor?.type || '').toLowerCase();
    const outIsU16Fp16 = (outType.includes('float16') || outType === 'fp16') && (oData instanceof Uint16Array);
    const readOut = outIsU16Fp16 ? (idx) => _f16ToF32(oData[idx]) : (idx) => Number(oData[idx]);

    let maxVal = 0;
    const step = Math.max(1, Math.floor(plane / 512));
    for (let i = 0; i < plane; i += step) {
      const v = readOut(i);
      if (Number.isFinite(v) && v > maxVal) maxVal = v;
    }
    const scaleOut = maxVal > 2.0 ? 1 : 255;
    const outRGBA = new Uint8ClampedArray(plane * 4);
    for (let i = 0; i < plane; i++) {
      const di = i * 4;
      const r = readOut(i) * scaleOut;
      const g = readOut(plane + i) * scaleOut;
      const b = readOut(2 * plane + i) * scaleOut;
      outRGBA[di] = Number.isFinite(r) ? clamp(Math.round(r), 0, 255) : rgba[di];
      outRGBA[di + 1] = Number.isFinite(g) ? clamp(Math.round(g), 0, 255) : rgba[di + 1];
      outRGBA[di + 2] = Number.isFinite(b) ? clamp(Math.round(b), 0, 255) : rgba[di + 2];
      outRGBA[di + 3] = 255;
    }
    const ms = +(performance.now() - t0).toFixed(1);
    self.postMessage(
      { type: 'done', jobId, outW: sz, outH: sz, outRGBA: outRGBA.buffer, provider, ms },
      [outRGBA.buffer]
    );
  } catch (err) {
    if (isCancelError(err, jobId)) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    err.awStage = currentStage;
    err.awModelKey = modelKey || 'lama-inpaint';
    err.awProvider = currentProvider;
    throw err;
  } finally {
    try { imgTensor?.dispose?.(); } catch {}
    try { maskTensor?.dispose?.(); } catch {}
    if (outMap) {
      try { for (const k of Object.keys(outMap)) outMap[k]?.dispose?.(); } catch {}
    }
    cleanupJobAbort(jobId);
    _activeJobs = Math.max(0, _activeJobs - 1);
    scheduleIdleRelease();
  }
}

async function fetchPolicyModelBytes(absUrl, opts = {}) {
  const r = await fetchCachedBytes(absUrl, null, {
    minBytes: 256,
    jobId: opts.jobId || 0,
    bypassCache: !!opts.forceRetry,
    isRetry: !!opts.forceRetry,
    allowRetry: !opts.forceRetry
  });
  return r;
}

async function ensurePolicySession(modelKey, absUrl, baseHref, jobId = 0) {
  const existing = _policySessions.get(modelKey);
  if (existing && existing.url === absUrl) {
    existing.lastUsed = Date.now();
    return existing;
  }
  if (existing) {
    _policySessions.delete(modelKey);
    try { await existing.session?.release?.(); } catch {}
  }

  const ort = await loadOrt(baseHref);
  const tryCreatePolicy = async (buf) => {
    let sess = null;
    let lastErr = null;
    try {
      sess = await ort.InferenceSession.create(buf, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all'
      });
    } catch (e) {
      lastErr = e;
      if ((self.ort?.env?.wasm?.numThreads || 1) > 1) {
        try {
          _wasmThreads = 1;
          self.ort.env.wasm.numThreads = 1;
          sess = await ort.InferenceSession.create(buf, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all'
          });
        } catch (e1) {
          lastErr = e1;
        }
      }
    }
    return { sess, lastErr };
  };

  let fetched = await fetchPolicyModelBytes(absUrl, { jobId, forceRetry: false });
  let created = await tryCreatePolicy(fetched.bytes);

  if (!created.sess && !fetched.didRetry) {
    await evictModelCache(absUrl);
    const retryUrl = buildRetryUrl(stripRetryParam(absUrl));
    notifyWorkerSelfHeal(jobId, stripRetryParam(absUrl), retryUrl, created.lastErr?.message || 'policy_session_failed');
    try {
      fetched = await fetchPolicyModelBytes(absUrl, { jobId, forceRetry: true });
      created = await tryCreatePolicy(fetched.bytes);
    } catch (healErr) {
      created.lastErr = healErr;
    }
    if (!created.sess) {
      await evictModelCache(absUrl);
    }
  }

  if (!created.sess) {
    throw created.lastErr || new Error('[정책 모델] WASM 세션 초기화 실패');
  }
  const rec = { session: created.sess, url: absUrl, provider: 'wasm', lastUsed: Date.now() };
  _policySessions.set(modelKey, rec);
  return rec;
}

async function runVectorInference(msg) {
  const { jobId, modelKey, modelUrl, baseHref, inputName, inputShape, inputData, outputName } = msg;
  const t0 = performance.now();
  let inTensor = null;
  let outMap = null;
  try {
    if (!inputData || !Array.isArray(inputShape) || !inputShape.length) {
      throw new Error('잘못된 벡터 입력 형식');
    }
    const f32 = inputData instanceof Float32Array ? inputData : new Float32Array(inputData);
    let expectedLen = 1;
    for (let i = 0; i < inputShape.length; i++) expectedLen *= inputShape[i];
    if (f32.length !== expectedLen) {
      throw new Error('입력 벡터 길이 불일치: ' + f32.length + ' != ' + expectedLen);
    }

    const rec = await ensurePolicySession(modelKey || 'policy-model', modelUrl, baseHref, jobId);
    const session = rec.session;
    const ort = _ort;
    const inNames = Array.isArray(session.inputNames) ? session.inputNames : [];
    const outNames = Array.isArray(session.outputNames) ? session.outputNames : [];
    const resolvedIn = (inputName && inNames.includes(inputName)) ? inputName : (inNames[0] || inputName || 'input');
    const resolvedOut = (outputName && outNames.includes(outputName)) ? outputName : (outNames[0] || outputName);

    inTensor = new ort.Tensor('float32', f32, inputShape);
    outMap = await session.run({ [resolvedIn]: inTensor });
    const outTensor = (resolvedOut && outMap[resolvedOut]) || outMap[Object.keys(outMap)[0]];
    const rawOut = (typeof outTensor?.getData === 'function') ? await outTensor.getData() : outTensor?.data;
    if (!rawOut || !rawOut.length) {
      throw new Error('정책 모델 출력 텐서가 비어 있습니다.');
    }
    const outF32 = new Float32Array(rawOut.length);
    for (let i = 0; i < rawOut.length; i++) outF32[i] = Number(rawOut[i]);
    const ms = +(performance.now() - t0).toFixed(2);
    self.postMessage(
      { type: 'done', jobId, output: outF32.buffer, outputName: resolvedOut || '', provider: 'wasm', ms },
      [outF32.buffer]
    );
  } catch (err) {
    if (isCancelError(err, jobId)) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    err.awStage = 'vector';
    err.awModelKey = modelKey || 'policy-model';
    err.awProvider = 'wasm';
    throw err;
  } finally {
    try { inTensor?.dispose?.(); } catch {}
    if (outMap) {
      try { for (const k of Object.keys(outMap)) outMap[k]?.dispose?.(); } catch {}
    }
    cleanupJobAbort(jobId);
  }
}

async function runSegFormerInference(msg) {
  const {
    jobId, modelUrl, baseHref, size, rgba,
    forceProvider, preferWasm, wasmThreads, idleReleaseMs, maxSessions
  } = msg;
  const sz = size || 512;
  const plane = sz * sz;
  if (maxSessions) _maxSessions = Math.max(1, maxSessions);
  if (wasmThreads) { _wasmThreads = Math.max(1, Math.min(4, wasmThreads)); applyWasmThreadLimit(); }
  if (typeof idleReleaseMs === 'number' && idleReleaseMs > 0) _idleReleaseMs = idleReleaseMs;

  clearIdleTimer();
  _activeJobs++;
  const t0 = performance.now();
  let currentStage = 'session_init';
  let currentProvider = '';
  let tIn = null, outMap = null;
  try {
    const segProvider = forceProvider || 'wasm';
    let rec = await ensureSession('segformer-19', modelUrl, baseHref, segProvider, jobId, null, true);
    if (isJobCancelled(jobId)) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    let { session, provider } = rec;
    currentProvider = provider;
    currentStage = 'segformer_infer';
    const ort = _ort;

    const d = new Uint8ClampedArray(rgba);
    const inp = new Float32Array(3 * plane);
    const m0 = 0.485, m1 = 0.456, m2 = 0.406, s0 = 0.229, s1 = 0.224, s2 = 0.225;
    for (let i = 0, z = 0; i < plane; i++, z += 4) {
      inp[i] = (d[z] / 255 - m0) / s0;
      inp[plane + i] = (d[z + 1] / 255 - m1) / s1;
      inp[2 * plane + i] = (d[z + 2] / 255 - m2) / s2;
    }
    const runOnce = async (sess) => {
      const inName = sess.inputNames?.[0] || 'pixel_values';
      const outName = sess.outputNames?.[0] || 'logits';
      tIn = new ort.Tensor('float32', inp, [1, 3, sz, sz]);
      const om = await sess.run({ [inName]: tIn });
      const outT = om[outName] || Object.values(om)[0];
      const data = typeof outT?.getData === 'function' ? await outT.getData() : outT?.data;
      return { om, outT, data };
    };

    let outT = null, data = null;
    try {
      const r1 = await runOnce(session);
      outMap = r1.om; outT = r1.outT; data = r1.data;
    } catch (runErr) {
      if (isCancelError(runErr, jobId)) throw createCancelledError();
      if (provider === 'webgpu' && !forceProvider) {
        self.postMessage({ type: 'log', level: 'warn', msg: 'SegFormer WebGPU 오류 → WASM 폴백: ' + (runErr?.message || String(runErr)) });
        try { tIn?.dispose?.(); } catch {}
        tIn = null;
        if (outMap) { try { for (const t of Object.values(outMap)) t?.dispose?.(); } catch {} outMap = null; }
        rec = await ensureSession('segformer-19', modelUrl, baseHref, 'wasm', jobId, null, true);
        session = rec.session; provider = rec.provider; currentProvider = provider;
        const r2 = await runOnce(session);
        outMap = r2.om; outT = r2.outT; data = r2.data;
      } else {
        throw runErr;
      }
    }

    const C = 19;
    const dims = outT?.dims;
    if (dims?.length !== 4 || dims[0] !== 1 || dims[1] !== C || !(dims[2] > 0 && dims[3] > 0)) {
      throw new Error('마스크 출력은 [1,19,H,W]가 필요합니다.');
    }
    const oh = dims[2], ow = dims[3], olen = ow * oh;
    if (!data || data.length !== C * olen) throw new Error('마스크 출력 길이 오류');
    const bg = new Float32Array(olen), hair = new Float32Array(olen), skin = new Float32Array(olen), clothes = new Float32Array(olen);
    const glasses = new Float32Array(olen), eyes = new Float32Array(olen), eyebrows = new Float32Array(olen), lips = new Float32Array(olen);
    let skinHits = 0, faceSkinHits = 0, neckHits = 0, noseHits = 0, eyeHits = 0, browHits = 0, lipHits = 0;
    for (let i = 0; i < olen; i++) {
      let bestC = 0, bestV = -1e9;
      for (let k = 0; k < C; k++) {
        const v = Number(data[k * olen + i]);
        if (!Number.isFinite(v)) throw new Error('마스크 값 오류(NaN/Inf)');
        if (v > bestV) { bestV = v; bestC = k; }
      }
      if (bestC === 0) bg[i] = 1;
      else if (bestC === 13) hair[i] = 1;
      else if (bestC === 1) { skin[i] = 1; skinHits++; faceSkinHits++; }
      else if (bestC === 2) { skin[i] = 1; skinHits++; faceSkinHits++; noseHits++; }
      else if (bestC === 8 || bestC === 9) { skin[i] = 1; skinHits++; }
      else if (bestC === 17) { skin[i] = 1; skinHits++; neckHits++; }
      else if (bestC === 14 || bestC === 18) clothes[i] = 1;
      else if (bestC === 3) glasses[i] = 1;
      else if (bestC === 4 || bestC === 5) { eyes[i] = 1; eyeHits++; }
      else if (bestC === 6 || bestC === 7) { eyebrows[i] = 1; browHits++; }
      else if (bestC === 10 || bestC === 11 || bestC === 12) { lips[i] = 1; lipHits++; }
    }
    const corePartHits = noseHits + eyeHits + browHits + lipHits;
    const eyeLipHits = eyeHits + lipHits;
    const ms = +(performance.now() - t0).toFixed(1);
    self.postMessage(
      {
        type: 'done', jobId, w: ow, h: oh,
        bg: bg.buffer, hair: hair.buffer, skin: skin.buffer, clothes: clothes.buffer,
        glasses: glasses.buffer, eyes: eyes.buffer, eyebrows: eyebrows.buffer, lips: lips.buffer,
        skinHits, faceSkinHits, neckHits, noseHits, eyeHits, browHits, lipHits, corePartHits, eyeLipHits,
        provider, ms
      },
      [bg.buffer, hair.buffer, skin.buffer, clothes.buffer, glasses.buffer, eyes.buffer, eyebrows.buffer, lips.buffer]
    );
  } catch (err) {
    if (isCancelError(err, jobId)) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    err.awStage = currentStage;
    err.awModelKey = 'segformer-19';
    err.awProvider = currentProvider;
    throw err;
  } finally {
    try { tIn?.dispose?.(); } catch {}
    if (outMap) { try { for (const t of Object.values(outMap)) t?.dispose?.(); } catch {} }
    cleanupJobAbort(jobId);
    _activeJobs = Math.max(0, _activeJobs - 1);
    scheduleIdleRelease();
  }
}

async function runMattingInference(msg) {
  const {
    jobId, modelUrl, baseHref, size, rgba,
    forceProvider, preferWasm, wasmThreads, idleReleaseMs, maxSessions
  } = msg;
  const sz = size || 512;
  const plane = sz * sz;
  if (maxSessions) _maxSessions = Math.max(1, maxSessions);
  if (wasmThreads) { _wasmThreads = Math.max(1, Math.min(4, wasmThreads)); applyWasmThreadLimit(); }
  if (typeof idleReleaseMs === 'number' && idleReleaseMs > 0) _idleReleaseMs = idleReleaseMs;

  clearIdleTimer();
  _activeJobs++;
  const t0 = performance.now();
  let currentStage = 'session_init';
  let currentProvider = '';
  let tIn = null, outMap = null;
  try {
    let rec = await ensureSession('modnet-fp16', modelUrl, baseHref, forceProvider || null, jobId, null, !!preferWasm);
    if (isJobCancelled(jobId)) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    let { session, provider } = rec;
    currentProvider = provider;
    currentStage = 'matting_infer';
    const ort = _ort;

    const id = new Uint8ClampedArray(rgba);
    const inp = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      const k = i * 4;
      inp[i] = (id[k] / 255 - 0.5) / 0.5;
      inp[plane + i] = (id[k + 1] / 255 - 0.5) / 0.5;
      inp[2 * plane + i] = (id[k + 2] / 255 - 0.5) / 0.5;
    }
    const runOnce = async (sess) => {
      const inName = sess.inputNames?.[0] || 'input';
      const outName = sess.outputNames?.[0] || 'output';
      tIn = new ort.Tensor('float32', inp, [1, 3, sz, sz]);
      const om = await sess.run({ [inName]: tIn });
      const outT = om[outName] || Object.values(om)[0];
      const data = typeof outT?.getData === 'function' ? await outT.getData() : outT?.data;
      return { om, data };
    };

    let data = null;
    try {
      const r1 = await runOnce(session);
      outMap = r1.om; data = r1.data;
    } catch (runErr) {
      if (isCancelError(runErr, jobId)) throw createCancelledError();
      if (provider === 'webgpu' && !forceProvider) {
        self.postMessage({ type: 'log', level: 'warn', msg: 'MODNet WebGPU 오류 → WASM 폴백: ' + (runErr?.message || String(runErr)) });
        try { tIn?.dispose?.(); } catch {}
        tIn = null;
        if (outMap) { try { for (const t of Object.values(outMap)) t?.dispose?.(); } catch {} outMap = null; }
        rec = await ensureSession('modnet-fp16', modelUrl, baseHref, 'wasm', jobId, null, true);
        session = rec.session; provider = rec.provider; currentProvider = provider;
        const r2 = await runOnce(session);
        outMap = r2.om; data = r2.data;
      } else {
        throw runErr;
      }
    }

    if (!data || data.length < plane) throw new Error('MODNet 출력 텐서 오류');
    const alpha = new Float32Array(plane);
    for (let i = 0; i < plane; i++) {
      const v = Number(data[i]);
      alpha[i] = Number.isFinite(v) ? clamp(v, 0, 1) : 0;
    }
    const ms = +(performance.now() - t0).toFixed(1);
    self.postMessage(
      { type: 'done', jobId, size: sz, alpha: alpha.buffer, provider, ms },
      [alpha.buffer]
    );
  } catch (err) {
    if (isCancelError(err, jobId)) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    err.awStage = currentStage;
    err.awModelKey = 'modnet-fp16';
    err.awProvider = currentProvider;
    throw err;
  } finally {
    try { tIn?.dispose?.(); } catch {}
    if (outMap) { try { for (const t of Object.values(outMap)) t?.dispose?.(); } catch {} }
    cleanupJobAbort(jobId);
    _activeJobs = Math.max(0, _activeJobs - 1);
    scheduleIdleRelease();
  }
}

self.onmessage = async function (ev) {
  const msg = ev.data || {};
  if (msg.type === 'cancel') {
    _cancelledTokens.add(msg.jobId);
    const ac = _jobAbortControllers.get(msg.jobId);
    if (ac) {
      try { ac.abort(); } catch {}
      _jobAbortControllers.delete(msg.jobId);
    }
    return;
  }
  if (msg.type === 'configure') {
    if (msg.maxSessions > 0) _maxSessions = Math.max(1, msg.maxSessions);
    if (msg.wasmThreads > 0) { _wasmThreads = Math.max(1, Math.min(4, msg.wasmThreads)); applyWasmThreadLimit(); }
    if (msg.idleReleaseMs > 0) _idleReleaseMs = msg.idleReleaseMs;
    scheduleIdleRelease();
    self.postMessage({ type: 'configured', jobId: msg.jobId, maxSessions: _maxSessions, wasmThreads: _wasmThreads, idleReleaseMs: _idleReleaseMs });
    return;
  }
  if (msg.type === 'stats') {
    self.postMessage({
      type: 'stats',
      jobId: msg.jobId,
      activeSessions: _sessions.size,
      maxSessions: _maxSessions,
      wasmThreads: _wasmThreads,
      idleReleaseMs: _idleReleaseMs,
      sessions: Array.from(_sessions.keys()),
      policySessions: Array.from(_policySessions.keys())
    });
    return;
  }
  if (msg.type === 'release') {
    clearIdleTimer();
    for (const [k, rec] of _sessions.entries()) {
      if (!msg.modelKey || k === msg.modelKey) {
        _sessions.delete(k);
        try { await rec.session?.release?.(); } catch {}
      }
    }
    for (const [k, rec] of _policySessions.entries()) {
      if (!msg.modelKey || k === msg.modelKey) {
        _policySessions.delete(k);
        try { await rec.session?.release?.(); } catch {}
      }
    }
    self.postMessage({ type: 'released', jobId: msg.jobId });
    return;
  }
  if (msg.type === 'runVector') {
    try {
      await runVectorInference(msg);
    } catch (err) {
      if (isCancelError(err, msg.jobId)) {
        self.postMessage({ type: 'cancelled', jobId: msg.jobId });
        return;
      }
      self.postMessage({
        type: 'error',
        jobId: msg.jobId,
        error: err?.message || String(err),
        stage: err?.awStage || 'vector',
        modelKey: err?.awModelKey || msg.modelKey || 'policy-model',
        provider: err?.awProvider || 'wasm'
      });
    }
    return;
  }
  if (msg.type === 'inpaint') {
    try {
      await runInpaintInference(msg);
    } catch (err) {
      if (isCancelError(err, msg.jobId)) {
        self.postMessage({ type: 'cancelled', jobId: msg.jobId });
        return;
      }
      self.postMessage({
        type: 'error',
        jobId: msg.jobId,
        error: err?.message || String(err),
        stage: err?.awStage || 'inpaint',
        modelKey: err?.awModelKey || msg.modelKey || 'lama-inpaint',
        provider: err?.awProvider || ''
      });
    }
    return;
  }
  if (msg.type === 'segformer') {
    try {
      await runSegFormerInference(msg);
    } catch (err) {
      if (isCancelError(err, msg.jobId)) {
        self.postMessage({ type: 'cancelled', jobId: msg.jobId });
        return;
      }
      self.postMessage({
        type: 'error',
        jobId: msg.jobId,
        error: err?.message || String(err),
        stage: err?.awStage || 'segformer',
        modelKey: 'segformer-19',
        provider: err?.awProvider || ''
      });
    }
    return;
  }
  if (msg.type === 'matting') {
    try {
      await runMattingInference(msg);
    } catch (err) {
      if (isCancelError(err, msg.jobId)) {
        self.postMessage({ type: 'cancelled', jobId: msg.jobId });
        return;
      }
      self.postMessage({
        type: 'error',
        jobId: msg.jobId,
        error: err?.message || String(err),
        stage: err?.awStage || 'matting',
        modelKey: 'modnet-fp16',
        provider: err?.awProvider || ''
      });
    }
    return;
  }
  if (msg.type === 'run') {
    try {
      await runTiledInference(msg);
    } catch (err) {
      if (isCancelError(err, msg.jobId)) {
        self.postMessage({ type: 'cancelled', jobId: msg.jobId });
        return;
      }
      self.postMessage({
        type: 'error',
        jobId: msg.jobId,
        error: err?.message || String(err),
        stage: err?.awStage || 'worker',
        modelKey: err?.awModelKey || msg.modelKey || '',
        provider: err?.awProvider || ''
      });
    }
  }
};
