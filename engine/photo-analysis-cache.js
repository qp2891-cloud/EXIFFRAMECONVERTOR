/* Aperture World Portrait HD — Shared Photo Analysis Cache (Phase A)
 *
 * Eliminates duplicate MediaPipe 478-pt Face Landmark, Multi-Class Selfie Segmenter (11/19 masks),
 * and MODNet person-alpha matting runs across features on the same photo.
 *
 * Features:
 *  - Per-photo cache keyed by photo.id
 *  - In-flight Promise coalescing (concurrent callers await the single running inference)
 *  - Explicit invalidation & bounded stats for regression testing
 *
 * Exposes globalThis.AWEngine.PhotoAnalysisCache
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const _store = new Map(); // pid -> { lm, mc, alpha, inFlight: { lm, mc, alpha } }
  const _stats = {
    lmCompute: 0, lmHit: 0, lmCoalesced: 0,
    mcCompute: 0, mcHit: 0, mcCoalesced: 0,
    alphaCompute: 0, alphaHit: 0, alphaCoalesced: 0
  };

  function _entry(pid) {
    let e = _store.get(pid);
    if (!e) {
      e = { lm: null, mc: null, alpha: null, inFlight: { lm: null, mc: null, alpha: null } };
      _store.set(pid, e);
    }
    return e;
  }

  async function _getOrCompute(pid, kind, hasExistingFn, getExistingFn, computeFn, setExistingFn) {
    if (pid == null) return await computeFn();
    const e = _entry(pid);
    if (hasExistingFn && hasExistingFn()) {
      _stats[kind + 'Hit']++;
      const v = getExistingFn();
      e[kind] = v;
      return v;
    }
    if (e[kind] != null) {
      _stats[kind + 'Hit']++;
      if (setExistingFn) setExistingFn(e[kind]);
      return e[kind];
    }
    if (e.inFlight[kind]) {
      _stats[kind + 'Coalesced']++;
      return await e.inFlight[kind];
    }
    _stats[kind + 'Compute']++;
    const prom = Promise.resolve()
      .then(() => computeFn())
      .then(res => {
        if (res != null) {
          e[kind] = res;
          if (setExistingFn) setExistingFn(res);
        }
        return res;
      })
      .finally(() => {
        e.inFlight[kind] = null;
      });
    e.inFlight[kind] = prom;
    return await prom;
  }

  function normalizeFaceList(raw) {
    if (!Array.isArray(raw) || !raw.length) return null;
    if (Array.isArray(raw[0])) {
      const list = raw
        .filter(f => Array.isArray(f) && f.length > 0 && typeof f[0]?.x === 'number' && typeof f[0]?.y === 'number')
        .slice(0, 24);
      return list.length ? list : null;
    }
    if (typeof raw[0]?.x === 'number' && typeof raw[0]?.y === 'number') {
      return [raw];
    }
    return null;
  }

  async function getLandmarks(p, computeFn) {
    return _getOrCompute(
      p?.id,
      'lm',
      () => !!(p && (normalizeFaceList(p.cmLms) || normalizeFaceList(p.cmLm))),
      () => {
        const norm = normalizeFaceList(p?.cmLms) || normalizeFaceList(p?.cmLm);
        if (p && norm) {
          p.cmLms = norm;
          p.cmLm = norm[0];
        }
        return norm;
      },
      async () => normalizeFaceList(await computeFn()),
      res => {
        const norm = normalizeFaceList(res);
        if (p && norm) {
          const cur = normalizeFaceList(p.cmLms);
          if (cur && cur.length > norm.length) {
            p.cmLms = cur;
            p.cmLm = cur[0];
          } else {
            p.cmLms = norm;
            p.cmLm = norm[0];
          }
        }
      }
    );
  }

  async function getMultiClass(p, computeFn) {
    return _getOrCompute(
      p?.id,
      'mc',
      () => !!(p && p.cmMc && p.cmMc.w),
      () => p.cmMc,
      computeFn,
      res => { if (p && !p.cmMc && res && res.w) p.cmMc = res; }
    );
  }

  async function getPersonAlpha(p, computeFn) {
    return _getOrCompute(
      p?.id,
      'alpha',
      () => !!(p && p.segMask && p.segMask.canvas),
      () => p.segMask,
      computeFn,
      res => { if (p && !p.segMask && res && res.canvas) p.segMask = res; }
    );
  }

  function invalidate(pid, kind) {
    if (pid == null) return;
    const e = _store.get(pid);
    if (!e) return;
    if (!kind) {
      _store.delete(pid);
    } else {
      e[kind] = null;
    }
  }

  function prune(validIds) {
    const set = validIds instanceof Set ? validIds : new Set(validIds || []);
    for (const pid of _store.keys()) {
      if (!set.has(pid)) _store.delete(pid);
    }
  }

  function clear() {
    _store.clear();
  }

  function stats() {
    return Object.assign({ cachedPhotos: _store.size }, _stats);
  }

  AW.PhotoAnalysisCache = {
    normalizeFaceList,
    getLandmarks,
    getMultiClass,
    getPersonAlpha,
    invalidate,
    prune,
    clear,
    stats
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.PhotoAnalysisCache;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
