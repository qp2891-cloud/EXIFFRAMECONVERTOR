/* Aperture World Portrait HD — Off-Main-Thread Portrait Fusion Worker (Phase A)
 *
 * Runs heavy prepareFaceCache (IOD realignment + DoG multi-scale decomposition +
 * 8-region masks + blur/glasses detection) off the main thread with Transferable ArrayBuffers.
 * Zero DOM dependencies.
 */
'use strict';

importScripts('./portrait-hd-fusion.js');

const _caches = new Map(); // cacheId -> prepared cache

const STATIC_MASK_KEYS = ['mIris', 'mPupilCore', 'mLash', 'mBrow', 'mLips', 'mBeard', 'mHair', 'mSkin', 'oval'];

function _cloneWithoutStaticMasks(cc) {
  if (!cc) return cc;
  const clone = Object.assign({}, cc);
  for (const k of STATIC_MASK_KEYS) clone[k] = null;
  return clone;
}

function _collectTransferables(cc) {
  const list = [];
  if (!cc) return list;
  const seen = new Set();
  const pushBuf = arr => {
    if (arr && arr.buffer instanceof ArrayBuffer && !seen.has(arr.buffer)) {
      seen.add(arr.buffer);
      list.push(arr.buffer);
    }
  };
  for (const k of ['bY', 'bCb', 'bCr', 'bS1', 'bS2', 'gS2', 'bHi', 'gHi', 'bMid', 'gMid',
    'dCbQ', 'dCrQ', 'dCbClamped', 'dCrClamped', 'mCatch', 'mGlasses', 'bGrad', 'gGrad', 'outBuf']) {
    pushBuf(cc[k]);
  }
  return list;
}

self.onmessage = function (e) {
  const msg = e.data || {};
  const { id, type } = msg;
  const PHF = self.AWEngine && self.AWEngine.PortraitHdFusion;
  if (!PHF) {
    self.postMessage({ id, ok: false, error: 'PortraitHdFusion not loaded in worker' });
    return;
  }
  try {
    if (type === 'prepare') {
      const base = new Uint8ClampedArray(msg.baseBuf);
      const gen = new Uint8ClampedArray(msg.genBuf);
      const cache = PHF.prepareFaceCache(base, gen, msg.size || 512, msg.kps5Orig || null, msg.previewSize || 256);
      // Optionally transfer quantized buffers straight back to main thread so fast-drag stays synchronous!
      if (msg.returnBuffers) {
        const xfer = [];
        const fullClone = _cloneWithoutStaticMasks(cache.full);
        const prevClone = cache.preview !== cache.full ? _cloneWithoutStaticMasks(cache.preview) : fullClone;
        const fullX = _collectTransferables(fullClone);
        const prevX = prevClone !== fullClone ? _collectTransferables(prevClone) : [];
        for (const b of fullX) if (xfer.indexOf(b) === -1) xfer.push(b);
        for (const b of prevX) if (xfer.indexOf(b) === -1) xfer.push(b);
        let staticMasks = null;
        if (Array.isArray(msg.needStaticSizes) && msg.needStaticSizes.length) {
          staticMasks = {};
          const bySize = {};
          if (cache.full) bySize[cache.full.size] = cache.full;
          if (cache.preview && cache.preview !== cache.full) bySize[cache.preview.size] = cache.preview;
          for (const rawSz of msg.needStaticSizes) {
            const sz = rawSz | 0;
            if (sz <= 0 || staticMasks[sz] || !bySize[sz]) continue;
            const src = bySize[sz];
            const entry = {};
            for (const k of STATIC_MASK_KEYS) {
              const copy = src[k].slice(); // keep worker's _staticMaskCache intact!
              entry[k] = copy;
              xfer.push(copy.buffer);
            }
            staticMasks[sz] = entry;
          }
        }
        const outCache = {
          full: fullClone,
          preview: prevClone,
          size: cache.size,
          previewSize: cache.previewSize,
          yawRatio: cache.yawRatio,
          realignMeta: cache.realignMeta
        };
        self.postMessage({ id, ok: true, cache: outCache, staticMasks }, xfer);
      } else {
        const cid = msg.cacheId || id;
        _caches.set(cid, cache);
        self.postMessage({
          id,
          ok: true,
          cacheId: cid,
          size: cache.size,
          previewSize: cache.previewSize,
          yawRatio: cache.yawRatio,
          realignMeta: cache.realignMeta,
          motionBlurWarn: !!(cache.full && cache.full.motionBlurWarn),
          glassesDetected: !!(cache.full && cache.full.glassesDetected)
        });
      }
      return;
    }
    if (type === 'fuse') {
      const cache = _caches.get(msg.cacheId);
      if (!cache) {
        self.postMessage({ id, ok: false, error: 'cacheId not found: ' + msg.cacheId });
        return;
      }
      const res = PHF.fuseFromCache(cache, msg.profileKey, msg.overrides, !!msg.usePreview);
      const copy = new Uint8ClampedArray(res.rgba);
      self.postMessage({ id, ok: true, rgbaBuf: copy.buffer, size: res.size, meta: res.meta }, [copy.buffer]);
      return;
    }
    if (type === 'dispose') {
      const cache = _caches.get(msg.cacheId);
      if (cache) {
        PHF.disposeFaceCache(cache);
        _caches.delete(msg.cacheId);
      }
      self.postMessage({ id, ok: true });
      return;
    }
    self.postMessage({ id, ok: false, error: 'Unknown worker op: ' + type });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
