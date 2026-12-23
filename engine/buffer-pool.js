/* Aperture World Portrait HD — Zero-Allocation Buffer & Canvas Pool (Phase A)
 *
 * Reuses temporary scratch <canvas> and TypedArray buffers across renders and slider drags
 * to eliminate GC stalls and repeated backing-store allocations.
 *
 * Caps:
 *  - CanvasPool:     max 4 canvases per dimension bucket, 64 MB total estimated RGBA bytes
 *  - TypedArrayPool: max 4 arrays per (ctor, length) bucket, 48 MB total bytes
 *
 * Exposes globalThis.AWEngine.BufferPool
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const MAX_CANVAS_PER_BUCKET = 4;
  const MAX_CANVAS_BYTES = 64 * 1024 * 1024;
  const MAX_TYPED_PER_BUCKET = 4;
  const MAX_TYPED_BYTES = 48 * 1024 * 1024;

  const _canvasBuckets = new Map(); // "WxH" -> HTMLCanvasElement[]
  const _typedBuckets = new Map();  // "Type:Len" -> TypedArray[]
  let _canvasBytes = 0;
  let _typedBytes = 0;

  let _dragTracking = false;
  const _stats = {
    canvasHits: 0,
    canvasMisses: 0,
    canvasReturned: 0,
    canvasEvicted: 0,
    typedHits: 0,
    typedMisses: 0,
    typedReturned: 0,
    typedEvicted: 0,
    dragCanvasAllocs: 0,
    dragTypedAllocs: 0,
    lastDragCanvasAllocs: 0,
    lastDragTypedAllocs: 0
  };

  function _canvasSizeBytes(w, h) {
    return Math.max(1, w) * Math.max(1, h) * 4;
  }

  function _makeCanvas(w, h) {
    if (typeof document !== 'undefined' && document.createElement) {
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      return c;
    }
    if (typeof OffscreenCanvas !== 'undefined') {
      return new OffscreenCanvas(w, h);
    }
    return { width: w, height: h, getContext: () => null };
  }

  function _evictCanvasIfNeeded(incomingBytes) {
    while (_canvasBytes + incomingBytes > MAX_CANVAS_BYTES && _canvasBuckets.size > 0) {
      let evicted = false;
      for (const [key, list] of _canvasBuckets) {
        if (!list.length) {
          _canvasBuckets.delete(key);
          continue;
        }
        const c = list.pop();
        const bytes = _canvasSizeBytes(c.width, c.height);
        _canvasBytes = Math.max(0, _canvasBytes - bytes);
        try { c.width = c.height = 1; } catch {}
        _stats.canvasEvicted++;
        if (!list.length) _canvasBuckets.delete(key);
        evicted = true;
        break;
      }
      if (!evicted) break;
    }
  }

  function _evictTypedIfNeeded(incomingBytes) {
    while (_typedBytes + incomingBytes > MAX_TYPED_BYTES && _typedBuckets.size > 0) {
      let evicted = false;
      for (const [key, list] of _typedBuckets) {
        if (!list.length) {
          _typedBuckets.delete(key);
          continue;
        }
        const arr = list.pop();
        _typedBytes = Math.max(0, _typedBytes - arr.byteLength);
        _stats.typedEvicted++;
        if (!list.length) _typedBuckets.delete(key);
        evicted = true;
        break;
      }
      if (!evicted) break;
    }
  }

  function acquireCanvas(w, h) {
    const iw = Math.max(1, Math.round(w));
    const ih = Math.max(1, Math.round(h));
    const key = iw + 'x' + ih;
    const list = _canvasBuckets.get(key);
    if (list && list.length) {
      const c = list.pop();
      _canvasBytes = Math.max(0, _canvasBytes - _canvasSizeBytes(iw, ih));
      _stats.canvasHits++;
      if (!list.length) _canvasBuckets.delete(key);
      return c;
    }
    _stats.canvasMisses++;
    if (_dragTracking) _stats.dragCanvasAllocs++;
    return _makeCanvas(iw, ih);
  }

  function releaseCanvas(c) {
    if (!c || !c.width || !c.height || c.width <= 1 || c.height <= 1) return;
    const iw = c.width | 0;
    const ih = c.height | 0;
    const bytes = _canvasSizeBytes(iw, ih);
    if (bytes > MAX_CANVAS_BYTES) {
      try { c.width = c.height = 1; } catch {}
      _stats.canvasEvicted++;
      return;
    }
    const key = iw + 'x' + ih;
    let list = _canvasBuckets.get(key);
    if (!list) {
      list = [];
      _canvasBuckets.set(key, list);
    }
    if (list.length >= MAX_CANVAS_PER_BUCKET) {
      try { c.width = c.height = 1; } catch {}
      _stats.canvasEvicted++;
      return;
    }
    _evictCanvasIfNeeded(bytes);
    list.push(c);
    _canvasBytes += bytes;
    _stats.canvasReturned++;
  }

  function withCanvas(w, h, fn) {
    const c = acquireCanvas(w, h);
    try {
      return fn(c);
    } finally {
      releaseCanvas(c);
    }
  }

  function _typedCtor(type) {
    if (type === 'f32') return Float32Array;
    if (type === 'u8c') return Uint8ClampedArray;
    if (type === 'u8') return Uint8Array;
    if (type === 'i8') return Int8Array;
    if (type === 'u32') return Uint32Array;
    if (type === 'i32') return Int32Array;
    if (typeof type === 'function') return type;
    return Float32Array;
  }

  function _typedTag(type) {
    if (typeof type === 'string') return type;
    if (type === Float32Array) return 'f32';
    if (type === Uint8ClampedArray) return 'u8c';
    if (type === Uint8Array) return 'u8';
    if (type === Int8Array) return 'i8';
    if (type === Uint32Array) return 'u32';
    if (type === Int32Array) return 'i32';
    return 'f32';
  }

  function acquireTyped(type, length, zeroFill) {
    const len = Math.max(0, length | 0);
    const tag = _typedTag(type);
    const Ctor = _typedCtor(type);
    const key = tag + ':' + len;
    const list = _typedBuckets.get(key);
    if (list && list.length) {
      const arr = list.pop();
      _typedBytes = Math.max(0, _typedBytes - arr.byteLength);
      _stats.typedHits++;
      if (!list.length) _typedBuckets.delete(key);
      if (zeroFill) arr.fill(0);
      return arr;
    }
    _stats.typedMisses++;
    if (_dragTracking) _stats.dragTypedAllocs++;
    return new Ctor(len);
  }

  function releaseTyped(arr) {
    if (!arr || typeof arr.byteLength !== 'number' || arr.length <= 0) return;
    if (arr.byteLength > MAX_TYPED_BYTES) {
      _stats.typedEvicted++;
      return;
    }
    const tag = arr instanceof Float32Array ? 'f32'
      : arr instanceof Uint8ClampedArray ? 'u8c'
      : arr instanceof Uint8Array ? 'u8'
      : arr instanceof Int8Array ? 'i8'
      : arr instanceof Uint32Array ? 'u32'
      : arr instanceof Int32Array ? 'i32'
      : null;
    if (!tag) return;
    const key = tag + ':' + arr.length;
    let list = _typedBuckets.get(key);
    if (!list) {
      list = [];
      _typedBuckets.set(key, list);
    }
    if (list.length >= MAX_TYPED_PER_BUCKET) {
      _stats.typedEvicted++;
      return;
    }
    _evictTypedIfNeeded(arr.byteLength);
    list.push(arr);
    _typedBytes += arr.byteLength;
    _stats.typedReturned++;
  }

  function acquireFloat32(length, zeroFill) {
    return acquireTyped('f32', length, zeroFill);
  }

  function acquireUint8Clamped(length, zeroFill) {
    return acquireTyped('u8c', length, zeroFill);
  }

  function acquireUint8(length, zeroFill) {
    return acquireTyped('u8', length, zeroFill);
  }

  function acquireInt8(length, zeroFill) {
    return acquireTyped('i8', length, zeroFill);
  }

  function beginDragTracking() {
    _dragTracking = true;
    _stats.dragCanvasAllocs = 0;
    _stats.dragTypedAllocs = 0;
  }

  function endDragTracking() {
    _dragTracking = false;
    _stats.lastDragCanvasAllocs = _stats.dragCanvasAllocs;
    _stats.lastDragTypedAllocs = _stats.dragTypedAllocs;
    return {
      dragCanvasAllocs: _stats.lastDragCanvasAllocs,
      dragTypedAllocs: _stats.lastDragTypedAllocs
    };
  }

  function releaseAll() {
    for (const [, list] of _canvasBuckets) {
      for (const c of list) {
        try { c.width = c.height = 1; } catch {}
      }
    }
    _canvasBuckets.clear();
    _typedBuckets.clear();
    _canvasBytes = 0;
    _typedBytes = 0;
  }

  function stats() {
    let pooledCanvases = 0;
    for (const [, list] of _canvasBuckets) pooledCanvases += list.length;
    let pooledTyped = 0;
    for (const [, list] of _typedBuckets) pooledTyped += list.length;
    return {
      pooledCanvases,
      canvasBytes: _canvasBytes,
      pooledTyped,
      typedBytes: _typedBytes,
      dragTracking: _dragTracking,
      canvasHits: _stats.canvasHits,
      canvasMisses: _stats.canvasMisses,
      canvasReturned: _stats.canvasReturned,
      canvasEvicted: _stats.canvasEvicted,
      typedHits: _stats.typedHits,
      typedMisses: _stats.typedMisses,
      typedReturned: _stats.typedReturned,
      typedEvicted: _stats.typedEvicted,
      dragCanvasAllocs: _stats.dragCanvasAllocs,
      dragTypedAllocs: _stats.dragTypedAllocs,
      lastDragCanvasAllocs: _stats.lastDragCanvasAllocs,
      lastDragTypedAllocs: _stats.lastDragTypedAllocs
    };
  }

  AW.BufferPool = {
    acquireCanvas,
    releaseCanvas,
    withCanvas,
    acquireTyped,
    releaseTyped,
    acquireFloat32,
    acquireUint8Clamped,
    acquireUint8,
    acquireInt8,
    beginDragTracking,
    endDragTracking,
    releaseAll,
    stats
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = AW.BufferPool;
  }
})(typeof globalThis !== 'undefined' ? globalThis : self);
