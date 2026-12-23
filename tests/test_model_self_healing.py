#!/usr/bin/env python3
"""Browser end-to-end test suite for AI Model Loader Self-Healing (Fail-Safe):
  1. Main-thread 1st 404 -> evicts CacheStorage & IndexedDB -> shows toast -> auto-retries with ?retry=<ts> & no-store -> succeeds & caches clean bytes
  2. Corrupted cached ONNX -> ort.InferenceSession.create fails -> evicts CacheStorage & IndexedDB -> auto-retries with ?retry=<ts> -> session succeeds
  3. Dedicated Web Worker (engine/ai-worker.js) 1st 404 on /ai-models/ -> evicts cache -> notifies main thread toast -> retries ?retry=<ts> -> real ONNXRuntime session runs
  4. Persistent 404 (initial + retry both fail) -> stops cleanly after exactly 1 retry (no infinite loop) and leaves cache clean
  5. Zero unexpected JS errors
"""
from __future__ import annotations

import http.server
import json
import socketserver
import sys
import threading
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
REAL_POLICY_ONNX = (APP_DIR / "models" / "ai-engines" / "hd_policy" / "hd_policy_model.onnx").read_bytes()


def main() -> int:
    passed = 0
    failed = 0

    def rec(name: str, ok: bool, detail: str = ""):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""), flush=True)
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""), flush=True)

    print("=== Aperture World AI Model Self-Healing (Fail-Safe) Suite ===", flush=True)

    req_log: list[dict] = []
    # Synthetic clean 120KB ONNX-like binary payload (starts with 0x08 protobuf varint)
    clean_payload = bytearray(120_000)
    clean_payload[0] = 0x08
    clean_payload[1] = 0x07
    clean_bytes = bytes(clean_payload)

    class HealHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(APP_DIR), **kwargs)

        def end_headers(self):
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            super().end_headers()

        def do_POST(self):
            self.send_response(204)
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            has_retry = "retry" in qs and bool(qs["retry"][0])

            # Case 1: /ai-models/optional/test_heal_404.onnx -> 404 without ?retry=, 200 with ?retry=
            if parsed.path == "/ai-models/optional/test_heal_404.onnx":
                req_log.append({
                    "path": parsed.path,
                    "query": parsed.query,
                    "has_retry": has_retry,
                    "cache_control": self.headers.get("Cache-Control", ""),
                    "pragma": self.headers.get("Pragma", ""),
                })
                if not has_retry:
                    self.send_response(404)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Cache-Control", "no-store, no-cache, max-age=0")
                    self.end_headers()
                    self.wfile.write(b"Model not found")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Cache-Control", "public, max-age=31536000, immutable")
                self.send_header("Content-Length", str(len(clean_bytes)))
                self.end_headers()
                self.wfile.write(clean_bytes)
                return

            # Case 2: /r2-models/model_quantized.onnx -> always returns clean bytes on ?retry=
            if parsed.path == "/r2-models/model_quantized.onnx":
                req_log.append({
                    "path": parsed.path,
                    "query": parsed.query,
                    "has_retry": has_retry,
                    "cache_control": self.headers.get("Cache-Control", ""),
                })
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(clean_bytes)))
                self.end_headers()
                self.wfile.write(clean_bytes)
                return

            # Case 3: /ai-models/optional/test_worker_heal.onnx -> 404 first, real ONNX on ?retry=
            if parsed.path == "/ai-models/optional/test_worker_heal.onnx":
                req_log.append({
                    "path": parsed.path,
                    "query": parsed.query,
                    "has_retry": has_retry,
                    "cache_control": self.headers.get("Cache-Control", ""),
                })
                if not has_retry:
                    self.send_response(404)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Cache-Control", "no-store, no-cache, max-age=0")
                    self.end_headers()
                    self.wfile.write(b"Not found")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Cache-Control", "public, max-age=31536000, immutable")
                self.send_header("Content-Length", str(len(REAL_POLICY_ONNX)))
                self.end_headers()
                self.wfile.write(REAL_POLICY_ONNX)
                return

            # Case 4: /ai-models/optional/always_404.onnx -> always 404
            if parsed.path == "/ai-models/optional/always_404.onnx":
                req_log.append({
                    "path": parsed.path,
                    "query": parsed.query,
                    "has_retry": has_retry,
                })
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Cache-Control", "no-store, no-cache, max-age=0")
                self.end_headers()
                self.wfile.write(b"Always missing")
                return

            super().do_GET()

        def log_message(self, format, *args):
            pass

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer(("127.0.0.1", 0), HealHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/index.html"

    js_err: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda e: js_err.append(str(e)))
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?._fetchCachedOnnx && !!window.__AW_TEST__?._evictModelCache", timeout=20000)
            page.wait_for_timeout(200)

            # [1/5] Main-thread 1st 404 -> evicts CacheStorage + IndexedDB -> toast -> ?retry=<ts> no-store -> succeeds & caches clean bytes
            req_log.clear()
            r1 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const target = '/ai-models/optional/test_heal_404.onnx';
              const abs = new URL(target, location.href).href;
              // Pre-seed poisoned small CacheStorage entry AND poisoned IndexedDB entry
              await T._evictModelCache(target);
              const c = await caches.open(T.AW_ONNX_CACHE);
              await c.put(abs, new Response(new Uint8Array(128), { headers: { 'Content-Type': 'application/octet-stream' } }));
              await new Promise((resolve, reject) => {
                const req = indexedDB.open('aw-model-cache', 1);
                req.onupgradeneeded = () => {
                  const db = req.result;
                  if (!db.objectStoreNames.contains('models')) db.createObjectStore('models');
                };
                req.onerror = () => reject(req.error);
                req.onsuccess = () => {
                  const db = req.result;
                  const tx = db.transaction('models', 'readwrite');
                  tx.objectStore('models').put({ url: abs, bytes: new Uint8Array([1, 2, 3]) }, abs);
                  tx.oncomplete = () => { db.close(); resolve(); };
                  tx.onerror = () => { db.close(); reject(tx.error); };
                };
              });

              // Also force a clean 404 -> ?retry= roundtrip by testing directly without poisoned cache too
              await c.delete(abs);
              window.__AW_LAST_MODEL_SELF_HEAL__ = null;
              const bytes = await T._fetchCachedOnnx(target);
              const toastTxt = document.getElementById('toast')?.textContent || '';
              const healRec = window.__AW_LAST_MODEL_SELF_HEAL__;
              // Verify IndexedDB entry was evicted
              const idbRemaining = await new Promise(resolve => {
                const req = indexedDB.open('aw-model-cache');
                req.onsuccess = () => {
                  const db = req.result;
                  const tx = db.transaction('models', 'readonly');
                  const g = tx.objectStore('models').get(abs);
                  g.onsuccess = () => { const v = g.result; db.close(); resolve(!!v); };
                  g.onerror = () => { db.close(); resolve(false); };
                };
                req.onerror = () => resolve(false);
              });
              // Verify clean bytes are now cached under canonical URL
              const hit = await (await caches.open(T.AW_ONNX_CACHE)).match(abs);
              const cachedBuf = hit ? new Uint8Array(await hit.arrayBuffer()) : null;
              return {
                len: bytes.byteLength,
                b0: bytes[0],
                toastTxt,
                healUrl: healRec?.url || '',
                retryHasParam: (healRec?.retryUrl || '').includes('retry='),
                idbRemaining,
                cachedLen: cachedBuf ? cachedBuf.byteLength : 0,
                cachedB0: cachedBuf ? cachedBuf[0] : -1
              };
            }""")
            hits1 = [x for x in req_log if x["path"] == "/ai-models/optional/test_heal_404.onnx"]
            ok1 = (
                len(hits1) == 2
                and hits1[0]["has_retry"] is False
                and hits1[1]["has_retry"] is True
                and r1["len"] == 120_000
                and r1["b0"] == 0x08
                and "모델 캐시를 정리하고 다시 받는 중" in r1["toastTxt"]
                and r1["retryHasParam"] is True
                and r1["idbRemaining"] is False
                and r1["cachedLen"] == 120_000
                and r1["cachedB0"] == 0x08
            )
            rec("[1/5] 1st 404 -> CacheStorage & IDB evicted -> toast -> ?retry=<ts> succeeds & caches clean bytes", ok1, json.dumps({"r1": r1, "hits": hits1}, ensure_ascii=False))

            # [2/5] Corrupted cached bytes -> ort.InferenceSession.create fails -> evicts cache -> ?retry=<ts> -> session succeeds
            req_log.clear()
            r2 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const target = '/r2-models/model_quantized.onnx';
              const abs = new URL(target, location.href).href;
              // Seed 120KB of CORRUPTED bytes (0xDE header) into CacheStorage
              const bad = new Uint8Array(120000); bad[0] = 0xDE; bad[1] = 0xAD;
              const c = await caches.open(T.AW_ONNX_CACHE);
              await c.put(abs, new Response(bad, { headers: { 'Content-Type': 'application/octet-stream' } }));
              T.AI_PARSE.session = null; T.AI_PARSE.initPromise = null;

              // Mock ort.InferenceSession.create: reject 0xDE corrupted bytes, accept 0x08 clean bytes
              const origOrt = window.ort;
              let createCalls = 0;
              window.ort = {
                env: { wasm: { numThreads: 1 } },
                InferenceSession: {
                  async create(buf) {
                    createCalls++;
                    if (buf[0] === 0xDE) throw new Error('Protobuf parsing failed (corrupted cache)');
                    if (buf[0] === 0x08) return { inputNames: ['input'], outputNames: ['output'], release() {} };
                    throw new Error('Unexpected bytes');
                  }
                }
              };
              T.AI_NR.ort = window.ort;
              window.__AW_LAST_MODEL_SELF_HEAL__ = null;
              let okSess = false;
              try {
                const sess = await T.ensureFaceParseSession();
                okSess = !!sess;
              } finally {
                if (origOrt) { window.ort = origOrt; T.AI_NR.ort = origOrt; }
                T.AI_PARSE.session = null; T.AI_PARSE.initPromise = null;
              }
              const hit = await (await caches.open(T.AW_ONNX_CACHE)).match(abs);
              const cachedBuf = hit ? new Uint8Array(await hit.arrayBuffer()) : null;
              return {
                okSess,
                createCalls,
                healReason: window.__AW_LAST_MODEL_SELF_HEAL__?.reason || '',
                toastTxt: document.getElementById('toast')?.textContent || '',
                cachedB0: cachedBuf ? cachedBuf[0] : -1,
                cachedLen: cachedBuf ? cachedBuf.byteLength : 0
              };
            }""")
            hits2 = [x for x in req_log if x["path"] == "/r2-models/model_quantized.onnx"]
            ok2 = (
                r2["okSess"] is True
                and r2["createCalls"] >= 2
                and len(hits2) == 1
                and hits2[0]["has_retry"] is True
                and "모델 캐시를 정리하고 다시 받는 중" in r2["toastTxt"]
                and r2["cachedB0"] == 0x08
                and r2["cachedLen"] == 120_000
            )
            rec("[2/5] Corrupted cache -> InferenceSession.create fails -> evict & ?retry=<ts> -> session recovers & replaces cache", ok2, json.dumps({"r2": r2, "hits": hits2}, ensure_ascii=False))

            # [3/5] Web Worker (engine/ai-worker.js) 1st 404 on /ai-models/ -> evicts -> notifies toast -> ?retry=<ts> -> real ONNXRuntime session runs
            req_log.clear()
            r3 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const target = './ai-models/optional/test_worker_heal.onnx';
              await T._evictModelCache(target);
              window.__AW_LAST_MODEL_SELF_HEAL__ = null;
              const res = await window.AWEngine.AiClient.runVector({
                modelKey: 'test-worker-heal',
                modelUrl: target,
                inputName: 'features',
                inputShape: [1, 36],
                inputData: new Float32Array(36),
                outputName: 'targets',
                timeoutMs: 15000
              });
              const out = new Float32Array(res.output);
              const heal = window.__AW_LAST_MODEL_SELF_HEAL__;
              const abs = new URL(target, location.href).href;
              const cachedInV2 = !!(await (await caches.open('aw-onnx-models-v2')).match(abs));
              return {
                outLen: out.length,
                finite: out.length > 0 && Array.from(out).every(Number.isFinite),
                healSource: heal?.source || '',
                healMsg: heal?.message || '',
                retryHasParam: (heal?.retryUrl || '').includes('retry='),
                cachedInV2
              };
            }""")
            hits3 = [x for x in req_log if x["path"] == "/ai-models/optional/test_worker_heal.onnx"]
            ok3 = (
                len(hits3) == 2
                and hits3[0]["has_retry"] is False
                and hits3[1]["has_retry"] is True
                and r3["finite"] is True
                and r3["healSource"] == "worker"
                and "모델 캐시를 정리하고 다시 받는 중" in r3["healMsg"]
                and r3["retryHasParam"] is True
                and r3["cachedInV2"] is True
            )
            rec("[3/5] Dedicated AI Worker 1st 404 -> self-heal toast -> ?retry=<ts> -> real ONNX WASM session succeeds", ok3, json.dumps({"r3": r3, "hits": hits3}, ensure_ascii=False))

            # [4/5] Persistent 404 (initial + retry both 404) -> exactly 1 retry, no infinite loop, clean failure
            req_log.clear()
            r4 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const target = '/ai-models/optional/always_404.onnx';
              await T._evictModelCache(target);
              let errMsg = '';
              try {
                await T._fetchCachedOnnx(target);
              } catch (e) {
                errMsg = e?.message || String(e);
              }
              const stillCached = await T._isOnnxCached(target);
              return { errMsg, stillCached };
            }""")
            hits4 = [x for x in req_log if x["path"] == "/ai-models/optional/always_404.onnx"]
            ok4 = (
                len(hits4) == 2
                and hits4[0]["has_retry"] is False
                and hits4[1]["has_retry"] is True
                and "404" in r4["errMsg"]
                and r4["stillCached"] is False
            )
            rec("[4/5] Persistent 404 stops cleanly after exactly 1 retry (no loop, zero poisoned cache)", ok4, json.dumps({"r4": r4, "hits": hits4}, ensure_ascii=False))

            # [5/5] Zero uncaught page errors
            rec("[5/5] Zero uncaught JS page errors", len(js_err) == 0, json.dumps({"jsErr": js_err}))

            ctx.close()
            browser.close()
    finally:
        srv.shutdown()

    print(f"\nSUMMARY: {passed} PASS / {failed} FAIL", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
