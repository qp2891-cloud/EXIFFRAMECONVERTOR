#!/usr/bin/env python3
"""Unit verification suite for Cloudflare Worker R2 model proxy (/ai-models/* and /r2-models/*)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
WORKER_JS = APP_DIR / "worker.js"


def main() -> int:
    worker_url = WORKER_JS.resolve().as_uri()
    script = f"""
import worker from {json.dumps(worker_url)};

const PAYLOAD = new Uint8Array(64);
for (let i = 0; i < PAYLOAD.length; i++) PAYLOAD[i] = i;

const store = new Map([
  ['optional/restoreformer_pp_int8w.onnx', {{ bytes: PAYLOAD, etag: '"rf-etag-001"' }}],
  ['lama_fp16.onnx', {{ bytes: PAYLOAD, etag: '"lama-etag-001"' }}],
]);

let assetCalls = [];
const env = {{
  MODELS: {{
    async head(key) {{
      const entry = store.get(key);
      if (!entry) return null;
      return {{ size: entry.bytes.byteLength, httpEtag: entry.etag, httpMetadata: {{}} }};
    }},
    async get(key, opts) {{
      const entry = store.get(key);
      if (!entry) return null;
      let slice = entry.bytes;
      if (opts?.range) {{
        const off = opts.range.offset ?? 0;
        const len = opts.range.length ?? (entry.bytes.byteLength - off);
        slice = entry.bytes.subarray(off, off + len);
      }}
      return {{
        size: entry.bytes.byteLength,
        httpEtag: entry.etag,
        httpMetadata: {{}},
        body: new Uint8Array(slice)
      }};
    }}
  }},
  ASSETS: {{
    async fetch(req) {{
      assetCalls.push(new URL(req.url).pathname);
      return new Response('static-asset-ok', {{ status: 200, headers: {{ 'Content-Type': 'application/octet-stream' }} }});
    }}
  }}
}};

const results = [];
const check = (name, ok, detail) => results.push({{ name, ok: !!ok, detail }});

// 1. GET /ai-models/optional/restoreformer_pp_int8w.onnx (full download + CORS + Cache + Accept-Ranges)
{{
  const res = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx'), env);
  const buf = new Uint8Array(await res.arrayBuffer());
  check('GET /ai-models/optional/restoreformer_pp_int8w.onnx -> 200 + CORS/Cache/Range headers',
    res.status === 200 &&
    buf.length === 64 && buf[0] === 0 && buf[63] === 63 &&
    res.headers.get('Access-Control-Allow-Origin') === '*' &&
    res.headers.get('Accept-Ranges') === 'bytes' &&
    res.headers.get('Content-Length') === '64' &&
    res.headers.get('ETag') === '"rf-etag-001"' &&
    (res.headers.get('Cache-Control') || '').includes('immutable') &&
    res.headers.get('Cross-Origin-Resource-Policy') === 'cross-origin',
    {{ status: res.status, len: buf.length, acao: res.headers.get('Access-Control-Allow-Origin'), cc: res.headers.get('Cache-Control'), corp: res.headers.get('Cross-Origin-Resource-Policy') }}
  );
}}

// 2. HEAD /ai-models/optional/restoreformer_pp_int8w.onnx
{{
  const res = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ method: 'HEAD' }}), env);
  const buf = new Uint8Array(await res.arrayBuffer());
  check('HEAD /ai-models/optional/restoreformer_pp_int8w.onnx -> 200 empty body + Content-Length',
    res.status === 200 && buf.length === 0 && res.headers.get('Content-Length') === '64' && res.headers.get('Accept-Ranges') === 'bytes',
    {{ status: res.status, len: buf.length, cl: res.headers.get('Content-Length') }}
  );
}}

// 3. OPTIONS CORS preflight
{{
  const res = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ method: 'OPTIONS' }}), env);
  check('OPTIONS /ai-models/optional/restoreformer_pp_int8w.onnx -> 204 CORS preflight',
    res.status === 204 &&
    res.headers.get('Access-Control-Allow-Origin') === '*' &&
    (res.headers.get('Access-Control-Allow-Methods') || '').includes('GET') &&
    (res.headers.get('Access-Control-Allow-Headers') || '').includes('Range'),
    {{ status: res.status, methods: res.headers.get('Access-Control-Allow-Methods'), hdrs: res.headers.get('Access-Control-Allow-Headers') }}
  );
}}

// 4. Range requests: closed (0-15), open-ended (48-), suffix (-10), and unsatisfiable (999-)
{{
  const rClosed = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ headers: {{ Range: 'bytes=0-15' }} }}), env);
  const bClosed = new Uint8Array(await rClosed.arrayBuffer());

  const rOpen = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ headers: {{ Range: 'bytes=48-' }} }}), env);
  const bOpen = new Uint8Array(await rOpen.arrayBuffer());

  const rSuffix = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ headers: {{ Range: 'bytes=-10' }} }}), env);
  const bSuffix = new Uint8Array(await rSuffix.arrayBuffer());

  const r416 = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ headers: {{ Range: 'bytes=999-' }} }}), env);

  check('Range requests (0-15, 48-, -10 -> 206; 999- -> 416)',
    rClosed.status === 206 && bClosed.length === 16 && bClosed[0] === 0 && bClosed[15] === 15 &&
    rClosed.headers.get('Content-Range') === 'bytes 0-15/64' &&
    rOpen.status === 206 && bOpen.length === 16 && bOpen[0] === 48 && bOpen[15] === 63 &&
    rOpen.headers.get('Content-Range') === 'bytes 48-63/64' &&
    rSuffix.status === 206 && bSuffix.length === 10 && bSuffix[0] === 54 && bSuffix[9] === 63 &&
    rSuffix.headers.get('Content-Range') === 'bytes 54-63/64' &&
    r416.status === 416 && r416.headers.get('Content-Range') === 'bytes */64',
    {{
      closed: [rClosed.status, rClosed.headers.get('Content-Range'), bClosed.length],
      open: [rOpen.status, rOpen.headers.get('Content-Range'), bOpen.length],
      suffix: [rSuffix.status, rSuffix.headers.get('Content-Range'), bSuffix.length],
      bad: [r416.status, r416.headers.get('Content-Range')]
    }}
  );
}}

// 5. Conditional GET If-None-Match -> 304 Not Modified
{{
  const res = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ headers: {{ 'If-None-Match': '"rf-etag-001"' }} }}), env);
  check('If-None-Match matching ETag -> 304 Not Modified',
    res.status === 304 && res.headers.get('ETag') === '"rf-etag-001"' && res.headers.get('Access-Control-Allow-Origin') === '*',
    {{ status: res.status, etag: res.headers.get('ETag') }}
  );
}}

// 6. Bundled static asset under /ai-models/ falls through to env.ASSETS; traversal / disallowed R2 key blocked
{{
  assetCalls = [];
  const rStatic = await worker.fetch(new Request('https://example.com/ai-models/2x-nomosuni-span-multijpg-fp16.onnx'), env);
  const rR2Alias = await worker.fetch(new Request('https://example.com/r2-models/optional/restoreformer_pp_int8w.onnx'), env);
  const rBlocked = await worker.fetch(new Request('https://example.com/r2-models/..%2Fsecret.onnx'), env);
  check('Static /ai-models/ falls through to ASSETS, /r2-models/ alias works, traversal -> 404',
    rStatic.status === 200 && assetCalls.includes('/ai-models/2x-nomosuni-span-multijpg-fp16.onnx') &&
    rR2Alias.status === 200 &&
    rBlocked.status === 404,
    {{ assetCalls, r2AliasStatus: rR2Alias.status, blockedStatus: rBlocked.status }}
  );
}}

console.log(JSON.stringify(results));
"""
    raw = subprocess.check_output(["node", "--input-type=module", "-e", script], text=True, encoding="utf-8")
    results = json.loads(raw.strip())
    passed = 0
    failed = 0
    for item in results:
        if item["ok"]:
            passed += 1
            print(f"[PASS] {item['name']} — {json.dumps(item['detail'])}")
        else:
            failed += 1
            print(f"[FAIL] {item['name']} — {json.dumps(item['detail'])}")
    print(f"\nSUMMARY: {passed} PASS / {failed} FAIL")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
