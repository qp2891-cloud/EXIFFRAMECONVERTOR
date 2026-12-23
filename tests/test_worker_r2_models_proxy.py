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
      const u = new URL(req.url);
      assetCalls.push(u.pathname);
      if (u.pathname === '/ai-models/missing_static.onnx') {{
        return new Response('Not Found', {{ status: 404, headers: {{ 'Content-Type': 'text/plain', 'Cache-Control': 'public, max-age=86400' }} }});
      }}
      if (u.pathname === '/ai-models/forbidden_static.onnx') {{
        return new Response('Forbidden', {{ status: 403, headers: {{ 'Content-Type': 'text/plain' }} }});
      }}
      if (u.pathname === '/ai-models/error_static.onnx') {{
        return new Response('Internal Error', {{ status: 500, headers: {{ 'Content-Type': 'text/plain' }} }});
      }}
      if (u.pathname === '/version.json') {{
        return new Response(JSON.stringify({{ version: '2.0.6', build: '20261223l' }}), {{ status: 200, headers: {{ 'Content-Type': 'application/json; charset=utf-8' }} }});
      }}
      if (u.pathname === '/' || u.pathname === '/index.html') {{
        return new Response('<!doctype html><html></html>', {{ status: 200, headers: {{ 'Content-Type': 'text/html; charset=utf-8' }} }});
      }}
      if (u.pathname === '/sw.js') {{
        return new Response('self.addEventListener("fetch",()=>{{}});', {{ status: 200, headers: {{ 'Content-Type': 'application/javascript' }} }});
      }}
      if (u.pathname.startsWith('/engine/')) {{
        return new Response('console.log("ok");', {{ status: 200, headers: {{ 'Content-Type': 'application/javascript' }} }});
      }}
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

// 7. Error responses (404, 403, 405, 416, 500, 502, 503) NEVER receive long cache & ALWAYS return Cache-Control: no-store, no-cache, max-age=0
{{
  const rR2Miss = await worker.fetch(new Request('https://example.com/ai-models/optional/fbcnn_color.onnx'), env);
  const rTravAi = await worker.fetch(new Request('https://example.com/ai-models/..%2Fsecret.onnx'), env);
  const rR2Deny = await worker.fetch(new Request('https://example.com/r2-models/unknown.onnx'), env);
  const r405 = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ method: 'POST' }}), env);
  const r416 = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx', {{ headers: {{ Range: 'bytes=999-' }} }}), env);
  const r503 = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx'), {{ ...env, MODELS: null }});
  const r502 = await worker.fetch(new Request('https://example.com/ai-models/optional/restoreformer_pp_int8w.onnx'), {{
    ...env,
    MODELS: {{ async get() {{ throw new Error('boom'); }}, async head() {{ throw new Error('boom'); }} }}
  }});
  const rAsset404 = await worker.fetch(new Request('https://example.com/ai-models/missing_static.onnx'), env);
  const rAsset403 = await worker.fetch(new Request('https://example.com/ai-models/forbidden_static.onnx'), env);
  const rAsset500 = await worker.fetch(new Request('https://example.com/ai-models/error_static.onnx'), env);

  const errCases = [
    ['r2Miss404', rR2Miss, 404],
    ['travAi403', rTravAi, 403],
    ['r2Deny404', rR2Deny, 404],
    ['post405', r405, 405],
    ['range416', r416, 416],
    ['noBinding503', r503, 503],
    ['r2Throw502', r502, 502],
    ['asset404', rAsset404, 404],
    ['asset403', rAsset403, 403],
    ['asset500', rAsset500, 500]
  ];
  const summary = {{}};
  let allOk = true;
  for (const [k, resp, expStatus] of errCases) {{
    const cc = resp.headers.get('Cache-Control') || '';
    const cdnCc = resp.headers.get('CDN-Cache-Control') || '';
    const ok = resp.status === expStatus && cc === 'no-store, no-cache, max-age=0' && cdnCc === 'no-store' && !cc.includes('immutable');
    if (!ok) allOk = false;
    summary[k] = {{ status: resp.status, cc, cdnCc }};
  }}
  check('All 404/403/405/416/5xx error responses return Cache-Control: no-store, no-cache, max-age=0', allOk, summary);
}}

// 8. App shell & version endpoints always no-cache/no-store; versioned engine assets & 200 /ai-models/ keep long cache
{{
  const rRoot = await worker.fetch(new Request('https://example.com/'), env);
  const rHtml = await worker.fetch(new Request('https://example.com/index.html'), env);
  const rSw = await worker.fetch(new Request('https://example.com/sw.js'), env);
  const rVer = await worker.fetch(new Request('https://example.com/version.json?t=123'), env);
  const rApiVer = await worker.fetch(new Request('https://example.com/api/version?t=123'), env);
  const rEngVer = await worker.fetch(new Request('https://example.com/engine/ai-worker.js?v=20261223l'), env);
  const rAiOk = await worker.fetch(new Request('https://example.com/ai-models/2x-nomosuni-span-multijpg-fp16.onnx'), env);

  const noStoreUrls = [rRoot, rHtml, rSw, rVer, rApiVer];
  const shellOk = noStoreUrls.every(r => r.status === 200 && (r.headers.get('Cache-Control') || '').includes('no-store') && (r.headers.get('Cache-Control') || '').includes('no-cache'));
  const apiVerBody = await rApiVer.json();
  const verOk = apiVerBody && apiVerBody.build === '20261223l';
  const staticOk = (rEngVer.headers.get('Cache-Control') || '').includes('immutable') && (rAiOk.headers.get('Cache-Control') || '').includes('immutable');
  check('index.html, sw.js, /version.json, /api/version -> no-store; versioned assets & 200 /ai-models/ -> long cache',
    shellOk && verOk && staticOk,
    {{
      rootCc: rRoot.headers.get('Cache-Control'),
      htmlCc: rHtml.headers.get('Cache-Control'),
      swCc: rSw.headers.get('Cache-Control'),
      verCc: rVer.headers.get('Cache-Control'),
      apiVerCc: rApiVer.headers.get('Cache-Control'),
      apiVerBuild: apiVerBody?.build,
      engVerCc: rEngVer.headers.get('Cache-Control'),
      aiOkCc: rAiOk.headers.get('Cache-Control')
    }}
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
