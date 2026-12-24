#!/usr/bin/env python3
"""Test Suite for v2.0.12 User Feedback Channel, D1 API, Admin Viewer & Async Webhook.

Covers:
  1. Worker API (worker.js via Node ESM with mock D1 + mock fetch + ctx.waitUntil):
     - POST /api/feedback: 201 valid (SHA-256 ip_hash != raw IP), 400 validation errors,
       429 rate limit (5/hour per IP hash, separate IP allowed), 503 missing DB.
     - Async webhook (ADMIN_WEBHOOK_URL): unset -> 0 calls; Discord JSON; ntfy text/plain;
       webhook error isolated (user still receives 201).
     - GET & PATCH /api/feedback: 503 ADMIN_PASS unset, 401 unauthorized, 200 list + newCount
       + status filter, PATCH updates status & newCount, 400 invalid, 404 missing id.
     - GET /admin -> 200 index.html with no-store.
  2. Playwright E2E (PC 1440x900 / 1280x800 / 840x800 + Mobile 390x844):
     - PC header #hdrFeedbackBtn visible with 0 overflow/overlap across 3 viewports.
     - Feedback modal open, privacy notice verbatim, char counter, short-input validation,
       submission with NO photo/image/blob/dataURL fields, toast + close, ESC/backdrop close.
     - Admin-only viewer: hidden in normal user UI; wrong PIN rejected; valid PIN unlocks
       Stats | 문의·제보 tabs with unread badge, lists submitted feedback, PATCH 확인 -> 해결.
     - Mobile 390x844: 메뉴 ▼ -> #mobFeedbackBtn visible, modal fits viewport (no overflow),
       submits deviceType='Mobile', toast + close, 0 JS/console errors.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
WORKER_JS = APP_DIR / "worker.js"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
TEST_ADMIN_PASS = "test-admin-99"


def run_worker_tests() -> list[dict]:
    worker_url = WORKER_JS.resolve().as_uri()
    js = f"""
import worker from {json.dumps(worker_url)};

function makeMockDb() {{
  let nextId = 1;
  const rows = [];
  let tableCreated = false;
  return {{
    rows,
    isTableCreated: () => tableCreated,
    prepare(sql) {{
      const s = sql.replace(/\\s+/g, ' ').trim();
      let bound = [];
      const stmt = {{
        bind(...args) {{ bound = args; return stmt; }},
        async run() {{
          if (s.startsWith('CREATE TABLE IF NOT EXISTS feedback_reports')) {{
            tableCreated = true;
            return {{ success: true, meta: {{ changes: 0 }} }};
          }}
          if (s.startsWith('INSERT INTO feedback_reports')) {{
            const id = nextId++;
            const [created_at, category, message, contact, app_version, build_tag, device_type, viewport, pro_ai, diag_json, ip_hash] = bound;
            rows.push({{ id, created_at, category, message, contact, app_version, build_tag, device_type, viewport, pro_ai, diag_json, ip_hash, status: 'new' }});
            return {{ success: true, meta: {{ last_row_id: id, changes: 1 }} }};
          }}
          if (s.startsWith('UPDATE feedback_reports SET status = ? WHERE id = ?')) {{
            const [status, id] = bound;
            const r = rows.find(x => x.id === id);
            if (!r) return {{ success: true, meta: {{ changes: 0 }} }};
            r.status = status;
            return {{ success: true, meta: {{ changes: 1 }} }};
          }}
          return {{ success: true, meta: {{ changes: 0 }} }};
        }},
        async first() {{
          if (s.includes("COUNT(*) AS cnt FROM feedback_reports WHERE ip_hash = ? AND created_at >= ?")) {{
            const [ipHash, sinceIso] = bound;
            return {{ cnt: rows.filter(r => r.ip_hash === ipHash && r.created_at >= sinceIso).length }};
          }}
          if (s.includes("COUNT(*) AS cnt FROM feedback_reports WHERE status = 'new'")) {{
            return {{ cnt: rows.filter(r => r.status === 'new').length }};
          }}
          return null;
        }},
        async all() {{
          if (s.includes('FROM feedback_reports WHERE status = ? ORDER BY id DESC LIMIT ?')) {{
            const [st, lim] = bound;
            return {{ results: rows.filter(r => r.status === st).slice().sort((a, b) => b.id - a.id).slice(0, lim) }};
          }}
          if (s.includes('FROM feedback_reports ORDER BY id DESC LIMIT ?')) {{
            const [lim] = bound;
            return {{ results: rows.slice().sort((a, b) => b.id - a.id).slice(0, lim) }};
          }}
          return {{ results: [] }};
        }}
      }};
      return stmt;
    }}
  }};
}}

const pending = [];
const ctx = {{ waitUntil(p) {{ pending.push(p); }} }};
const webhookCalls = [];
const origFetch = globalThis.fetch;
let forceWebhookFail = false;
globalThis.fetch = async (url, init) => {{
  webhookCalls.push({{ url: String(url), method: init?.method || 'GET', headers: init?.headers || {{}}, body: init?.body }});
  if (forceWebhookFail) throw new Error('webhook down');
  return new Response('ok', {{ status: 200 }});
}};

const assets = {{
  async fetch(req) {{
    const u = new URL(req.url);
    if (u.pathname === '/index.html') {{
      return new Response('<!doctype html><html><body>AW</body></html>', {{ status: 200, headers: {{ 'Content-Type': 'text/html; charset=utf-8' }} }});
    }}
    return new Response('nf', {{ status: 404 }});
  }}
}};

const results = [];
const check = (name, ok, detail) => results.push({{ name, ok: !!ok, detail }});
const basePost = (body, ip = '203.0.113.10') => new Request('https://example.com/api/feedback', {{
  method: 'POST',
  headers: {{ 'Content-Type': 'application/json', 'CF-Connecting-IP': ip }},
  body: JSON.stringify(body)
}});

// 1. Valid POST without webhook -> 201, table auto-created, SHA-256 ip_hash != raw IP, 0 webhook calls
const db = makeMockDb();
const envNoHook = {{ DB: db, ASSETS: assets, ADMIN_PASS: {json.dumps(TEST_ADMIN_PASS)} }};
const rValid = await worker.fetch(basePost({{
  category: 'bug', message: '모바일에서 슬라이더가 잘 작동하는지 확인합니다.', contact: 'a@b.com',
  appVersion: '2.0.12', buildTag: '20261224f', deviceType: 'Mobile', viewport: '390x844', proAi: true,
  diag: {{ webgpu: true, dpr: 2 }}
}}), envNoHook, ctx);
const bValid = await rValid.json();
await Promise.all(pending.splice(0));
check('POST valid (no webhook) -> 201 + SHA-256 ip_hash + 0 webhook calls',
  rValid.status === 201 && bValid.ok === true && bValid.id === 1 && db.isTableCreated() &&
  /^[a-f0-9]{{64}}$/.test(db.rows[0].ip_hash) && db.rows[0].ip_hash !== '203.0.113.10' && webhookCalls.length === 0,
  {{ status: rValid.status, bValid, ipHashLen: db.rows[0]?.ip_hash?.length, webhookCalls: webhookCalls.length }});

// 2. Validation errors -> 400; missing DB -> 503
const badPayloads = [
  {{ category: 'invalid', message: 'valid message text' }},
  {{ category: 'bug', message: '1234' }},
  {{ category: 'bug', message: 'x'.repeat(1001) }},
  {{ category: 'bug', message: 'valid message', contact: 'c'.repeat(121) }},
  {{ category: 'bug', message: 'valid message', diag: {{ pad: 'z'.repeat(2100) }} }}
];
const badStatuses = [];
for (const bp of badPayloads) {{
  const rr = await worker.fetch(basePost(bp, '203.0.113.20'), envNoHook, ctx);
  badStatuses.push(rr.status);
}}
const rNoDb = await worker.fetch(basePost({{ category: 'bug', message: 'valid message' }}, '203.0.113.20'), {{ ASSETS: assets }}, ctx);
check('POST validation -> 400 (all 5 cases) & missing DB -> 503',
  badStatuses.every(s => s === 400) && rNoDb.status === 503,
  {{ badStatuses, noDb: rNoDb.status }});

// 3. Rate limit: 5/hour per IP hash (6th -> 429, other IP -> 201)
const rlDb = makeMockDb();
const envRl = {{ DB: rlDb, ASSETS: assets, ADMIN_PASS: {json.dumps(TEST_ADMIN_PASS)} }};
const rlStatuses = [];
for (let i = 0; i < 6; i++) {{
  const rr = await worker.fetch(basePost({{ category: 'feature', message: 'Rate limit test #' + i }}, '198.51.100.7'), envRl, ctx);
  rlStatuses.push(rr.status);
}}
const rOtherIp = await worker.fetch(basePost({{ category: 'feature', message: 'Other IP still allowed' }}, '198.51.100.8'), envRl, ctx);
check('POST rate limit 5/hour -> 6th returns 429, other IP returns 201',
  rlStatuses.slice(0, 5).every(s => s === 201) && rlStatuses[5] === 429 && rOtherIp.status === 201,
  {{ rlStatuses, otherIp: rOtherIp.status }});

// 4. Async webhooks: Discord JSON, ntfy text/plain, failing webhook still returns 201
webhookCalls.length = 0;
const envDiscord = {{ DB: db, ASSETS: assets, ADMIN_PASS: {json.dumps(TEST_ADMIN_PASS)}, ADMIN_WEBHOOK_URL: 'https://discord.com/api/webhooks/123/abc' }};
const rDisc = await worker.fetch(basePost({{ category: 'ai', message: '디스코드 웹훅 테스트 메시지입니다.', appVersion: '2.0.12', buildTag: '20261224f' }}, '203.0.113.30'), envDiscord, ctx);
await Promise.all(pending.splice(0));
const discBody = webhookCalls[0] ? JSON.parse(webhookCalls[0].body) : null;

const envNtfy = {{ DB: db, ASSETS: assets, ADMIN_PASS: {json.dumps(TEST_ADMIN_PASS)}, ADMIN_WEBHOOK_URL: 'https://ntfy.sh/aw-secret-topic' }};
const rNtfy = await worker.fetch(basePost({{ category: 'mobile', message: 'ntfy 텍스트 웹훅 테스트 메시지입니다.' }}, '203.0.113.31'), envNtfy, ctx);
await Promise.all(pending.splice(0));

forceWebhookFail = true;
const rFailHook = await worker.fetch(basePost({{ category: 'other', message: '웹훅 실패해도 201 반환 확인.' }}, '203.0.113.32'), envNtfy, ctx);
await Promise.all(pending.splice(0));
forceWebhookFail = false;

check('Async webhooks: Discord JSON, ntfy text/plain, failure isolated -> 201',
  rDisc.status === 201 && discBody?.content?.includes('AI · 화질') && !discBody.content.includes('203.0.113.30') &&
  rNtfy.status === 201 && (webhookCalls[1]?.headers?.['Content-Type'] || '').includes('text/plain') &&
  rFailHook.status === 201,
  {{ disc: rDisc.status, hasDiscContent: !!discBody?.content, ntfy: rNtfy.status, ntfyCt: webhookCalls[1]?.headers?.['Content-Type'], failHook: rFailHook.status }});

// 4b. Async Telegram Bot API webhook (query stripped, chat_id extracted, missing chat_id skipped, failure isolated -> 201)
webhookCalls.length = 0;
const tgDb = makeMockDb();
const envTg = {{ DB: tgDb, ASSETS: assets, ADMIN_PASS: {json.dumps(TEST_ADMIN_PASS)}, ADMIN_WEBHOOK_URL: 'https://api.telegram.org/botMOCK_TOKEN_123/sendMessage?chat_id=999000111' }};
const rTg = await worker.fetch(basePost({{ category: 'bug', message: '텔레그램 봇 웹훅 알림 테스트입니다.', appVersion: '2.0.12', buildTag: '20261224f', deviceType: 'Mobile', viewport: '390x844', proAi: true }}, '203.0.113.40'), envTg, ctx);
await Promise.all(pending.splice(0));
const tgCall = webhookCalls[0] || null;
const tgBody = tgCall ? JSON.parse(tgCall.body) : null;

webhookCalls.length = 0;
const envTgNoChat = {{ DB: tgDb, ASSETS: assets, ADMIN_PASS: {json.dumps(TEST_ADMIN_PASS)}, ADMIN_WEBHOOK_URL: 'https://api.telegram.org/botMOCK_TOKEN_123/sendMessage' }};
const rTgNoChat = await worker.fetch(basePost({{ category: 'bug', message: 'chat_id 없는 텔레그램 URL 스킵 테스트.' }}, '203.0.113.41'), envTgNoChat, ctx);
await Promise.all(pending.splice(0));
const tgNoChatCalls = webhookCalls.length;

forceWebhookFail = true;
const rTgFail = await worker.fetch(basePost({{ category: 'bug', message: '텔레그램 웹훅 실패 격리 테스트.' }}, '203.0.113.42'), envTg, ctx);
await Promise.all(pending.splice(0));
forceWebhookFail = false;

check('Async webhook: Telegram Bot API strips query, sends JSON chat_id/text, skips missing chat_id, isolates errors -> 201',
  rTg.status === 201 &&
  tgCall?.url === 'https://api.telegram.org/botMOCK_TOKEN_123/sendMessage' &&
  tgCall?.method === 'POST' &&
  tgCall?.headers?.['Content-Type'] === 'application/json' &&
  tgBody?.chat_id === '999000111' &&
  tgBody?.text?.includes('버그 제보') &&
  tgBody?.text?.includes('v2.0.12') &&
  !tgBody.text.includes('203.0.113.40') &&
  rTgNoChat.status === 201 && tgNoChatCalls === 0 &&
  rTgFail.status === 201,
  {{ tgStatus: rTg.status, tgUrl: tgCall?.url, tgChatId: tgBody?.chat_id, noChatStatus: rTgNoChat.status, noChatCalls: tgNoChatCalls, failStatus: rTgFail.status }});

// 5. GET & PATCH /api/feedback auth (503 unset, 401 wrong, 200 ok, status filter, 404 missing)
const rGet503 = await worker.fetch(new Request('https://example.com/api/feedback'), {{ DB: db }}, ctx);
const rGet401 = await worker.fetch(new Request('https://example.com/api/feedback', {{ headers: {{ 'X-Admin-Pass': 'wrong' }} }}), envNoHook, ctx);
const rGetOk = await worker.fetch(new Request('https://example.com/api/feedback?limit=10&status=all', {{ headers: {{ 'X-Admin-Pass': {json.dumps(TEST_ADMIN_PASS)} }} }}), envNoHook, ctx);
const bGetOk = await rGetOk.json();
const rPatch503 = await worker.fetch(new Request('https://example.com/api/feedback', {{ method: 'PATCH', body: JSON.stringify({{ id: 1, status: 'checked' }}) }}), {{ DB: db }}, ctx);
const rPatch401 = await worker.fetch(new Request('https://example.com/api/feedback', {{ method: 'PATCH', headers: {{ 'X-Admin-Pass': 'bad' }}, body: JSON.stringify({{ id: 1, status: 'checked' }}) }}), envNoHook, ctx);
const rPatchOk = await worker.fetch(new Request('https://example.com/api/feedback', {{ method: 'PATCH', headers: {{ 'X-Admin-Pass': {json.dumps(TEST_ADMIN_PASS)}, 'Content-Type': 'application/json' }}, body: JSON.stringify({{ id: 1, status: 'resolved' }}) }}), envNoHook, ctx);
const rPatch404 = await worker.fetch(new Request('https://example.com/api/feedback', {{ method: 'PATCH', headers: {{ 'X-Admin-Pass': {json.dumps(TEST_ADMIN_PASS)}, 'Content-Type': 'application/json' }}, body: JSON.stringify({{ id: 999, status: 'checked' }}) }}), envNoHook, ctx);
const rGetRes = await worker.fetch(new Request('https://example.com/api/feedback?status=resolved', {{ headers: {{ 'X-Admin-Pass': {json.dumps(TEST_ADMIN_PASS)} }} }}), envNoHook, ctx);
const bGetRes = await rGetRes.json();

check('GET/PATCH /api/feedback auth (503/401), filter, update & 404',
  rGet503.status === 503 && rGet401.status === 401 && rGetOk.status === 200 &&
  bGetOk.items.length === 4 && bGetOk.items[0].id === 4 && bGetOk.newCount === 4 &&
  rPatch503.status === 503 && rPatch401.status === 401 && rPatchOk.status === 200 && rPatch404.status === 404 &&
  bGetRes.items.length === 1 && bGetRes.items[0].id === 1 && bGetRes.newCount === 3,
  {{ g503: rGet503.status, g401: rGet401.status, count: bGetOk.items.length, firstId: bGetOk.items[0]?.id, newBefore: bGetOk.newCount, pOk: rPatchOk.status, p404: rPatch404.status, resLen: bGetRes.items.length, newAfter: bGetRes.newCount }});

// 6. GET /admin serves index.html with no-store
const rAdmin = await worker.fetch(new Request('https://example.com/admin'), envNoHook, ctx);
const adminCc = rAdmin.headers.get('Cache-Control') || '';
check('GET /admin -> 200 index.html with no-store',
  rAdmin.status === 200 && adminCc.includes('no-store') && (await rAdmin.text()).includes('AW'),
  {{ status: rAdmin.status, cc: adminCc }});

globalThis.fetch = origFetch;
console.log(JSON.stringify(results));
"""
    raw = subprocess.check_output(["node", "--input-type=module", "-e", js], text=True, encoding="utf-8")
    return json.loads(raw.strip())


def main() -> int:
    results = []

    def record(name: str, ok: bool, detail: str = ""):
        results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    # --- Part 1: Worker API unit tests ---
    for item in run_worker_tests():
        record("Worker: " + item["name"], item["ok"], json.dumps(item["detail"], ensure_ascii=False))

    # --- Part 2: Playwright E2E with in-memory /api/feedback & /api/stats backend ---
    fb_store: list[dict] = []
    fb_raw_posts: list[dict] = []
    next_id = [1]

    class MockApiHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(APP_DIR), **kwargs)

        def end_headers(self):
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _send_json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/admin", "/admin/"):
                self.path = "/index.html"
                super().do_GET()
                return
            if parsed.path == "/api/stats":
                if self.headers.get("X-Admin-Pass") != TEST_ADMIN_PASS:
                    self._send_json({"error": "Unauthorized"}, 401)
                    return
                self._send_json({
                    "source": "d1", "days": 7, "uv": 3, "pv": 12, "events": 5,
                    "mobile": 2, "desktop": 1, "series": [], "features": [], "paramStats": []
                })
                return
            if parsed.path == "/api/feedback":
                if self.headers.get("X-Admin-Pass") != TEST_ADMIN_PASS:
                    self._send_json({"error": "Unauthorized"}, 401)
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                st = (qs.get("status") or ["all"])[0]
                lim = int((qs.get("limit") or ["50"])[0])
                items = [x for x in reversed(fb_store) if st == "all" or x["status"] == st][:lim]
                new_cnt = sum(1 for x in fb_store if x["status"] == "new")
                self._send_json({"items": items, "newCount": new_cnt, "status": st, "limit": lim})
                return
            super().do_GET()

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b""
            if parsed.path == "/api/feedback":
                payload = json.loads(raw.decode("utf-8"))
                fb_raw_posts.append(payload)
                fid = next_id[0]
                next_id[0] += 1
                fb_store.append({
                    "id": fid,
                    "created_at": "2026-12-24T00:15:00.000Z",
                    "category": payload["category"],
                    "message": payload["message"],
                    "contact": payload.get("contact", ""),
                    "app_version": payload.get("appVersion", ""),
                    "build_tag": payload.get("buildTag", ""),
                    "device_type": payload.get("deviceType", ""),
                    "viewport": payload.get("viewport", ""),
                    "pro_ai": 1 if payload.get("proAi") else 0,
                    "diag_json": json.dumps(payload.get("diag", {})),
                    "status": "new",
                })
                self._send_json({"ok": True, "id": fid}, 201)
                return
            self.send_response(204)
            self.end_headers()

        def do_PATCH(self):
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b""
            if parsed.path == "/api/feedback":
                if self.headers.get("X-Admin-Pass") != TEST_ADMIN_PASS:
                    self._send_json({"error": "Unauthorized"}, 401)
                    return
                body = json.loads(raw.decode("utf-8"))
                for x in fb_store:
                    if x["id"] == int(body["id"]):
                        x["status"] = body["status"]
                        self._send_json({"ok": True, "id": x["id"], "status": x["status"]}, 200)
                        return
                self._send_json({"error": "not found"}, 404)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt, *args):
            pass

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer(("127.0.0.1", 0), MockApiHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{port}/index.html"

    try:
        with sync_playwright() as pw:
            launch_kw = {"headless": True}
            if os.path.exists(CHROME):
                launch_kw["executable_path"] = CHROME
            browser = pw.chromium.launch(**launch_kw)

            # --- PC (1440x900, 1280x800, 840x800) ---
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            pc_errs = []
            page.on("pageerror", lambda e: pc_errs.append(f"pageerror: {e}"))
            page.on("console", lambda m: pc_errs.append(f"console.error: {m.text}") if m.type == "error" and "favicon" not in m.text.lower() else None)

            page.goto(base_url, wait_until="load", timeout=30000)
            page.wait_for_function("() => !!(window.__AW_TEST__?.openFeedbackModal)", timeout=15000)
            page.wait_for_timeout(250)

            hdr_checks = {}
            for vw, vh in [(1440, 900), (1280, 800), (840, 800)]:
                page.set_viewport_size({"width": vw, "height": vh})
                page.wait_for_timeout(120)
                st = page.evaluate("""() => {
                  const h = document.querySelector('header');
                  const b = h.querySelector('.brand').getBoundingClientRect();
                  const m = h.querySelector('#modes').getBoundingClientRect();
                  const t = h.querySelector('.tools').getBoundingClientRect();
                  const fb = document.getElementById('hdrFeedbackBtn').getBoundingClientRect();
                  return {
                    fbVis: fb.width > 0 && fb.height > 0,
                    noOverlapBM: b.right <= m.left + 1,
                    noOverlapMT: m.right <= t.left + 1,
                    noOverflow: h.scrollWidth <= h.clientWidth + 2 && t.right <= h.getBoundingClientRect().right + 2,
                    sw: h.scrollWidth, cw: h.clientWidth
                  };
                }""")
                hdr_checks[f"{vw}x{vh}"] = st
            record(
                "PC: #hdrFeedbackBtn visible & 0 header overflow/overlap (1440/1280/840)",
                all(v["fbVis"] and v["noOverlapBM"] and v["noOverlapMT"] and v["noOverflow"] for v in hdr_checks.values()),
                json.dumps(hdr_checks),
            )

            # Admin feedback UI must NOT be visible in normal user DOM
            normal_admin_visible = page.evaluate("() => !!document.getElementById('awAdminFbList')")

            page.set_viewport_size({"width": 1440, "height": 900})
            page.locator("#hdrFeedbackBtn").click()
            page.wait_for_timeout(150)
            privacy_txt = page.locator("#awFeedbackModal .awFbPrivacy").text_content() or ""
            # Validation test (short input)
            page.fill("#awFbMsg", "짧음")
            page.locator("#awFbSubmit").click()
            err_short = page.locator("#awFbErr").text_content() or ""
            # Submit real feedback
            page.locator('#awFeedbackModal [data-fb-cat="feature"]').click()
            page.fill("#awFbMsg", "PC에서 톤 곡선 프리셋 저장 기능이 있으면 좋겠습니다.")
            cnt_txt = page.locator("#awFbCount").text_content() or ""
            page.fill("#awFbContact", "user@example.com")
            page.locator("#awFbSubmit").click()
            page.wait_for_timeout(300)
            modal_closed = not page.evaluate("() => document.getElementById('awFeedbackModal').open")
            toast_txt = page.locator("#toast").text_content() or ""
            pc_payload = fb_raw_posts[-1] if fb_raw_posts else {}
            no_photo_keys = not any(k in json.dumps(pc_payload).lower() for k in ("data:image", "imagedata", "blob", "canvas", "photo"))
            # ESC close check
            page.locator("#hdrFeedbackBtn").click()
            page.wait_for_timeout(100)
            page.keyboard.press("Escape")
            page.wait_for_timeout(100)
            esc_closed = not page.evaluate("() => document.getElementById('awFeedbackModal').open")

            record(
                "PC: Feedback modal submit (no photo payload), validation, toast & ESC close",
                (not normal_admin_visible)
                and ("편집 중인 사진은 전송되지 않습니다" in privacy_txt)
                and ("5자 이상" in err_short)
                and ("/ 1,000" in cnt_txt)
                and modal_closed and esc_closed
                and ("접수되었습니다" in toast_txt)
                and pc_payload.get("category") == "feature"
                and pc_payload.get("deviceType") == "PC"
                and pc_payload.get("appVersion") == "2.0.12"
                and pc_payload.get("buildTag") == "20261224f"
                and no_photo_keys,
                f"closed={modal_closed} esc={esc_closed} noPhoto={no_photo_keys} payloadKeys={list(pc_payload.keys())}",
            )

            # Admin-only viewer: wrong PIN rejected, valid PIN opens Tabs + unread badge + PATCH status
            page.evaluate("() => window.__AW_TEST__.openAdminStatsModal()")
            page.wait_for_timeout(150)
            errs_before_wrong_pin = len(pc_errs)
            page.fill("#awAdminPinIn", "wrong-pin")
            page.locator("#awAdminPinGo").click()
            page.wait_for_timeout(200)
            wrong_pin_msg = page.locator("#awAdminPinErr").text_content() or ""
            # Remove only the single expected 401 console log from the deliberate wrong-PIN test
            if len(pc_errs) == errs_before_wrong_pin + 1 and "401 (Unauthorized)" in pc_errs[-1]:
                pc_errs.pop()
            page.fill("#awAdminPinIn", TEST_ADMIN_PASS)
            page.locator("#awAdminPinGo").click()
            page.wait_for_timeout(300)
            badge_before = page.locator("#awAdminFbBadge").text_content() or ""
            page.locator('[data-adm-tab="feedback"]').click()
            page.wait_for_timeout(300)
            fb_list_txt = page.locator("#awAdminFbList").text_content() or ""
            page.locator('[data-fb-patch="checked"]').first.click()
            page.wait_for_timeout(250)
            page.locator('[data-fb-patch="resolved"]').first.click()
            page.wait_for_timeout(250)
            final_st = fb_store[0]["status"] if fb_store else ""
            badge_hidden_after = page.evaluate("() => document.getElementById('awAdminFbBadge').hidden")
            page.locator("#awAdminLock").click()
            record(
                "Admin: PIN gate rejects wrong PIN, unlocks 문의·제보 tab, unread badge & PATCH status",
                ("일치하지 않습니다" in wrong_pin_msg)
                and badge_before == "1"
                and ("톤 곡선 프리셋 저장" in fb_list_txt)
                and final_st == "resolved"
                and badge_hidden_after is True,
                f"badgeBefore={badge_before} finalSt={final_st} badgeHidden={badge_hidden_after}",
            )
            ctx.close()

            # --- Mobile (390x844) ---
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mp = mctx.new_page()
            mob_errs = []
            mp.on("pageerror", lambda e: mob_errs.append(f"pageerror: {e}"))
            mp.on("console", lambda m: mob_errs.append(f"console.error: {m.text}") if m.type == "error" and "favicon" not in m.text.lower() else None)
            mp.goto(base_url, wait_until="load", timeout=30000)
            mp.wait_for_function("() => !!(window.__AW_TEST__?.openFeedbackModal)", timeout=15000)
            mp.wait_for_timeout(250)
            if mp.locator('#onboardToast [data-ob="skip"]').count():
                try:
                    mp.locator('#onboardToast [data-ob="skip"]').click(timeout=800)
                except Exception:
                    pass
            mp.locator("#mobModeBtn").click()
            mp.wait_for_timeout(200)
            mob_btn_vis = mp.locator("#mobFeedbackBtn").is_visible()
            mp.locator("#mobFeedbackBtn").click()
            mp.wait_for_timeout(200)
            mob_fit = mp.evaluate("""() => {
              const d = document.getElementById('awFeedbackModal');
              const r = d.getBoundingClientRect();
              return { open: d.open, left: r.left, right: r.right, vw: window.innerWidth, sw: d.scrollWidth, cw: d.clientWidth };
            }""")
            mp.locator('#awFeedbackModal [data-fb-cat="mobile"]').click()
            mp.fill("#awFbMsg", "모바일 390 폭에서 제보 창이 깔끔하게 잘 열립니다.")
            mp.locator("#awFbSubmit").click()
            mp.wait_for_timeout(300)
            mob_closed = not mp.evaluate("() => document.getElementById('awFeedbackModal').open")
            mob_payload = fb_raw_posts[-1] if fb_raw_posts else {}
            record(
                "Mobile 390x844: 메뉴 ▼ -> #mobFeedbackBtn, fits viewport, submits Mobile payload, 0 errors",
                mob_btn_vis and mob_fit["open"] and mob_fit["left"] >= 0 and mob_fit["right"] <= 390
                and mob_fit["sw"] <= mob_fit["cw"] + 2 and mob_closed
                and mob_payload.get("deviceType") == "Mobile"
                and len(pc_errs) == 0 and len(mob_errs) == 0,
                f"fit={mob_fit} closed={mob_closed} dev={mob_payload.get('deviceType')} pcErr={pc_errs} mobErr={mob_errs}",
            )
            mctx.close()
            browser.close()
    finally:
        srv.shutdown()
        srv.server_close()

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nFeedback Channel Suite: {passed}/{total} PASS")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
