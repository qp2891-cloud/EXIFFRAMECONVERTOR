"""Automated tests for client-side and Cloudflare Worker /api/track filtering.

Checks:
1. Worker (worker.js) blocks empty UA and bot/automation UAs (HeadlessChrome, Playwright,
   Puppeteer, Googlebot, curl, python-requests, crawler, spider) with 204 & 0 D1 writes.
2. Worker (worker.js) allows real Desktop Chrome & Mobile SamsungBrowser/Safari UAs to write D1.
3. Client-side awTrack blocks requests on 127.0.0.1 / HeadlessChrome / webdriver (0 /api/track hits).
4. Client-side ?notrack=1 persists localStorage.aw_notrack='1', reload keeps it, ?notrack=0 clears it.
5. Admin Stats modal toggle (#awAdminNoTrackChk) exists strictly inside Admin Stats modal
   (NOT in openSettingsDialog) and toggles aw_notrack cleanly with 0 JS/console errors.
"""

import http.server
import json
import socketserver
import subprocess
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
WORKER_JS = APP_DIR / "worker.js"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def run_worker_unit_test():
    worker_url = WORKER_JS.as_uri()
    js = f"""
import worker from {json.dumps(worker_url)};

function makeEnv() {{
  let calls = 0;
  const stmts = [];
  const DB = {{
    prepare(sql) {{
      return {{
        sql,
        bind(...args) {{
          return {{ sql, args }};
        }}
      }};
    }},
    async batch(list) {{
      calls += list.length;
      stmts.push(...list.map(x => x.sql));
      return list.map(() => ({{ success: true }}));
    }}
  }};
  return {{ env: {{ DB }}, getCalls: () => calls, getStmts: () => stmts }};
}}

const cases = [
  ['empty-ua', '', false],
  ['headless-chrome', 'Mozilla/5.0 (Windows NT 10.0) HeadlessChrome/131.0.0.0 Safari/537.36', false],
  ['playwright', 'Playwright/1.49.0', false],
  ['puppeteer', 'Mozilla/5.0 Puppeteer', false],
  ['googlebot', 'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)', false],
  ['curl', 'curl/8.5.0', false],
  ['python', 'python-requests/2.31.0', false],
  ['crawler', 'MyCoolCrawler/1.0', false],
  ['spider', 'FastSpider/2.0', false],
  ['desktop-chrome', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36', true],
  ['samsung-mobile', 'Mozilla/5.0 (Linux; Android 14; SM-S928N) AppleWebKit/537.36 (KHTML, like Gecko) SamsungBrowser/27.0 Chrome/125.0.0.0 Mobile Safari/537.36', true],
  ['ios-safari', 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1', true]
];

const results = [];
for (const [label, ua, expectWrite] of cases) {{
  const m = makeEnv();
  const headers = {{ 'Content-Type': 'application/json' }};
  if (ua) headers['User-Agent'] = ua;
  const req = new Request('https://aperture-world1.aperturecreative.workers.dev/api/track', {{
    method: 'POST',
    headers,
    body: JSON.stringify({{ ev: 'visit', cid: 'testcid', dev: 'desktop', day: '2026-12-23' }})
  }});
  const resp = await worker.fetch(req, m.env);
  const wrote = m.getCalls() > 0;
  const ok = resp.status === 204 && wrote === expectWrite;
  results.push({{ label, status: resp.status, calls: m.getCalls(), ok }});
}}
console.log(JSON.stringify(results));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def main():
    passed = 0
    failed = 0

    def record(name, ok, detail=""):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))

    # [1] & [2] Worker unit tests
    w_res = run_worker_unit_test()
    blocked_res = [r for r in w_res if r["label"] not in ("desktop-chrome", "samsung-mobile", "ios-safari")]
    allowed_res = [r for r in w_res if r["label"] in ("desktop-chrome", "samsung-mobile", "ios-safari")]
    record(
        "[1/5] Worker blocks empty/bot/automation UAs (0 D1 writes)",
        all(r["ok"] for r in blocked_res),
        f"{sum(r['ok'] for r in blocked_res)}/{len(blocked_res)} blocked",
    )
    record(
        "[2/5] Worker allows real Chrome/Samsung/Safari UAs (D1 writes)",
        all(r["ok"] for r in allowed_res),
        str([(r["label"], r["calls"]) for r in allowed_res]),
    )

    # Start local static server that records any /api/track hits
    track_hits = []

    class TrackHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(APP_DIR), **kwargs)

        def end_headers(self):
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            super().end_headers()

        def do_POST(self):
            if self.path.startswith("/api/track"):
                track_hits.append(self.path)
            self.send_response(204)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer(("127.0.0.1", 0), TrackHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/index.html"

    js_err, con_err = [], []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
            ctx = browser.new_context(viewport={"width": 1280, "height": 800})
            page = ctx.new_page()
            page.on("pageerror", lambda e: js_err.append(str(e)))
            page.on("console", lambda m: con_err.append(m.text) if m.type == "error" else None)

            # [3] Auto-block on 127.0.0.1 / HeadlessChrome / webdriver
            page.goto(base, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.awTrack", timeout=20000)
            page.wait_for_timeout(900)
            blocked_client = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              T.awTrack('visit');
              T.awTrack('export');
              return { blocked: T._awShouldBlockTrack(), webdriver: !!navigator.webdriver, host: location.hostname };
            }""")
            page.wait_for_timeout(300)
            record(
                "[3/5] Client blocks /api/track on localhost/webdriver/HeadlessChrome",
                blocked_client["blocked"] is True and len(track_hits) == 0,
                f"{blocked_client}, hits={len(track_hits)}",
            )

            # [4] ?notrack=1 persists, reload keeps, ?notrack=0 clears
            page.goto(base + "?notrack=1", wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?._awIsNoTrack", timeout=20000)
            v1 = page.evaluate("() => ({ raw: localStorage.getItem('aw_notrack'), fn: window.__AW_TEST__._awIsNoTrack() })")
            page.goto(base, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?._awIsNoTrack", timeout=20000)
            v2 = page.evaluate("() => ({ raw: localStorage.getItem('aw_notrack'), fn: window.__AW_TEST__._awIsNoTrack() })")
            page.goto(base + "?notrack=0", wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?._awIsNoTrack", timeout=20000)
            v3 = page.evaluate("() => ({ raw: localStorage.getItem('aw_notrack'), fn: window.__AW_TEST__._awIsNoTrack() })")
            record(
                "[4/5] Query ?notrack=1 persists across reload and ?notrack=0 clears",
                v1["raw"] == "1" and v1["fn"] is True and v2["raw"] == "1" and v2["fn"] is True and v3["raw"] is None and v3["fn"] is False,
                f"set={v1}, reload={v2}, clear={v3}",
            )

            # [5] Toggle hidden in Settings, visible & working inside Admin Stats modal
            tog = page.evaluate("""() => {
              document.querySelector('[data-act="settings"]')?.click();
              const inSettings = !!document.getElementById('awAdminNoTrackChk');
              window.__AW_TEST__.paintAdminStatsData({
                source: 'local', days: 7, uv: 0, pv: 0, events: 0, mobile: 0, desktop: 0,
                series: [], features: [], paramStats: []
              });
              const chk = document.getElementById('awAdminNoTrackChk');
              const inAdmin = !!chk;
              const init = chk ? chk.checked : null;
              if (chk) { chk.checked = true; chk.dispatchEvent(new Event('change')); }
              const afterOn = localStorage.getItem('aw_notrack');
              if (chk) { chk.checked = false; chk.dispatchEvent(new Event('change')); }
              const afterOff = localStorage.getItem('aw_notrack');
              return { inSettings, inAdmin, init, afterOn, afterOff };
            }""")
            record(
                "[5/5] Toggle hidden in Settings, active in Admin Stats modal, 0 JS/console errors",
                (not tog["inSettings"]) and tog["inAdmin"] and tog["afterOn"] == "1" and tog["afterOff"] is None and len(js_err) == 0 and len(con_err) == 0,
                f"{tog}, jsErr={len(js_err)}, conErr={len(con_err)}",
            )

            ctx.close()
            browser.close()
    finally:
        srv.shutdown()

    print(f"\nAnalytics Filtering Suite: {passed}/{passed + failed} PASS")
    raise SystemExit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
