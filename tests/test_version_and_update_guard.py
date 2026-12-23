"""CI guard & real-Chrome test for build/cache sync and automatic update prompt.

Checks:
1. Static sync guard: version.json 'build' matches window.__AW_BUILD__, #awVerTap, and ALL 17
   ./engine/*.js?v=<build> script tags in index.html; _headers enforces no-store on /, /index.html, /version.json.
2. Same build: checkAppUpdate(true) returns 'up-to-date' and keeps #awUpdateBar hidden (no false alarm).
3. Newer remote build: checkAppUpdate(true) detects mismatch, displays #awUpdateBar with version & note,
   '나중에' dismisses cleanly, and applyAppUpdate(..., dryRun=true) returns cache-bypass ?_v=<remoteBuild>.
4. Script mismatch detection: when an engine export is missing (simulating stale partial cache),
   checkAppUpdate() immediately opens #awUpdateBar with cache-update warning.
5. Mobile 390x844 #awUpdateBar fits viewport without clipping & 0 JS/console errors across Desktop/Mobile.
"""

import http.server
import json
import re
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def check_static_sync():
    vj = json.loads((APP_DIR / "version.json").read_text(encoding="utf-8"))
    build = str(vj.get("build", "")).strip()
    html = (APP_DIR / "index.html").read_text(encoding="utf-8")
    headers = (APP_DIR / "_headers").read_text(encoding="utf-8")

    m_win = re.search(r"window\.__AW_BUILD__\s*=\s*'([^']+)'", html)
    win_build = m_win.group(1) if m_win else ""
    scripts = re.findall(r'<script\s+src="\./engine/([^"?]+)(?:\?v=([^"]+))?"></script>', html)
    all_scripts_match = len(scripts) >= 17 and all(v == build for _, v in scripts)
    ver_tap_ok = f"(build {build})" in html
    hdr_ok = (
        "/\n  Cache-Control: no-cache, no-store, must-revalidate" in headers
        and "/index.html\n  Cache-Control: no-cache, no-store, must-revalidate" in headers
        and "/version.json\n  Cache-Control: no-cache, no-store, must-revalidate" in headers
        and "/engine/*\n  Cross-Origin-Resource-Policy: same-origin" in headers
    )
    ok = bool(build) and win_build == build and all_scripts_match and ver_tap_ok and hdr_ok
    return ok, {
        "build": build,
        "win_build": win_build,
        "scriptCount": len(scripts),
        "allScriptsMatch": all_scripts_match,
        "verTapOk": ver_tap_ok,
        "hdrOk": hdr_ok,
    }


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

    # [1] Static sync guard
    st_ok, st_info = check_static_sync()
    record("[1/5] Static build sync (version.json, index.html, 17 scripts, _headers)", st_ok, str(st_info))

    override_version = {"payload": None}

    class UpdateHandler(http.server.SimpleHTTPRequestHandler):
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
            if self.path.startswith("/version.json") and override_version["payload"] is not None:
                body = json.dumps(override_version["payload"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def log_message(self, format, *args):
            pass

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer(("127.0.0.1", 0), UpdateHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/index.html"

    js_err, con_err = [], []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)

            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda e: js_err.append(str(e)))
            page.on("console", lambda m: con_err.append(m.text) if m.type == "error" else None)

            # Test ?_v= clean-up on boot as well
            page.goto(url + "?_v=old123", wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.checkAppUpdate", timeout=20000)
            page.wait_for_timeout(300)

            # [2] Same build -> up-to-date, banner hidden, ?_v= cleaned from URL
            r2 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const res = await T.checkAppUpdate(true);
              const el = document.getElementById('awUpdateBar');
              return { res, hidden: el.hidden, hrefHasV: location.search.includes('_v='), mismatch: T._awHasScriptMismatch() };
            }""")
            ok2 = r2["res"]["status"] == "up-to-date" and r2["hidden"] is True and r2["hrefHasV"] is False and r2["mismatch"] is False
            record("[2/5] Matching build stays up-to-date (banner hidden, ?_v cleaned)", ok2, str(r2))

            # [3] Newer remote build -> banner shows, dismiss works, applyAppUpdate dryRun appends ?_v=
            override_version["payload"] = {
                "version": "2.0.2",
                "build": "20261224z",
                "note": "테스트용 최신 업데이트"
            }
            r3 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const res = await T.checkAppUpdate(true);
              const el = document.getElementById('awUpdateBar');
              const vis = !el.hidden;
              const txt = el.textContent || '';
              const nextUrl = await T.applyAppUpdate('20261224z', true);
              el.querySelector('[data-up="later"]')?.click();
              const hiddenAfterLater = el.hidden;
              return { res, vis, hasVer: txt.includes('2.0.2'), hasNote: txt.includes('테스트용 최신 업데이트'), nextUrl, hiddenAfterLater };
            }""")
            ok3 = (
                r3["res"]["status"] == "update-available"
                and r3["vis"] is True
                and r3["hasVer"] is True
                and r3["hasNote"] is True
                and "_v=20261224z" in r3["nextUrl"]
                and r3["hiddenAfterLater"] is True
            )
            record("[3/5] Newer build shows update prompt, dismisses, and builds ?_v URL", ok3, str(r3))
            override_version["payload"] = None

            # [4] Partial cache mismatch -> immediate mismatch prompt
            r4 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const origFn = window.AWEngine.PhotoAnalysisCache.normalizeFaceList;
              delete window.AWEngine.PhotoAnalysisCache.normalizeFaceList;
              const res = await T.checkAppUpdate(true);
              const el = document.getElementById('awUpdateBar');
              const vis = !el.hidden;
              const txt = el.textContent || '';
              window.AWEngine.PhotoAnalysisCache.normalizeFaceList = origFn;
              T.hideUpdateBanner();
              return { res, vis, hasMismatchTitle: txt.includes('캐시 업데이트가 필요합니다') };
            }""")
            ok4 = r4["res"]["status"] == "mismatch" and r4["vis"] is True and r4["hasMismatchTitle"] is True
            record("[4/5] Partial script cache mismatch triggers cache-update prompt", ok4, str(r4))
            ctx.close()

            # [5] Mobile 390x844 banner layout & Settings button + 0 errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844})
            mp = mctx.new_page()
            m_js, m_con = [], []
            mp.on("pageerror", lambda e: m_js.append(str(e)))
            mp.on("console", lambda m: m_con.append(m.text) if m.type == "error" else None)
            mp.goto(url, wait_until="domcontentloaded", timeout=30000)
            mp.wait_for_function("() => !!window.__AW_TEST__?.showUpdateBanner", timeout=20000)
            r5 = mp.evaluate("""() => {
              const T = window.__AW_TEST__;
              T.showUpdateBanner({ version: '2.0.2', build: '20261224z', note: '모바일 업데이트 안내 테스트', force: true });
              const el = document.getElementById('awUpdateBar');
              const r = el.getBoundingClientRect();
              T.hideUpdateBanner();
              document.querySelector('[data-act="settings"]')?.click();
              const hasSetBtn = !!document.querySelector('[data-set-act="checkUpdate"]');
              return { left: r.left, right: r.right, top: r.top, vw: window.innerWidth, hasSetBtn };
            }""")
            ok5 = (
                r5["left"] >= 0
                and r5["right"] <= r5["vw"]
                and r5["hasSetBtn"] is True
                and len(js_err) == 0 and len(con_err) == 0
                and len(m_js) == 0 and len(m_con) == 0
            )
            record("[5/5] Mobile 390x844 update banner fits + Settings checkUpdate + 0 errors", ok5, f"{r5} pcErr={len(js_err)}/{len(con_err)} mobErr={len(m_js)}/{len(m_con)}")
            mctx.close()
            browser.close()
    finally:
        srv.shutdown()

    print(f"\nVersion & Update Guard Suite: {passed}/{passed + failed} PASS")
    raise SystemExit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
