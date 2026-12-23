"""Regression test for P0 478-landmark face-list corruption, blank canvas guard,
stale mc cache invalidation on pro toggle, and adaptive #awRenderBusy commit UI.

Checks:
1. PhotoAnalysisCache.getLandmarks() wraps a 1D 478-point p.cmLm into a 1-face 2D array (never 478 faces!)
   and keeps #preview rendered (width > 100) with <= 3 .faceSelPill elements.
2. Corrupted p.cmLms (1D 478 points) is automatically healed in normalizeFaceList, getActiveFaceLandmarks,
   and faceSelectorBarHtml (selectedFaceIdx reset to -1 if out of bounds).
3. setParseMode(true) invalidates PhotoAnalysisCache 'mc' entry so multi-class recomputes cleanly.
4. Adaptive #awRenderBusy pill stays hidden on fast commits (_lastFullPaintMs=15, g.exp), shows on slow/heavy
   commits (_lastFullPaintMs=250 or faceLightIn / prDeShineIn), and hides automatically after commit completes.
5. Zero JS/console errors on Desktop (1440x900) and Mobile (390x844).
"""

import http.server
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

APP_DIR = str(Path(__file__).resolve().parents[1])
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=APP_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def do_POST(self):
        self.send_response(204)
        self.end_headers()

    def log_message(self, format, *args):
        pass


class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    srv = ThreadedServer(("127.0.0.1", 0), QuietHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/index.html"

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

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)

            # Desktop checks
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            js_err, con_err = [], []
            page.on("pageerror", lambda e: js_err.append(str(e)))
            page.on("console", lambda m: con_err.append(m.text) if m.type == "error" else None)

            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.normalizeFaceList && window.__AW_TEST__.preview.width > 100", timeout=20000)
            page.wait_for_timeout(400)

            # [1] Reproduce exact 478-face bug path
            r1 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const PAC = window.AWEngine.PhotoAnalysisCache;
              const p = T.photo();
              const face478 = Array.from({ length: 478 }, (_, i) => ({ x: 0.4 + (i % 10) * 0.02, y: 0.3 + Math.floor(i / 50) * 0.02, z: 0 }));
              p.cmLm = face478;
              p.cmLms = null;
              p.selectedFaceIdx = -1;
              PAC.invalidate(p.id);
              const lms = await PAC.getLandmarks(p, async () => [face478]);
              T.paint(true);
              const prevW = T.preview.width;
              const html = T.faceSelectorBarHtml(p);
              const pillMatches = (html.match(/class="faceSelPill/g) || []).length;
              return {
                lmsLen: lms?.length,
                pCmLmsLen: p.cmLms?.length,
                pCmLmLen: p.cmLm?.length,
                prevW,
                pillMatches,
                has478Label: html.includes('(478)')
              };
            }""")
            ok1 = (
                r1["lmsLen"] == 1
                and r1["pCmLmsLen"] == 1
                and r1["pCmLmLen"] == 478
                and r1["prevW"] > 100
                and r1["pillMatches"] <= 3
                and not r1["has478Label"]
            )
            record("[1/6] 478-landmark p.cmLm never turns into 478 faces", ok1, str(r1))

            # [2] Auto-heal corrupted p.cmLms (1D 478 points) + out-of-bounds selectedFaceIdx
            r2 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const bad = Array.from({ length: 478 }, (_, i) => ({ x: 0.45 + (i % 5) * 0.01, y: 0.4, z: 0 }));
              p.cmLms = bad;
              p.cmLm = bad;
              p.selectedFaceIdx = 42;
              const act = T.getActiveFaceLandmarks(p);
              const html = T.faceSelectorBarHtml(p);
              const norm = T.normalizeFaceList(bad);
              const normBadObj = T.normalizeFaceList([null, { foo: 1 }]);
              return {
                actLen: act?.length,
                healedLen: p.cmLms?.length,
                selIdxAfter: p.selectedFaceIdx,
                normLen: norm?.length,
                normBadObj,
                has478: html.includes('(478)'),
                has1: html.includes('전체 (1)')
              };
            }""")
            ok2 = (
                r2["actLen"] == 1
                and r2["healedLen"] == 1
                and r2["selIdxAfter"] == -1
                and r2["normLen"] == 1
                and r2["normBadObj"] is None
                and not r2["has478"]
                and r2["has1"]
            )
            record("[2/6] Corrupted 1D p.cmLms auto-heals & resets selectedFaceIdx", ok2, str(r2))

            # [3] Stale mc cache invalidation on setParseMode(true/false)
            r3 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const PAC = window.AWEngine.PhotoAnalysisCache;
              const p = T.photo();
              PAC.invalidate(p.id, 'mc');
              p.cmMc = null;
              let calls = 0;
              await PAC.getMultiClass(p, async () => { calls++; return { w: 4, h: 4, pro: false }; });
              const c1 = calls;
              T.setParseMode(true);
              await PAC.getMultiClass(p, async () => { calls++; return { w: 4, h: 4, pro: true }; });
              const c2 = calls;
              T.setParseMode(false);
              return { c1, c2 };
            }""")
            ok3 = r3["c1"] == 1 and r3["c2"] == 2
            record("[3/6] setParseMode invalidates PhotoAnalysisCache 'mc' entry", ok3, str(r3))

            # [4] Adaptive #awRenderBusy loading UI (fast vs slow commits)
            r4 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const el = document.getElementById('awRenderBusy');
              T.setLastFullPaintMs(15);
              const fastLikely = T.isSlowCommitLikely('g.exp');
              const fastDidBusy = T.commitPaintWithBusy('g.exp');
              const fastHidden = el.hidden;

              const heavySliderLikely = T.isSlowCommitLikely('faceLightIn');
              T.setLastFullPaintMs(260);
              const slowLikely = T.isSlowCommitLikely('g.exp');
              const slowDidBusy = T.commitPaintWithBusy('g.exp', '고화질 반영 중…');
              const visDuring = !el.hidden;
              const txtDuring = document.getElementById('awRenderBusyTxt')?.textContent;
              await new Promise(r => requestAnimationFrame(() => setTimeout(r, 80)));
              const hiddenAfter = el.hidden;
              T.setLastFullPaintMs(0);
              return { fastLikely, fastDidBusy, fastHidden, heavySliderLikely, slowLikely, slowDidBusy, visDuring, txtDuring, hiddenAfter };
            }""")
            ok4 = (
                r4["fastLikely"] is False
                and r4["fastDidBusy"] is False
                and r4["fastHidden"] is True
                and r4["heavySliderLikely"] is True
                and r4["slowLikely"] is True
                and r4["slowDidBusy"] is True
                and r4["visDuring"] is True
                and "반영 중" in (r4["txtDuring"] or "")
                and r4["hiddenAfter"] is True
            )
            record("[4/6] Adaptive #awRenderBusy pill skips fast, shows/hides on slow commit", ok4, str(r4))
            ctx.close()

            # [5] Mobile 390x844 check + zero JS/console errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844})
            mp = mctx.new_page()
            m_js, m_con = [], []
            mp.on("pageerror", lambda e: m_js.append(str(e)))
            mp.on("console", lambda m: m_con.append(m.text) if m.type == "error" else None)
            mp.goto(url, wait_until="domcontentloaded", timeout=30000)
            mp.wait_for_function("() => !!window.__AW_TEST__?.showRenderBusy && window.__AW_TEST__.preview.width > 100", timeout=20000)
            m_info = mp.evaluate("""() => {
              const T = window.__AW_TEST__;
              T.showRenderBusy('고화질 반영 중…');
              const el = document.getElementById('awRenderBusy');
              const r = el.getBoundingClientRect();
              const vis = !el.hidden;
              T.hideRenderBusy();
              return { vis, left: r.left, right: r.right, vw: window.innerWidth, hiddenAfter: el.hidden };
            }""")
            ok5 = (
                m_info["vis"] is True
                and m_info["left"] >= 0
                and m_info["right"] <= m_info["vw"]
                and m_info["hiddenAfter"] is True
            )
            record("[5/6] Mobile 390x844 #awRenderBusy fits viewport", ok5, str(m_info))

            # [6] Exact user screenshot repro on Mobile 390x844: Pro AI ON + Ultra HD + 478pt cmLm + stale selectedFaceIdx=49
            m_ultra = mp.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const PAC = window.AWEngine.PhotoAnalysisCache;
              const p = T.photo();
              const face478 = Array.from({ length: 478 }, (_, i) => ({ x: 0.45 + (i % 10) * 0.01, y: 0.35 + Math.floor(i / 50) * 0.01, z: 0 }));
              p.cmLm = face478;
              p.cmLms = face478; // simulate pre-patch corrupted state
              p.selectedFaceIdx = 49; // simulate "인물 50"
              T.setParseMode(true);
              // Seed synthetic pro multi-class mask so offline static server doesn't 404 on /r2-models/model_quantized.onnx
              await PAC.getMultiClass(p, async () => ({ w: 4, h: 4, pro: true, skin: new Float32Array(16) }));
              p.cmMc = null; // force analyzePortraitMasks() to run via PhotoAnalysisCache!
              // Open mobile '화질' tray
              document.querySelector('[data-mob-card="qk-nr"]')?.click();
              await T.setAiHdMode('ultra');
              const ctxPill = document.getElementById('mobTrayCtxPill')?.textContent?.trim() || '';
              const barHtml = T.faceSelectorBarHtml(p);
              const pills = document.querySelectorAll('.faceSelPill').length;
              T.setParseMode(false);
              return {
                cmLmsLen: p.cmLms?.length,
                selIdx: p.selectedFaceIdx,
                ctxPill,
                pills,
                has478: barHtml.includes('(478)') || ctxPill.includes('478'),
                has50: ctxPill.includes('50'),
                has1: barHtml.includes('전체 (1)')
              };
            }""")
            ok6 = (
                m_ultra["cmLmsLen"] == 1
                and m_ultra["selIdx"] == -1
                and not m_ultra["has478"]
                and not m_ultra["has50"]
                and m_ultra["has1"]
                and len(js_err) == 0 and len(con_err) == 0
                and len(m_js) == 0 and len(m_con) == 0
            )
            record("[6/6] Mobile Pro AI + Ultra HD repro (no 478 / no 인물 50) & 0 errors", ok6, f"{m_ultra} pcErr={len(js_err)}/{len(con_err)} mobErr={len(m_js)}/{len(m_con)} m_con={m_con}")
            mctx.close()
            browser.close()
    finally:
        srv.shutdown()

    print(f"\nP0 Landmarks & Commit Busy Suite: {passed}/{passed + failed} PASS")
    raise SystemExit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
