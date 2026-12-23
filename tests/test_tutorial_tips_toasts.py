"""Automated verification for reinforced tutorials, onboarding tour, toasts,
collapsible inline memos, tips/help modals, and open-source license notice.

Checks:
1. 5-step onboarding tour: replayTour starts 1/5, next/prev navigation, .obProg width, Escape closes & marks done, skip button works.
2. Tips modal: 7 quick steps (①→⑦ including 톤·온도), mentions AI 지우개 / LaMa / 스마트 힐링 / 인물 디테일 보정 / 자동 저장.
3. Help & Licenses modals: no outdated "새로고침하면 ... 사라집니다", mentions IndexedDB auto-save recovery & AI 지우개; Licenses lists 2xNomosUni_span_multijpg (CC-BY-4.0) & LaMa (Apache-2.0).
4. Collapsible inline memos: #prRetouchPanel, #hslPanel, #curvePanel, #aiEraserPanel all have closed .awInfoTip by default, .qkOrderBar === 7.
5. Toast & one-time FEATURE_TIPS: say() smart duration & data-kind, maybeShowFeatureTip('hsl') fires once then suppresses, replayTour resets aw_feat_tips_v1.
6. Mobile 390x844 onboarding tour fits viewport cleanly with 0 JS errors and 0 console errors.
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
            page.wait_for_function("() => !!window.__AW_TEST__?.ONBOARD_STEPS", timeout=20000)
            page.wait_for_timeout(800)

            # [1] 5-step onboarding tour navigation, progress bar, Escape, Skip
            tour = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              T.startOnboardTour(true);
              const read = () => ({
                hidden: document.getElementById('onboardToast').hidden,
                step: document.querySelector('#onboardToast .obStep')?.textContent?.trim(),
                progW: document.querySelector('#onboardToast .obProg > i')?.style?.width,
                hasPrev: !!document.querySelector('#onboardToast [data-ob="prev"]'),
                nextTxt: document.querySelector('#onboardToast [data-ob="next"]')?.textContent?.trim()
              });
              const s1 = read();
              document.querySelector('#onboardToast [data-ob="next"]').click();
              const s2 = read();
              document.querySelector('#onboardToast [data-ob="prev"]').click();
              const s1b = read();
              document.querySelector('#onboardToast [data-ob="next"]').click();
              document.querySelector('#onboardToast [data-ob="next"]').click();
              document.querySelector('#onboardToast [data-ob="next"]').click();
              document.querySelector('#onboardToast [data-ob="next"]').click();
              const s5 = read();
              return { len: T.ONBOARD_STEPS.length, s1, s2, s1b, s5 };
            }""")
            page.keyboard.press("Escape")
            esc_closed = page.evaluate("() => ({ hidden: document.getElementById('onboardToast').hidden, done: localStorage.getItem('aw_onboard_tour_v1') })")
            tour_ok = (
                tour["len"] == 5
                and tour["s1"]["step"] == "1 / 5"
                and tour["s1"]["progW"] == "20%"
                and not tour["s1"]["hasPrev"]
                and tour["s2"]["step"] == "2 / 5"
                and tour["s2"]["progW"] == "40%"
                and tour["s2"]["hasPrev"]
                and tour["s1b"]["step"] == "1 / 5"
                and tour["s5"]["step"] == "5 / 5"
                and tour["s5"]["progW"] == "100%"
                and tour["s5"]["nextTxt"] == "시작하기"
                and esc_closed["hidden"] is True
                and esc_closed["done"] == "1"
            )
            record("[1/6] 5-step onboarding tour + progress + Escape", tour_ok, f"steps={tour['len']} s1={tour['s1']} s5={tour['s5']} esc={esc_closed}")

            # [2] Tips modal (7 quick steps + new features)
            page.evaluate("() => document.querySelector('[data-act=\"tips\"]').click()")
            page.wait_for_timeout(150)
            tips_txt = page.evaluate("() => document.getElementById('modbody').textContent || ''")
            tips_ok = (
                "① → ⑦" in tips_txt
                and "톤 · 온도" in tips_txt
                and "AI 지우개" in tips_txt
                and "LaMa" in tips_txt
                and "스마트 힐링" in tips_txt
                and "인물 디테일 보정" in tips_txt
                and "자동 저장" in tips_txt
            )
            record("[2/6] Tips modal covers 7 steps & v2/Phase C features", tips_ok, f"len={len(tips_txt)}")
            page.evaluate("() => document.querySelector('[data-act=\"close\"]').click()")

            # [3] Help & Licenses modal accuracy
            page.evaluate("() => document.querySelector('[data-act=\"help\"]').click()")
            page.wait_for_timeout(150)
            help_txt = page.evaluate("() => document.getElementById('modbody').textContent || ''")
            help_has_btns = page.evaluate("() => ({ replay: !!document.querySelector('#modbody [data-act=\"replayTour\"]'), lic: !!document.querySelector('#modbody [data-act=\"openLicenses\"]') })")
            page.evaluate("() => document.querySelector('#modbody [data-act=\"openLicenses\"]').click()")
            page.wait_for_timeout(150)
            lic_txt = page.evaluate("() => document.getElementById('modbody').textContent || ''")
            hl_ok = (
                "새로고침하면 사진과 저장하지 않은 편집이 사라집니다" not in help_txt
                and "IndexedDB" in help_txt
                and "AI 지우개" in help_txt
                and help_has_btns["replay"] and help_has_btns["lic"]
                and "2xNomosUni_span_multijpg" in lic_txt
                and "CC-BY-4.0" in lic_txt
                and "LaMa" in lic_txt
                and "Apache-2.0" in lic_txt
            )
            record("[3/6] Help & Licenses accuracy (IndexedDB + CC-BY-4.0 + LaMa)", hl_ok, f"btns={help_has_btns}")
            page.evaluate("() => document.querySelector('[data-act=\"close\"]').click()")

            # [4] Collapsible inline memos closed by default & .qkOrderBar === 7
            # Ensure Quick mode check
            qk_info = page.evaluate("""() => {
              const bars = document.querySelectorAll('.qkOrderBar').length;
              const prTip = document.querySelector('#prRetouchPanel .awInfoTip');
              const hslTip = document.querySelector('#hslPanel .awInfoTip');
              const curveTip = document.querySelector('#curvePanel .awInfoTip');
              const allTips = [...document.querySelectorAll('.awInfoTip')];
              return {
                bars,
                hasPr: !!prTip,
                hasHsl: !!hslTip,
                hasCurve: !!curveTip,
                allClosed: allTips.every(d => !d.open),
                tipCount: allTips.length
              };
            }""")
            # Switch to Frame/Grade > AI to check #aiEraserPanel memo
            page.locator('[data-act="single"]').click()
            page.wait_for_timeout(150)
            page.locator('[data-act="tab"][data-v="grade"]').click()
            page.wait_for_timeout(150)
            page.locator('[data-act="gradeSub"][data-v="ai"]').click()
            page.wait_for_timeout(200)
            er_info = page.evaluate("""() => {
              const tip = document.querySelector('#aiEraserPanel .awInfoTip');
              const allClosed = [...document.querySelectorAll('.awInfoTip')].every(d => !d.open);
              return { hasEr: !!tip, txtLen: tip?.textContent?.length || 0, allClosed };
            }""")
            memo_ok = (
                qk_info["bars"] == 7
                and qk_info["hasPr"] and qk_info["hasHsl"] and qk_info["hasCurve"]
                and qk_info["allClosed"]
                and er_info["hasEr"] and er_info["txtLen"] > 80 and er_info["allClosed"]
            )
            record("[4/6] Collapsible inline memos closed by default & qkOrderBar=7", memo_ok, f"qk={qk_info} er={er_info}")

            # [5] Toast data-kind + one-time FEATURE_TIPS + replayTour reset
            ft = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              localStorage.removeItem('aw_feat_tips_v1');
              T.say('테스트 팁', undefined, 'tip');
              const el = document.getElementById('toast');
              const kind1 = el.dataset.kind;
              const vis1 = !el.hidden;
              const first = T.maybeShowFeatureTip('hsl');
              const txt1 = el.textContent;
              const second = T.maybeShowFeatureTip('hsl');
              const seenBefore = T.hasSeenFeatureTip('hsl');
              document.querySelector('[data-act="settings"]')?.click();
              const hasReplayInSet = !!document.querySelector('[data-set-act="replayTour"]');
              if (hasReplayInSet) document.querySelector('[data-set-act="replayTour"]').click();
              const seenAfter = T.hasSeenFeatureTip('hsl');
              T.closeOnboardTour(true);
              return { kind1, vis1, first, second, txtOk: txt1.includes('HSL'), seenBefore, hasReplayInSet, seenAfter };
            }""")
            ft_ok = (
                ft["kind1"] == "tip" and ft["vis1"]
                and ft["first"] is True and ft["second"] is False
                and ft["txtOk"] and ft["seenBefore"] is True
                and ft["hasReplayInSet"] is True and ft["seenAfter"] is False
            )
            record("[5/6] Toast data-kind + one-time FEATURE_TIPS + Settings replayTour", ft_ok, str(ft))
            ctx.close()

            # [6] Mobile 390x844 tour layout + zero JS/console errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844})
            mp = mctx.new_page()
            m_js, m_con = [], []
            mp.on("pageerror", lambda e: m_js.append(str(e)))
            mp.on("console", lambda m: m_con.append(m.text) if m.type == "error" else None)
            mp.goto(url, wait_until="domcontentloaded", timeout=30000)
            mp.wait_for_function("() => !!window.__AW_TEST__?.startOnboardTour", timeout=20000)
            mp.wait_for_timeout(700)
            m_box = mp.evaluate("""() => {
              window.__AW_TEST__.startOnboardTour(true);
              const el = document.getElementById('onboardToast');
              const r = el.getBoundingClientRect();
              const step = el.querySelector('.obStep')?.textContent?.trim();
              el.querySelector('[data-ob="skip"]').click();
              return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, vw: window.innerWidth, step, hiddenAfter: el.hidden };
            }""")
            m_ok = (
                m_box["left"] >= 0 and m_box["right"] <= m_box["vw"]
                and m_box["step"] == "1 / 5" and m_box["hiddenAfter"] is True
                and len(js_err) == 0 and len(con_err) == 0
                and len(m_js) == 0 and len(m_con) == 0
            )
            record("[6/6] Mobile 390x844 tour fits & zero JS/console errors", m_ok, f"box={m_box} pcErr={len(js_err)}/{len(con_err)} mobErr={len(m_js)}/{len(m_con)}")
            mctx.close()
            browser.close()
    finally:
        srv.shutdown()

    print(f"\nTutorial/Tips/Toasts Suite: {passed}/{passed + failed} PASS")
    raise SystemExit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
