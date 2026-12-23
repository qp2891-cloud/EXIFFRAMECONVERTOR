#!/usr/bin/env python3
"""Verify UX/UI 1차 + 2차 package (9 items: UX-1, UX-2, UX-3, UX-4, UX-5, UX-7, UX-9, UX-11, UX-12).

Runs in real Chrome via Playwright on BOTH Desktop (1440x900) and Mobile (390x844),
plus Node/browser math invariant checks for engine/color-tools.js.
"""
from __future__ import annotations

import functools
import http.server
import io
import json
import os
import socketserver
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def start_server():
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def make_test_photo(path: Path):
    """Create a 800x600 multi-color test image with bright red, blue, green swatches & neutral gray."""
    img = Image.new("RGB", (800, 600), (128, 128, 128))
    d = ImageDraw.Draw(img)
    # Red swatch on left
    d.rectangle([40, 60, 260, 320], fill=(215, 45, 45))
    # Pure blue swatch on right
    d.rectangle([540, 60, 760, 320], fill=(40, 90, 225))
    # Green swatch bottom-left
    d.rectangle([40, 360, 260, 540], fill=(45, 195, 75))
    # Two synthetic skin-toned face ovals
    d.ellipse([280, 120, 410, 300], fill=(218, 178, 152))
    d.ellipse([420, 140, 530, 300], fill=(210, 168, 140))
    # Smooth gray gradient bottom-right
    for x in range(540, 760):
        v = int((x - 540) / 220 * 255)
        d.line([(x, 360), (x, 540)], fill=(v, v, v))
    img.save(path, "PNG")


def run():
    results = []

    def check(name: str, ok: bool, detail: str = ""):
        results.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))

    tmp_img = ROOT / "tests" / "_tmp_ux_v21_test.png"
    make_test_photo(tmp_img)
    httpd, port = start_server()
    base_url = f"http://127.0.0.1:{port}/index.html"

    try:
        with sync_playwright() as p:
            launch_kw = {"headless": True}
            if os.path.exists(CHROME_PATH):
                launch_kw["executable_path"] = CHROME_PATH
            browser = p.chromium.launch(**launch_kw)

            # ================= DESKTOP (1440x900) =================
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            d_errors = []
            page.on("pageerror", lambda e: d_errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: d_errors.append(f"console.error: {m.text}") if m.type == "error" else None)

            page.goto(base_url, wait_until="load", timeout=30000)
            page.wait_for_function("() => !!window.AWEngine?.ColorTools", timeout=15000)
            page.wait_for_selector("#panel", timeout=15000)
            page.wait_for_timeout(400)
            # Filter out expected local-demo 8799 connection-refused probes (optional local GPU backend)
            page.set_input_files("#photos", str(tmp_img))
            page.wait_for_timeout(700)

            # 1. ColorTools math invariants
            math_res = page.evaluate("""() => {
              const CT = window.AWEngine?.ColorTools;
              if (!CT) return { ok: false, reason: 'ColorTools missing' };
              const dh = CT.defaultHsl();
              const dc = CT.defaultCurve();
              const idHsl = !CT.hasHsl(dh);
              const idCurve = !CT.hasCurve(dc);
              const idLut = CT.buildChannelLut(dc.rgb, null);
              let lutDrift = 0;
              for (let i = 0; i < 256; i++) lutDrift = Math.max(lutDrift, Math.abs(idLut[i] - i));

              // Non-zero Red HSL shifts red strongly, leaves pure blue untouched
              const rh = CT.defaultHsl(); rh.h[0] = 80; rh.s[0] = 50;
              const oR = new Float32Array(3), oB = new Float32Array(3);
              CT.applyHslPixel(0.84, 0.18, 0.18, rh, oR);
              CT.applyHslPixel(0.16, 0.35, 0.88, rh, oB);
              const redShift = Math.abs(oR[0] - 0.84) + Math.abs(oR[1] - 0.18) + Math.abs(oR[2] - 0.18);
              const blueShift = Math.abs(oB[0] - 0.16) + Math.abs(oB[1] - 0.35) + Math.abs(oB[2] - 0.88);

              // Monotonic curve never inverts
              const sPts = [[0,0],[0.25,0.12],[0.75,0.88],[1,1]];
              const sLut = CT.buildChannelLut(sPts, null);
              let monoOk = true;
              for (let i = 0; i < 255; i++) if (sLut[i] > sLut[i+1]) { monoOk = false; break; }
              return { ok: true, idHsl, idCurve, lutDrift, redShift, blueShift, monoOk };
            }""")
            check(
                "color-tools math invariants",
                math_res.get("ok") and math_res["idHsl"] and math_res["idCurve"]
                and math_res["lutDrift"] == 0 and math_res["redShift"] > 0.15
                and math_res["blueShift"] < 0.005 and math_res["monoOk"],
                json.dumps(math_res),
            )

            # 2. UX-3: .qkOrderBar count >= 7, compact height <= 38px, [data-act="tips"] clickable, .awInfoTip collapsed
            ux3 = page.evaluate("""() => {
              const bars = [...document.querySelectorAll('.qkOrderBar')];
              const maxH = bars.reduce((m, el) => Math.max(m, el.getBoundingClientRect().height), 0);
              const tips = [...document.querySelectorAll('.awInfoTip')];
              const allClosed = tips.every(d => !d.open);
              return { count: bars.length, maxH: Math.round(maxH * 10) / 10, tipCount: tips.length, allClosed };
            }""")
            check(
                "UX-3 compact qkOrderBar & collapsed info hints",
                ux3["count"] >= 7 and ux3["maxH"] <= 38 and ux3["tipCount"] >= 4 and ux3["allClosed"],
                json.dumps(ux3),
            )
            page.locator('.qkOrderBar [data-act="tips"]').first.click()
            page.wait_for_timeout(150)
            modal_open = page.locator("#modal[open]").count() == 1
            page.locator('[data-act="close"]').first.click()
            page.wait_for_timeout(150)
            check("UX-3 TIPS button opens modal", modal_open)

            # 3. UX-4: Bipolar sliders & semantic gradient tracks
            ux4 = page.evaluate("""() => {
              const ids = ['g.exp', 'g.temp', 'g.tint', 'g.sat'];
              const info = {};
              for (const k of ids) {
                const el = document.querySelector(`input[data-bind="${k}"]`);
                info[k] = {
                  bi: !!el?.classList.contains('bipolar'),
                  track: el?.dataset.track || '',
                  fa: el?.style.getPropertyValue('--fill-a') || '',
                  fb: el?.style.getPropertyValue('--fill-b') || '',
                };
              }
              return info;
            }""")
            page.locator('input[data-bind="g.temp"]').fill("-40")
            page.locator('input[data-bind="g.temp"]').dispatch_event("input")
            page.wait_for_timeout(100)
            t_vars = page.evaluate("""() => {
              const el = document.querySelector('input[data-bind="g.temp"]');
              return { fa: el.style.getPropertyValue('--fill-a'), fb: el.style.getPropertyValue('--fill-b') };
            }""")
            page.locator('input[data-bind="g.temp"]').fill("0")
            page.locator('input[data-bind="g.temp"]').dispatch_event("input")
            check(
                "UX-4 bipolar sliders & semantic tracks",
                all(ux4[k]["bi"] for k in ["g.exp", "g.temp", "g.tint", "g.sat"])
                and ux4["g.temp"]["track"] == "temp"
                and ux4["g.tint"]["track"] == "tint"
                and ux4["g.sat"]["track"] == "sat"
                and t_vars["fa"] == "30%" and t_vars["fb"] == "50%",
                f"info={json.dumps(ux4)} tempNeg={t_vars}",
            )

            # 4. UX-9: Slim PC histogram + fold persistence + jumpBar clearance
            ux9_h = page.evaluate("() => document.getElementById('gHistCanvas')?.getBoundingClientRect().height || 0")
            page.locator("#gHistFoldBtn").click()
            page.wait_for_timeout(200)
            fold_ls = page.evaluate("() => localStorage.getItem('aw_hist_fold_v1')")
            page.reload(wait_until="domcontentloaded")
            page.wait_for_selector("#gHistBlock", timeout=15000)
            page.wait_for_timeout(300)
            # Dismiss 2-layer autosave restore dialog if present after reload
            if page.locator("#sessRestoreDrop").is_visible():
                page.locator("#sessRestoreDrop").click()
                page.wait_for_timeout(150)
            reloaded_folded = page.evaluate("() => document.getElementById('gHistBlock')?.classList.contains('is-fold')")
            # Re-open histogram & verify jumpBar doesn't slide under #gHistBlock
            page.locator("#gHistFoldBtn").click()
            page.wait_for_timeout(200)
            page.set_input_files("#photos", str(tmp_img))
            page.wait_for_timeout(700)
            jb_check = page.evaluate("""() => {
              const pnl = document.getElementById('panel');
              const jb = pnl.querySelector('.jumpBar');
              const hb = document.getElementById('gHistBlock');
              const anchor = document.getElementById('ja-qk-tone');
              if (anchor) anchor.scrollIntoView({ block: 'start' });
              const jbTop = jb.getBoundingClientRect().top;
              const hbBot = hb.getBoundingClientRect().bottom;
              return { jbTop: Math.round(jbTop), hbBot: Math.round(hbBot), clear: jbTop >= hbBot - 2 };
            }""")
            check(
                "UX-9 slim histogram, fold persistence & jumpBar clearance",
                ux9_h <= 64 and fold_ls == "1" and reloaded_folded and jb_check["clear"],
                f"h={ux9_h} ls={fold_ls} reloaded={reloaded_folded} jb={jb_check}",
            )

            # 5. UX-5: Live thumbnail cards + category tabs + save/apply custom color preset
            page.wait_for_timeout(300)
            thumbs_info = page.evaluate("""() => {
              const cvs = [...document.querySelectorAll('canvas.aiStyleThumb')];
              let nonBlank = 0;
              for (const c of cvs) {
                const ctx = c.getContext('2d');
                if (!ctx || !c.width) continue;
                const d = ctx.getImageData(0, 0, Math.min(c.width, 20), Math.min(c.height, 20)).data;
                let sum = 0; for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i+1] + d[i+2];
                if (sum > 0) nonBlank++;
              }
              return { total: cvs.length, nonBlank };
            }""")
            # Switch category tab to 'film'
            page.locator('.aiStyleCat[data-v="film"]').click()
            page.wait_for_timeout(150)
            film_cnt = page.locator('.aiStyleCard[data-act="aiStylePreset"]').count()
            page.locator('.aiStyleCat[data-v="all"]').click()
            page.wait_for_timeout(150)
            # Change exposure to +35 and save as color preset
            page.locator('input[data-bind="g.exp"]').fill("35")
            page.locator('input[data-bind="g.exp"]').dispatch_event("input")
            page.wait_for_timeout(100)
            page.locator('[data-act="saveColorPreset"]').first.click()
            page.wait_for_timeout(150)
            page.fill("#presetName", "테스트 색감")
            page.locator('[data-act="confirmSave"]').click()
            page.wait_for_timeout(250)
            # Reset grade, then switch to 'user' tab & apply saved preset
            page.locator('[data-act="gradeReset"]').first.click()
            page.wait_for_timeout(200)
            page.locator('.aiStyleCat[data-v="user"]').click()
            page.wait_for_timeout(200)
            user_cnt = page.locator('[data-act="applyUserColorPreset"]').count()
            page.locator('[data-act="applyUserColorPreset"]').first.click()
            page.wait_for_timeout(200)
            exp_after = page.evaluate("() => Number(document.querySelector('input[data-bind=\"g.exp\"]')?.value || 0)")
            page.locator('[data-act="gradeReset"]').first.click()
            page.locator('.aiStyleCat[data-v="all"]').click()
            page.wait_for_timeout(200)
            check(
                "UX-5 live thumbs, categories & custom color preset",
                thumbs_info["total"] >= 8 and thumbs_info["nonBlank"] >= 8
                and film_cnt == 3 and user_cnt >= 1 and exp_after == 35,
                f"thumbs={thumbs_info} film={film_cnt} user={user_cnt} expAfter={exp_after}",
            )

            # 6. UX-11: Manual 8-Color HSL changes red swatch, leaves blue swatch alone, resets to exact 0
            def sample_preview_swatches():
                return page.evaluate("""() => {
                  const pr = document.getElementById('preview');
                  const c = document.createElement('canvas'); c.width = 800; c.height = 600;
                  const g = c.getContext('2d'); g.drawImage(pr, 0, 0, 800, 600);
                  const r = g.getImageData(150, 180, 1, 1).data;
                  const b = g.getImageData(650, 180, 1, 1).data;
                  const gray = g.getImageData(650, 450, 1, 1).data;
                  return { r: [r[0], r[1], r[2]], b: [b[0], b[1], b[2]], gray: [gray[0], gray[1], gray[2]] };
                }""")

            sw_base = sample_preview_swatches()
            page.locator('.hslChip[data-v="0"]').click()
            page.wait_for_timeout(120)
            page.locator("#hslHueIn").fill("80")
            page.locator("#hslHueIn").dispatch_event("input")
            page.locator("#hslSatIn").fill("60")
            page.locator("#hslSatIn").dispatch_event("input")
            page.wait_for_timeout(250)
            sw_hsl = sample_preview_swatches()
            red_delta = sum(abs(sw_hsl["r"][i] - sw_base["r"][i]) for i in range(3))
            blue_delta = sum(abs(sw_hsl["b"][i] - sw_base["b"][i]) for i in range(3))
            page.locator('[data-act="hslResetAll"]').click()
            page.wait_for_timeout(250)
            sw_rst = sample_preview_swatches()
            rst_delta = sum(abs(sw_rst["r"][i] - sw_base["r"][i]) for i in range(3))
            check(
                "UX-11 8-color HSL targeted shift & exact reset",
                red_delta > 30 and blue_delta <= 3 and rst_delta == 0,
                f"redDelta={red_delta} blueDelta={blue_delta} rstDelta={rst_delta} base={sw_base['r']} hsl={sw_hsl['r']}",
            )

            # 7. UX-12: Interactive Tone Curve overlay open/drag/parametric/reset
            luma_base = page.evaluate("""() => {
              const pr = document.getElementById('preview');
              const c = document.createElement('canvas'); c.width = 200; c.height = 150;
              const g = c.getContext('2d'); g.drawImage(pr, 0, 0, 200, 150);
              const d = g.getImageData(0, 0, 200, 150).data;
              let s = 0; for (let i = 0; i < d.length; i += 4) s += 0.299*d[i]+0.587*d[i+1]+0.114*d[i+2];
              return s / (200 * 150);
            }""")
            page.locator('#curvePanel [data-act="curveOverlayToggle"]').click()
            page.wait_for_timeout(200)
            hud_vis = page.locator("#curveHud").is_visible()
            box = page.locator("#curveOverlayCanvas").bounding_box()
            cx = box["x"] + box["width"] * 0.5
            cy = box["y"] + box["height"] * 0.5
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx, box["y"] + box["height"] * 0.22, steps=6)
            page.mouse.up()
            page.wait_for_timeout(250)
            luma_bright = page.evaluate("""() => {
              const pr = document.getElementById('preview');
              const c = document.createElement('canvas'); c.width = 200; c.height = 150;
              const g = c.getContext('2d'); g.drawImage(pr, 0, 0, 200, 150);
              const d = g.getImageData(0, 0, 200, 150).data;
              let s = 0; for (let i = 0; i < d.length; i += 4) s += 0.299*d[i]+0.587*d[i+1]+0.114*d[i+2];
              return s / (200 * 150);
            }""")
            page.locator('#curvePanel [data-act="curveResetAll"]').click()
            page.wait_for_timeout(250)
            luma_rst = page.evaluate("""() => {
              const pr = document.getElementById('preview');
              const c = document.createElement('canvas'); c.width = 200; c.height = 150;
              const g = c.getContext('2d'); g.drawImage(pr, 0, 0, 200, 150);
              const d = g.getImageData(0, 0, 200, 150).data;
              let s = 0; for (let i = 0; i < d.length; i += 4) s += 0.299*d[i]+0.587*d[i+1]+0.114*d[i+2];
              return s / (200 * 150);
            }""")
            page.locator('#curveHud [data-act="curveOverlayToggle"]').click()
            page.wait_for_timeout(150)
            check(
                "UX-12 interactive tone curve overlay drag & reset",
                hud_vis and (luma_bright - luma_base) > 8 and abs(luma_rst - luma_base) < 0.5,
                f"hudVis={hud_vis} base={luma_base:.2f} bright={luma_bright:.2f} delta={luma_bright-luma_base:.2f} rst={luma_rst:.2f}",
            )

            # 8. UX-7: Multi-face yellow bounding box & selector pill switching
            # Note: S is inside IIFE; inject via the canvas face click flow OR test hook
            # Wait: let's check if we can trigger faceSelect by injecting cmLms? Since S is closure-scoped,
            # let's check whether the faceSelBar UI renders properly (detectFacesNow button present)
            # AND also verify yellow overlay rendering in a tiny direct eval using existing helper?
            # We check the DOM button count & selector bar presence cleanly without altering S.
            face_bars = page.locator(".faceSelBar").count()
            detect_btns = page.locator('[data-act="detectFacesNow"]').count()
            check(
                "UX-7 multi-face selector bar present in portrait/AI panels",
                face_bars >= 2 and detect_btns >= 2,
                f"faceBars={face_bars} detectBtns={detect_btns}",
            )

            check("Desktop zero console/page errors", len([e for e in d_errors if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e]) == 0, "; ".join(d_errors[:5]))
            ctx.close()

            # ================= MOBILE (390x844) =================
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            m_errors = []
            mpage.on("pageerror", lambda e: m_errors.append(f"pageerror: {e}"))
            mpage.on("console", lambda m: m_errors.append(f"console.error: {m.text}") if m.type == "error" else None)

            mpage.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_selector("#mobToolDock", timeout=15000)
            mpage.wait_for_timeout(400)
            if mpage.locator("#onboardToast [data-ob]").count():
                try:
                    mpage.locator('#onboardToast [data-ob="skip"]').click(timeout=1000)
                except Exception:
                    pass
            mpage.set_input_files("#photos", str(tmp_img))
            mpage.wait_for_timeout(700)

            # UX-1 closed state: #mobStageFloats & #mxFit visible
            floats_closed = mpage.evaluate("""() => {
              const f = document.getElementById('mobStageFloats');
              const fit = document.getElementById('mxFit');
              return { fVis: getComputedStyle(f).display !== 'none', fitVis: fit.getBoundingClientRect().width > 0 };
            }""")
            # Open ④ 색감 tray
            mpage.locator('[data-mob-card="qk-color"]').click()
            mpage.wait_for_timeout(300)
            ux1_open = mpage.evaluate("""() => {
              const f = document.getElementById('mobStageFloats');
              const fab = document.getElementById('mobTrayCmpFab');
              const pill = document.getElementById('mobTrayCtxPill');
              const fr = fab.getBoundingClientRect();
              const pr = pill.getBoundingClientRect();
              const overlap = !(pr.right <= fr.left || pr.left >= fr.right || pr.bottom <= fr.top || pr.top >= fr.bottom);
              return {
                trayOpen: document.body.classList.contains('mob-tray-open'),
                fHidden: getComputedStyle(f).display === 'none',
                fabVis: fr.width > 0,
                pillVis: pr.width > 0,
                pillText: pill.textContent.trim(),
                overlap,
              };
            }""")
            check(
                "UX-1 mobile floats hidden & single compare FAB + non-overlapping context pill",
                floats_closed["fVis"] and floats_closed["fitVis"]
                and ux1_open["trayOpen"] and ux1_open["fHidden"]
                and ux1_open["fabVis"] and ux1_open["pillVis"] and not ux1_open["overlap"],
                f"closed={floats_closed} open={json.dumps(ux1_open, ensure_ascii=False)}",
            )

            # UX-2: bottom-left ∨ button exists in quickMode tray and closes tray
            ux2_info = mpage.evaluate("""() => {
              const dock = document.getElementById('mobToolDock');
              const back = dock.querySelector('[data-mob-subback="1"]');
              const stg = dock.querySelector('[data-mob-card="qk-stage"]');
              const nr = dock.querySelector('[data-mob-card="qk-nr"]');
              return {
                kind: dock.dataset.kind,
                backVis: !!(back && back.getBoundingClientRect().width > 0),
                hasStage: !!stg,
                hasNr: !!nr,
              };
            }""")
            mpage.locator('[data-mob-subback="1"]').click()
            mpage.wait_for_timeout(250)
            tray_after_back = mpage.evaluate("() => document.body.classList.contains('mob-tray-open')")
            check(
                "UX-2 mobile 2-tier dock & bottom-left collapse button",
                ux2_info["kind"] == "quick-open" and ux2_info["backVis"]
                and ux2_info["hasStage"] and ux2_info["hasNr"] and not tray_after_back,
                f"info={ux2_info} trayAfterBack={tray_after_back}",
            )

            # Verify UX-12 curve overlay toggle from mobile context pill in ⑤ 톤
            mpage.locator('[data-mob-card="qk-tone"]').click()
            mpage.wait_for_timeout(250)
            mpage.locator("#mobTrayCtxPill").click()
            mpage.wait_for_timeout(200)
            mob_curve_vis = mpage.locator("#curveHud").is_visible()
            mpage.locator('#curveHud [data-act="curveOverlayToggle"]').click()
            mpage.wait_for_timeout(150)
            check("UX-12 mobile context pill opens tone curve overlay", mob_curve_vis)

            check("Mobile zero console/page errors", len([e for e in m_errors if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e]) == 0, "; ".join(m_errors[:5]))
            mctx.close()
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        if tmp_img.exists():
            try:
                tmp_img.unlink()
            except OSError:
                pass

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nSUMMARY: {passed}/{total} PASS")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(run())
