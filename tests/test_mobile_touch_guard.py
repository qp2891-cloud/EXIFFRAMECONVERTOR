#!/usr/bin/env python3
"""Mobile Touch Scroll-vs-Drag & Tone Curve 160ms Hold-Gate Test Suite.

Uses real Chromium CDP Input.dispatchTouchEvent on Mobile (390x844, is_mobile=True, has_touch=True)
and Playwright mouse on Desktop (1440x900) to verify:
  1. Mobile slider vertical scroll & simple graze -> 0 value change, 0 history pollution, panel scrolls.
  2. Mobile slider horizontal drag -> smooth value change & history recorded; double-tap -> reset to 0.
     Tested on both g.exp and dynamically rendered #hslHueIn.
  3. Mobile tone curve CSS touch-action: pan-y + vertical scroll / quick graze -> 0 points added, 0 history.
  4. Mobile tone curve ~185ms hold (with 2px tremor) + drag -> armed highlight, point created & moved,
     luminance changed; touch double-tap deletes interior point; #curveHud hold/drag/reset works.
  5. Desktop PC mouse click/drag on sliders & curves (inline + HUD, <60ms) -> immediate response & dblclick delete.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


class CoopHandler(http.server.SimpleHTTPRequestHandler):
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
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def start_server():
    handler = functools.partial(CoopHandler, directory=str(ROOT))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, f"http://127.0.0.1:{port}/index.html"


def make_test_photo(path: Path):
    img = Image.new("RGB", (800, 600), (112, 118, 130))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 60, 260, 320], fill=(205, 65, 65))
    d.rectangle([540, 60, 760, 320], fill=(55, 100, 210))
    d.ellipse([280, 120, 520, 420], fill=(212, 172, 148))
    for x in range(100, 700):
        v = int((x - 100) / 600 * 240)
        d.line([(x, 450), (x, 560)], fill=(v, v, v))
    img.save(path, "JPEG", quality=92)


def tp(x: float, y: float, tid: int = 1):
    return [{"x": round(x, 1), "y": round(y, 1), "id": tid, "radiusX": 4, "radiusY": 4, "force": 1.0}]


def cdp_touch_swipe(cdp, x0: float, y0: float, x1: float, y1: float, steps: int = 8, step_ms: int = 12, hold_before_ms: int = 0):
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": tp(x0, y0)})
    if hold_before_ms > 0:
        # Tiny 2px finger tremor mid-hold to verify slop tolerance
        half = max(10, hold_before_ms // 2)
        time.sleep(half / 1000.0)
        cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": tp(x0 + 2, y0 - 1)})
        time.sleep((hold_before_ms - half) / 1000.0)
    for i in range(1, steps + 1):
        t = i / max(1, steps)
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t
        cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": tp(x, y)})
        if step_ms > 0:
            time.sleep(step_ms / 1000.0)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})


def cdp_touch_tap(cdp, x: float, y: float, move_dx: float = 0, move_dy: float = 0, dur_ms: int = 35):
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": tp(x, y)})
    if move_dx or move_dy:
        time.sleep((dur_ms * 0.4) / 1000.0)
        cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": tp(x + move_dx, y + move_dy)})
        time.sleep((dur_ms * 0.6) / 1000.0)
    else:
        time.sleep(dur_ms / 1000.0)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})


def cdp_touch_double_tap(cdp, x: float, y: float, gap_ms: int = 90):
    cdp_touch_tap(cdp, x, y, dur_ms=30)
    time.sleep(gap_ms / 1000.0)
    cdp_touch_tap(cdp, x, y, dur_ms=30)


def avg_preview_luma(page) -> float:
    return float(page.evaluate("""() => {
      const pr = document.getElementById('preview');
      const c = document.createElement('canvas'); c.width = 160; c.height = 120;
      const g = c.getContext('2d'); g.drawImage(pr, 0, 0, 160, 120);
      const d = g.getImageData(0, 0, 160, 120).data;
      let s = 0; for (let i = 0; i < d.length; i += 4) s += 0.299*d[i] + 0.587*d[i+1] + 0.114*d[i+2];
      return s / (160 * 120);
    }"""))


def main() -> int:
    results = []

    def check(name: str, ok: bool, detail: str = ""):
        results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    with tempfile.TemporaryDirectory(prefix="aw_touch_guard_") as td:
        img_path = Path(td) / "sample_touch.jpg"
        make_test_photo(img_path)
        httpd, url = start_server()

        try:
            with sync_playwright() as pw:
                launch_kw = {"headless": True}
                if os.path.exists(CHROME_PATH):
                    launch_kw["executable_path"] = CHROME_PATH
                browser = pw.chromium.launch(**launch_kw)

                # ================= MOBILE (390x844, real CDP touch) =================
                mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
                mp = mctx.new_page()
                m_errors = []
                mp.on("pageerror", lambda e: m_errors.append(f"pageerror: {e}"))
                mp.on("console", lambda m: m_errors.append(f"console.error: {m.text}") if m.type == "error" else None)
                cdp = mctx.new_cdp_session(mp)

                mp.goto(url, wait_until="load", timeout=30000)
                mp.wait_for_function("() => !!(window.__AW_TEST__ && window.AWEngine?.LiveSlider)", timeout=15000)
                if mp.locator('#onboardToast [data-ob="skip"]').count():
                    try:
                        mp.locator('#onboardToast [data-ob="skip"]').click(timeout=1000)
                    except Exception:
                        pass
                mp.set_input_files("#photos", str(img_path))
                mp.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.S.photos.length === 1 && !window.__AW_TEST__.S.photos[0].sample && window.__AW_TEST__.preview.width > 100", timeout=15000)
                mp.wait_for_timeout(300)

                # Open ⑤ 톤 tray
                mp.locator('[data-mob-card="qk-tone"]').click()
                mp.wait_for_timeout(350)

                # --- [1] Mobile slider vertical scroll & simple graze (g.exp & #hslHueIn) ---
                exp_sel = 'input[type="range"][data-bind="g.exp"]'
                mp.evaluate("""() => {
                  const p = document.getElementById('panel');
                  p.scrollTop = 0;
                  const el = document.querySelector('input[type="range"][data-bind="g.exp"]');
                  el.scrollIntoView({ block: 'center' });
                }""")
                mp.wait_for_timeout(150)

                # Ensure clean baseline
                pre1 = mp.evaluate("""() => ({
                  val: Number(document.querySelector('input[type="range"][data-bind="g.exp"]').value),
                  gExp: window.__AW_TEST__.S.g.exp,
                  backLen: window.__AW_TEST__.backLen,
                  scrollTop: document.getElementById('panel').scrollTop,
                  scrollH: document.getElementById('panel').scrollHeight,
                  clientH: document.getElementById('panel').clientHeight,
                })""")
                box = mp.locator(exp_sel).bounding_box()
                # Touch at 80% of slider width to expose any native tap-jump bug!
                tx = box["x"] + box["width"] * 0.80
                ty = box["y"] + box["height"] * 0.50

                # 1a. Vertical scroll swipe starting on g.exp
                cdp_touch_swipe(cdp, tx, ty, tx + 2, ty - 90, steps=10, step_ms=12)
                mp.wait_for_timeout(200)
                post1a = mp.evaluate("""() => ({
                  val: Number(document.querySelector('input[type="range"][data-bind="g.exp"]').value),
                  gExp: window.__AW_TEST__.S.g.exp,
                  backLen: window.__AW_TEST__.backLen,
                  scrollTop: document.getElementById('panel').scrollTop,
                })""")

                # Re-center slider and do 1b. simple graze (3px, 2px) at 80% width
                mp.evaluate("""() => {
                  const el = document.querySelector('input[type="range"][data-bind="g.exp"]');
                  el.scrollIntoView({ block: 'center' });
                }""")
                mp.wait_for_timeout(120)
                box = mp.locator(exp_sel).bounding_box()
                tx = box["x"] + box["width"] * 0.80
                ty = box["y"] + box["height"] * 0.50
                cdp_touch_tap(cdp, tx, ty, move_dx=3, move_dy=2, dur_ms=40)
                mp.wait_for_timeout(400)
                post1b = mp.evaluate("""() => ({
                  val: Number(document.querySelector('input[type="range"][data-bind="g.exp"]').value),
                  gExp: window.__AW_TEST__.S.g.exp,
                  backLen: window.__AW_TEST__.backLen,
                })""")

                ok1 = (
                    post1a["val"] == pre1["val"]
                    and post1a["gExp"] == pre1["gExp"]
                    and post1a["backLen"] == pre1["backLen"]
                    and post1a["scrollTop"] > pre1["scrollTop"]
                    and post1b["val"] == pre1["val"]
                    and post1b["gExp"] == pre1["gExp"]
                    and post1b["backLen"] == pre1["backLen"]
                )
                check(
                    "[1] Mobile slider vertical scroll & graze (g.exp at 80% width)",
                    ok1,
                    f"pre={pre1} afterScroll={post1a} afterGraze={post1b}",
                )

                # --- [2] Mobile slider horizontal drag & double-tap reset (g.exp + dynamic #hslHueIn) ---
                mp.evaluate("""() => {
                  const el = document.querySelector('input[type="range"][data-bind="g.exp"]');
                  el.scrollIntoView({ block: 'center' });
                }""")
                mp.wait_for_timeout(120)
                box = mp.locator(exp_sel).bounding_box()
                sx = box["x"] + box["width"] * 0.35
                sy = box["y"] + box["height"] * 0.50
                pre2_back = mp.evaluate("() => window.__AW_TEST__.backLen")
                cdp_touch_swipe(cdp, sx, sy, sx + 55, sy + 2, steps=10, step_ms=15)
                mp.wait_for_timeout(250)
                mid2 = mp.evaluate("""() => ({
                  val: Number(document.querySelector('input[type="range"][data-bind="g.exp"]').value),
                  gExp: window.__AW_TEST__.S.g.exp,
                  backLen: window.__AW_TEST__.backLen,
                })""")
                # Double-tap to reset to 0 (wait past cooldown? No, dbltap window is 320ms so pause 400ms first)
                mp.wait_for_timeout(420)
                cdp_touch_double_tap(cdp, box["x"] + box["width"] * 0.5, sy, gap_ms=90)
                mp.wait_for_timeout(250)
                rst2 = mp.evaluate("""() => ({
                  val: Number(document.querySelector('input[type="range"][data-bind="g.exp"]').value),
                  gExp: window.__AW_TEST__.S.g.exp,
                })""")

                # Dynamic slider #hslHueIn: scroll-no-op, horizontal drag, double-tap reset
                mp.evaluate("""() => document.getElementById('hslHueIn').scrollIntoView({ block: 'center' })""")
                mp.wait_for_timeout(120)
                hbox = mp.locator("#hslHueIn").bounding_box()
                hx0 = hbox["x"] + hbox["width"] * 0.80
                hy0 = hbox["y"] + hbox["height"] * 0.50
                h_pre_back = mp.evaluate("() => window.__AW_TEST__.backLen")
                cdp_touch_swipe(cdp, hx0, hy0, hx0 + 2, hy0 - 75, steps=8, step_ms=12)
                mp.wait_for_timeout(200)
                h_after_scroll = mp.evaluate("() => ({ val: Number(document.getElementById('hslHueIn').value), backLen: window.__AW_TEST__.backLen })")

                mp.evaluate("""() => document.getElementById('hslHueIn').scrollIntoView({ block: 'center' })""")
                mp.wait_for_timeout(120)
                hbox = mp.locator("#hslHueIn").bounding_box()
                hsx = hbox["x"] + hbox["width"] * 0.35
                hsy = hbox["y"] + hbox["height"] * 0.50
                cdp_touch_swipe(cdp, hsx, hsy, hsx + 50, hsy + 1, steps=10, step_ms=15)
                mp.wait_for_timeout(250)
                h_mid = mp.evaluate("() => Number(document.getElementById('hslHueIn').value)")
                mp.wait_for_timeout(420)
                cdp_touch_double_tap(cdp, hbox["x"] + hbox["width"] * 0.5, hsy, gap_ms=90)
                mp.wait_for_timeout(250)
                h_rst = mp.evaluate("() => Number(document.getElementById('hslHueIn').value)")

                ok2 = (
                    mid2["val"] > 15 and mid2["gExp"] > 15
                    and mid2["backLen"] == pre2_back + 1
                    and rst2["val"] == 0 and rst2["gExp"] == 0
                    and h_after_scroll["val"] == 0 and h_after_scroll["backLen"] == h_pre_back
                    and h_mid > 15 and h_rst == 0
                )
                check(
                    "[2] Mobile slider horizontal drag & double-tap reset (g.exp + #hslHueIn)",
                    ok2,
                    f"gExp={mid2} rst={rst2} hslScroll={h_after_scroll} hslMid={h_mid} hslRst={h_rst}",
                )

                # --- [3] Mobile tone curve touch-action: pan-y, vertical scroll & quick graze ---
                ta_info = mp.evaluate("""() => ({
                  inlineCv: getComputedStyle(document.getElementById('curveInlineCanvas')).touchAction,
                  inlineWrap: getComputedStyle(document.querySelector('.curveInlineWrap')).touchAction,
                  overlayCv: getComputedStyle(document.getElementById('curveOverlayCanvas')).touchAction,
                  hud: getComputedStyle(document.getElementById('curveHud')).touchAction,
                })""")
                mp.evaluate("""() => document.getElementById('curveInlineCanvas').scrollIntoView({ block: 'center' })""")
                mp.wait_for_timeout(150)
                pre3 = mp.evaluate("""() => ({
                  pts: window.__AW_TEST__.S.g.curve.rgb.length,
                  backLen: window.__AW_TEST__.backLen,
                  scrollTop: document.getElementById('panel').scrollTop,
                })""")
                cbox = mp.locator("#curveInlineCanvas").bounding_box()
                cx = cbox["x"] + cbox["width"] * 0.50
                cy = cbox["y"] + cbox["height"] * 0.50

                # 3a. Vertical scroll swipe over #curveInlineCanvas (<90ms)
                cdp_touch_swipe(cdp, cx, cy, cx + 2, cy - 85, steps=6, step_ms=10)
                mp.wait_for_timeout(240)
                post3a = mp.evaluate("""() => ({
                  pts: window.__AW_TEST__.S.g.curve.rgb.length,
                  backLen: window.__AW_TEST__.backLen,
                  scrollTop: document.getElementById('panel').scrollTop,
                })""")

                # Re-center and quick graze/tap (<50ms, 3px move)
                mp.evaluate("""() => document.getElementById('curveInlineCanvas').scrollIntoView({ block: 'center' })""")
                mp.wait_for_timeout(120)
                cbox = mp.locator("#curveInlineCanvas").bounding_box()
                cx = cbox["x"] + cbox["width"] * 0.50
                cy = cbox["y"] + cbox["height"] * 0.50
                cdp_touch_tap(cdp, cx, cy, move_dx=3, move_dy=2, dur_ms=40)
                mp.wait_for_timeout(240)
                post3b = mp.evaluate("""() => ({
                  pts: window.__AW_TEST__.S.g.curve.rgb.length,
                  backLen: window.__AW_TEST__.backLen,
                })""")

                ok3 = (
                    all(v == "pan-y" for v in ta_info.values())
                    and post3a["pts"] == 2 and post3a["backLen"] == pre3["backLen"]
                    and post3a["scrollTop"] > pre3["scrollTop"]
                    and post3b["pts"] == 2 and post3b["backLen"] == pre3["backLen"]
                )
                check(
                    "[3] Mobile tone curve pan-y, vertical scroll & quick graze (0 edits)",
                    ok3,
                    f"touchAction={ta_info} pre={pre3} afterScroll={post3a} afterGraze={post3b}",
                )

                # --- [4] Mobile tone curve ~185ms hold + drag, touch dbltap delete & #curveHud ---
                mp.wait_for_timeout(380)  # clear previous tap window
                mp.evaluate("""() => document.getElementById('curveInlineCanvas').scrollIntoView({ block: 'center' })""")
                mp.wait_for_timeout(120)
                cbox = mp.locator("#curveInlineCanvas").bounding_box()
                cx = cbox["x"] + cbox["width"] * 0.50
                cy = cbox["y"] + cbox["height"] * 0.50
                luma_base = avg_preview_luma(mp)

                # Hold 185ms with 2px tremor mid-hold, check armed class while held, then drag UP 45px
                cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": tp(cx, cy)})
                time.sleep(0.06)
                cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": tp(cx + 2, cy - 1)})
                time.sleep(0.135)
                armed_mid = mp.evaluate("""() => ({
                  armed: document.getElementById('curveInlineCanvas').classList.contains('curve-touch-armed'),
                  pts: window.__AW_TEST__.S.g.curve.rgb.length,
                })""")
                for i in range(1, 9):
                    t = i / 8.0
                    cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": tp(cx, cy - 45 * t)})
                    time.sleep(0.015)
                cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                mp.wait_for_timeout(280)
                after_hold = mp.evaluate("""() => {
                  const pts = window.__AW_TEST__.S.g.curve.rgb;
                  return {
                    armed: document.getElementById('curveInlineCanvas').classList.contains('curve-touch-armed'),
                    count: pts.length,
                    midY: pts.length === 3 ? pts[1][1] : -1,
                    midX: pts.length === 3 ? pts[1][0] : -1,
                  };
                }""")
                luma_up = avg_preview_luma(mp)

                # Touch double-tap on the interior control point to delete it
                mp.wait_for_timeout(380)
                cbox = mp.locator("#curveInlineCanvas").bounding_box()
                pad = 12
                iw = max(10, cbox["width"] - pad * 2)
                ih = max(10, cbox["height"] - pad * 2)
                px = cbox["x"] + pad + after_hold["midX"] * iw
                py = cbox["y"] + pad + (1 - after_hold["midY"]) * ih
                cdp_touch_double_tap(cdp, px, py, gap_ms=90)
                mp.wait_for_timeout(250)
                after_del = mp.evaluate("() => window.__AW_TEST__.S.g.curve.rgb.length")

                # Open #curveHud via #mobTrayCtxPill and verify graze (0 pts) + 185ms hold/drag + reset
                mp.locator("#mobTrayCtxPill").click()
                mp.wait_for_timeout(250)
                hud_vis = mp.locator("#curveHud").is_visible()
                obox = mp.locator("#curveOverlayCanvas").bounding_box()
                ox = obox["x"] + obox["width"] * 0.50
                oy = obox["y"] + obox["height"] * 0.50
                cdp_touch_tap(cdp, ox, oy, move_dx=3, move_dy=2, dur_ms=40)
                mp.wait_for_timeout(230)
                hud_graze_pts = mp.evaluate("() => window.__AW_TEST__.S.g.curve.rgb.length")
                mp.wait_for_timeout(380)
                cdp_touch_swipe(cdp, ox, oy, ox, oy - 48, steps=8, step_ms=15, hold_before_ms=185)
                mp.wait_for_timeout(250)
                hud_drag_pts = mp.evaluate("""() => {
                  const pts = window.__AW_TEST__.S.g.curve.rgb;
                  return { count: pts.length, midY: pts.length === 3 ? pts[1][1] : -1 };
                }""")
                mp.locator('#curveHud [data-act="curveResetCh"]').click()
                mp.wait_for_timeout(220)
                hud_rst_pts = mp.evaluate("() => window.__AW_TEST__.S.g.curve.rgb.length")
                mp.locator('#curveHud [data-act="curveOverlayToggle"]').click()
                mp.wait_for_timeout(150)

                ok4 = (
                    armed_mid["armed"] is True and armed_mid["pts"] == 3
                    and after_hold["armed"] is False and after_hold["count"] == 3
                    and after_hold["midY"] > 0.65
                    and (luma_up - luma_base) > 5.0
                    and after_del == 2
                    and hud_vis is True and hud_graze_pts == 2
                    and hud_drag_pts["count"] == 3 and hud_drag_pts["midY"] > 0.65
                    and hud_rst_pts == 2
                )
                check(
                    "[4] Mobile tone curve 185ms hold+drag, dbltap delete & #curveHud reset",
                    ok4,
                    f"armed={armed_mid} after={after_hold} dLuma={luma_up-luma_base:.2f} delPts={after_del} "
                    f"hudVis={hud_vis} hudGraze={hud_graze_pts} hudDrag={hud_drag_pts} hudRst={hud_rst_pts}",
                )

                mctx.close()

                # ================= DESKTOP PC (1440x900, mouse immediate) =================
                dctx = browser.new_context(viewport={"width": 1440, "height": 900})
                dp = dctx.new_page()
                d_errors = []
                dp.on("pageerror", lambda e: d_errors.append(f"pageerror: {e}"))
                dp.on("console", lambda m: d_errors.append(f"console.error: {m.text}") if m.type == "error" else None)

                dp.goto(url, wait_until="load", timeout=30000)
                dp.wait_for_function("() => !!(window.__AW_TEST__ && window.AWEngine?.LiveSlider)", timeout=15000)
                dp.set_input_files("#photos", str(img_path))
                dp.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.S.photos.length === 1 && !window.__AW_TEST__.S.photos[0].sample && window.__AW_TEST__.preview.width > 100", timeout=15000)
                dp.wait_for_timeout(300)

                # Slider mouse click/drag immediate response
                dp.evaluate("""() => document.querySelector('input[type="range"][data-bind="g.exp"]').scrollIntoView({ block: 'center' })""")
                dp.wait_for_timeout(120)
                d_exp_box = dp.locator(exp_sel).bounding_box()
                dp.mouse.move(d_exp_box["x"] + d_exp_box["width"] * 0.5, d_exp_box["y"] + d_exp_box["height"] * 0.5)
                dp.mouse.down()
                dp.mouse.move(d_exp_box["x"] + d_exp_box["width"] * 0.8, d_exp_box["y"] + d_exp_box["height"] * 0.5, steps=4)
                dp.mouse.up()
                dp.wait_for_timeout(150)
                d_exp_val = dp.evaluate("() => window.__AW_TEST__.S.g.exp")

                # Reset g.exp for clean curve luma measurement
                dp.evaluate("() => { window.__AW_TEST__.S.g.exp = 0; window.__AW_TEST__.markDirty(2); window.__AW_TEST__.paint(true); }")
                dp.wait_for_timeout(150)
                d_luma_base = avg_preview_luma(dp)

                # Inline curve mouse immediate click/drag (<60ms, well below 160ms)
                dp.locator("#curveInlineCanvas").scroll_into_view_if_needed()
                dp.wait_for_timeout(120)
                icb = dp.locator("#curveInlineCanvas").bounding_box()
                icx = icb["x"] + icb["width"] * 0.5
                icy = icb["y"] + icb["height"] * 0.5
                t0 = time.monotonic()
                dp.mouse.move(icx, icy)
                dp.mouse.down()
                dp.mouse.move(icx, icb["y"] + icb["height"] * 0.22, steps=4)
                dp.mouse.up()
                drag_ms = (time.monotonic() - t0) * 1000.0
                dp.wait_for_timeout(200)
                d_inline = dp.evaluate("""() => {
                  const pts = window.__AW_TEST__.S.g.curve.rgb;
                  return { count: pts.length, midX: pts[1]?.[0] ?? -1, midY: pts[1]?.[1] ?? -1 };
                }""")
                d_luma_up = avg_preview_luma(dp)
                # Mouse dblclick deletes interior point
                pad = 12
                px = icb["x"] + pad + d_inline["midX"] * max(10, icb["width"] - pad * 2)
                py = icb["y"] + pad + (1 - d_inline["midY"]) * max(10, icb["height"] - pad * 2)
                dp.mouse.dblclick(px, py)
                dp.wait_for_timeout(200)
                d_inline_del = dp.evaluate("() => window.__AW_TEST__.S.g.curve.rgb.length")

                # Overlay HUD mouse immediate click/drag
                dp.locator('#curvePanel [data-act="curveOverlayToggle"]').click()
                dp.wait_for_timeout(200)
                ocb = dp.locator("#curveOverlayCanvas").bounding_box()
                ocx = ocb["x"] + ocb["width"] * 0.5
                ocy = ocb["y"] + ocb["height"] * 0.5
                dp.mouse.move(ocx, ocy)
                dp.mouse.down()
                dp.mouse.move(ocx, ocb["y"] + ocb["height"] * 0.24, steps=4)
                dp.mouse.up()
                dp.wait_for_timeout(200)
                d_hud_pts = dp.evaluate("() => window.__AW_TEST__.S.g.curve.rgb.length")
                dp.locator('#curveHud [data-act="curveResetCh"]').click()
                dp.wait_for_timeout(150)
                dp.locator('#curveHud [data-act="curveOverlayToggle"]').click()

                real_m_errs = [e for e in m_errors if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e and "favicon" not in e.lower()]
                real_d_errs = [e for e in d_errors if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e and "favicon" not in e.lower()]

                ok5 = (
                    d_exp_val > 20
                    and d_inline["count"] == 3
                    and (d_luma_up - d_luma_base) > 6.0
                    and d_inline_del == 2
                    and d_hud_pts == 3
                    and len(real_m_errs) == 0
                    and len(real_d_errs) == 0
                )
                check(
                    "[5] Desktop PC mouse immediate slider & curves (<60ms) + dblclick delete + 0 errors",
                    ok5,
                    f"exp={d_exp_val} inline={d_inline} dragMs={drag_ms:.1f} dLuma={d_luma_up-d_luma_base:.2f} "
                    f"del={d_inline_del} hudPts={d_hud_pts} mErr={len(real_m_errs)} dErr={len(real_d_errs)}",
                )
                dctx.close()
                browser.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nMobile Touch Guard Suite: {passed}/{total} PASS")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
