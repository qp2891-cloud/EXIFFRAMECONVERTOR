#!/usr/bin/env python3
"""Phase C AI Eraser Verification Suite (프레임/보정 > AI 보정 전용).

Verifies against real Google Chrome with COOP/COEP/CORP headers:
  1. Strict Placement:
     - NOT present in 빠른 보정 (quickMode === true), .qkOrderBar === 7
     - Present & visible in 프레임/보정 > AI 보정 on Desktop (1440x900) and Mobile (390x844 tab-ai -> sub-dock 지우개)
  2. Smart Healing (0MB · <50ms) Quality & outerChanged === 0:
     - Synthetic textured portrait skin + dark blemish spot + stray hair
     - Real pointer drag (pointerdown -> pointermove -> pointerup) across blemish
     - Asserts patch.ms < 50ms, blemish strongly lifted toward skin tone, AND EVERY pixel outside
       (rx, ry, rw, rh) has exact 0 RGB diff (outerChanged === 0)!
  3. LaMa R2 Wiring, Uncached Download Modal & 512px ROI Composite:
     - Static check: worker.js ALLOWED_R2_MODELS has 'lama_fp16.onnx', engine/models.js has 'lama-inpaint' (Apache-2.0)
     - Clicking [AI 지우개 (R2 LaMa)] when uncached opens #modal (고급 AI 모델 다운로드) and cancel reverts to 'smart'
     - Direct buildPatchFromInpaint512 + compositePatches guarantees outerChanged === 0
  4. Mobile Gesture Conflict Guard (390x844):
     - With eraserToolOn === true, dragging across #preview creates a patch without panning or triggering #mobOrigHoldBadge
  5. Undo/Clear + 2-Layer Autosave Reload Round-Trip + Zero JS/Console Errors
"""
from __future__ import annotations

import base64
import functools
import http.server
import io
import socketserver
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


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


def start_server(directory: Path):
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(CoopHandler, directory=str(directory)))
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{port}/index.html"


def make_blemish_portrait(path: Path, W=900, H=600):
    rng = np.random.default_rng(42)
    # Warm smooth textured skin backdrop
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[:, :, 0] = 212
    arr[:, :, 1] = 172
    arr[:, :, 2] = 148
    # Subtle natural pore noise
    noise = rng.normal(0, 3.0, (H, W, 1)).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(img)
    # High-contrast dark blemish spot at center (450, 300) radius 12px
    draw.ellipse([438, 288, 462, 312], fill=(42, 24, 22))
    # Thin dark stray hair near (260, 220) -> (320, 280)
    draw.line([(260, 220), (320, 280)], fill=(26, 20, 22), width=3)
    img.save(path, "PNG")


def grab_preview_rgb(page):
    url = page.evaluate("() => window.__AW_TEST__.preview.toDataURL('image/png')")
    raw = base64.b64decode(url.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)


def main():
    results = []
    js_errors, con_errors = [], []

    def rec(name, ok, detail=""):
        results.append((name, ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    # Static R2 & License Check
    worker_src = (REPO / "worker.js").read_text(encoding="utf-8")
    models_src = (REPO / "engine" / "models.js").read_text(encoding="utf-8")
    static_ok = (
        "'lama_fp16.onnx'" in worker_src
        and "'lama-inpaint'" in models_src
        and "/r2-models/lama_fp16.onnx" in models_src
        and "Apache-2.0" in models_src
    )

    with tempfile.TemporaryDirectory() as td:
        img_path = Path(td) / "blemish.png"
        make_blemish_portrait(img_path)
        src_arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
        src_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")

        httpd, url = start_server(REPO)
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=CHROME,
                    headless=True,
                    args=["--disable-dev-shm-usage", "--enable-webgl", "--ignore-gpu-blocklist"],
                )

                # --- Desktop 1440x900 ---
                d_ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                page = d_ctx.new_page()
                page.on("pageerror", lambda e: js_errors.append("desk:" + str(e)))
                page.on(
                    "console",
                    lambda m: con_errors.append("desk:" + m.text)
                    if m.type == "error" and "Failed to load resource" not in m.text
                    else None,
                )
                page.goto(url, wait_until="load", timeout=30000)
                page.wait_for_function("() => !!window.__AW_TEST__ && !!window.AWEngine?.AiEraser", timeout=20000)
                page.locator("#photos").set_input_files(str(img_path))
                page.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.photo()?.name === 'blemish.png'", timeout=15000)
                page.wait_for_timeout(250)

                # [1/5] Strict Placement Check (Desktop)
                qk_check = page.evaluate("""() => ({
                    quickMode: window.__AW_TEST__.S.quickMode,
                    eraserInQuick: !!document.getElementById('aiEraserPanel'),
                    qkBars: document.querySelectorAll('.qkOrderBar').length
                })""")
                page.locator('[data-act="single"]').click()
                page.wait_for_timeout(150)
                page.locator('[data-act="tab"][data-v="grade"]').click()
                page.wait_for_timeout(150)
                page.locator('[data-act="gradeSub"][data-v="ai"]').click()
                page.wait_for_selector("#aiEraserPanel", state="visible", timeout=5000)
                ai_check = page.evaluate("""() => ({
                    present: !!document.getElementById('aiEraserPanel'),
                    hasSmart: !!document.querySelector('[data-act="eraserMode"][data-v="smart"]'),
                    hasLama: !!document.querySelector('[data-act="eraserMode"][data-v="lama"]'),
                    hasBrush: !!document.getElementById('eraserBrushIn')
                })""")
                rec(
                    "[1/5] Strict Placement (hidden in Quick Mode, visible in Grade > AI)",
                    (not qk_check["eraserInQuick"]) and qk_check["qkBars"] == 7 and all(ai_check.values()),
                    f"quick={qk_check}, gradeAI={ai_check}",
                )

                # [2/5] Smart Healing (0MB, <50ms) + blemish lift + outerChanged === 0
                orig_preview = grab_preview_rgb(page)
                page.locator('[data-act="eraserToggle"]').click()
                page.wait_for_timeout(100)
                pv_box = page.locator("#preview").bounding_box()
                # Brush over center blemish (450, 300) == (0.5, 0.5)
                cx = pv_box["x"] + pv_box["width"] * 0.5
                cy = pv_box["y"] + pv_box["height"] * 0.5
                page.mouse.move(cx - 10, cy)
                page.mouse.down()
                page.mouse.move(cx, cy, steps=4)
                page.mouse.move(cx + 10, cy, steps=4)
                page.mouse.up()
                page.wait_for_function("() => (window.__AW_TEST__.photo()?.eraserPatches?.length || 0) === 1", timeout=5000)
                page.wait_for_timeout(200)

                heal_metrics = page.evaluate(
                    """async (b64) => {
                        const p = window.__AW_TEST__.photo();
                        const ep = p.eraserPatches[0];
                        const img = new Image();
                        img.src = 'data:image/png;base64,' + b64;
                        await img.decode();
                        const cBase = document.createElement('canvas');
                        cBase.width = img.width; cBase.height = img.height;
                        const gb = cBase.getContext('2d', { willReadFrequently: true });
                        gb.drawImage(img, 0, 0);
                        const baseData = gb.getImageData(0, 0, img.width, img.height).data;

                        const cOut = document.createElement('canvas');
                        cOut.width = img.width; cOut.height = img.height;
                        const go = cOut.getContext('2d', { willReadFrequently: true });
                        go.drawImage(img, 0, 0);
                        window.AWEngine.AiEraser.compositePatches(go, img.width, img.height, p.eraserPatches);
                        const outData = go.getImageData(0, 0, img.width, img.height).data;

                        let outerChanged = 0, innerSumB = 0, innerSumO = 0, innerCnt = 0;
                        const { rx, ry, rw, rh } = ep;
                        for (let y = 0; y < img.height; y++) {
                            for (let x = 0; x < img.width; x++) {
                                const i = (y * img.width + x) * 4;
                                const inBox = x >= rx && x < rx + rw && y >= ry && y < ry + rh;
                                if (!inBox) {
                                    if (outData[i] !== baseData[i] || outData[i+1] !== baseData[i+1] || outData[i+2] !== baseData[i+2]) {
                                        outerChanged++;
                                    }
                                }
                                if (Math.hypot(x - 450, y - 300) <= 9) {
                                    innerSumB += (baseData[i] + baseData[i+1] + baseData[i+2]) / 3;
                                    innerSumO += (outData[i] + outData[i+1] + outData[i+2]) / 3;
                                    innerCnt++;
                                }
                            }
                        }
                        return {
                            mode: ep.mode,
                            ms: ep.ms,
                            roi: [rx, ry, rw, rh],
                            outerChanged,
                            spotBase: Number((innerSumB / Math.max(1, innerCnt)).toFixed(1)),
                            spotOut: Number((innerSumO / Math.max(1, innerCnt)).toFixed(1))
                        };
                    }""",
                    src_b64,
                )
                rec(
                    "[2/5] Smart Healing (<50ms, blemish removed, outerChanged === 0)",
                    heal_metrics["mode"] == "smart"
                    and heal_metrics["ms"] < 50.0
                    and heal_metrics["outerChanged"] == 0
                    and (heal_metrics["spotOut"] - heal_metrics["spotBase"]) > 100.0,
                    str(heal_metrics),
                )

                # [3/5] LaMa R2 wiring, uncached modal, and buildPatchFromInpaint512 outerChanged === 0
                page.locator('[data-act="eraserMode"][data-v="lama"]').click()
                page.wait_for_selector("#r2DlCancel", timeout=5000)
                modal_txt = page.locator("#modbody").inner_text()
                modal_ok = "LaMa" in modal_txt and "102MB" in modal_txt
                page.locator("#r2DlCancel").click()
                page.wait_for_timeout(150)
                after_cancel_mode = page.evaluate("() => window.__AW_TEST__.eraserMode")
                lama_roi_outer = page.evaluate(
                    """async (b64) => {
                        const AE = window.AWEngine.AiEraser;
                        const img = new Image();
                        img.src = 'data:image/png;base64,' + b64;
                        await img.decode();
                        const sz = 512;
                        const inp = new Uint8ClampedArray(sz * sz * 4);
                        for (let i = 0; i < sz * sz; i++) { inp[i*4]=210; inp[i*4+1]=170; inp[i*4+2]=146; inp[i*4+3]=255; }
                        const patch = AE.buildPatchFromInpaint512(inp, { cx: 200, cy: 50, side: 500 }, img.width, img.height, [{x:0.5,y:0.5}], 3.5);
                        const cB = document.createElement('canvas'); cB.width = img.width; cB.height = img.height;
                        const gB = cB.getContext('2d', { willReadFrequently: true }); gB.drawImage(img, 0, 0);
                        const bD = gB.getImageData(0, 0, img.width, img.height).data;
                        const cO = document.createElement('canvas'); cO.width = img.width; cO.height = img.height;
                        const gO = cO.getContext('2d', { willReadFrequently: true }); gO.drawImage(img, 0, 0);
                        AE.compositePatches(gO, img.width, img.height, [patch]);
                        const oD = gO.getImageData(0, 0, img.width, img.height).data;
                        let outerChanged = 0;
                        for (let y = 0; y < img.height; y++) for (let x = 0; x < img.width; x++) {
                            if (x >= patch.rx && x < patch.rx + patch.rw && y >= patch.ry && y < patch.ry + patch.rh) continue;
                            const i = (y * img.width + x) * 4;
                            if (oD[i] !== bD[i] || oD[i+1] !== bD[i+1] || oD[i+2] !== bD[i+2]) outerChanged++;
                        }
                        return { outerChanged, mode: patch.mode, roi: [patch.rx, patch.ry, patch.rw, patch.rh] };
                    }""",
                    src_b64,
                )
                rec(
                    "[3/5] LaMa R2 Modal, Registry & 512px ROI outerChanged === 0",
                    static_ok and modal_ok and after_cancel_mode == "smart" and lama_roi_outer["outerChanged"] == 0,
                    f"static={static_ok}, modal={modal_ok}, afterCancel={after_cancel_mode}, roi={lama_roi_outer}",
                )

                # [4/5] Undo + 2-Layer Autosave Reload Round-Trip
                pre_reload_px = grab_preview_rgb(page)
                page.evaluate("() => window.__AW_TEST__.saveSessionSnapshot(false)")
                page.wait_for_timeout(200)
                page.reload(wait_until="load", timeout=30000)
                page.wait_for_selector("#sessRestoreGo", timeout=15000)
                page.locator("#sessRestoreGo").click()
                page.wait_for_function("() => !window.__AW_TEST__.busy && (window.__AW_TEST__.photo()?.eraserPatches?.length || 0) === 1", timeout=15000)
                page.wait_for_timeout(300)
                post_px = grab_preview_rgb(page)
                mad_vs_pre = float(np.abs(post_px - pre_reload_px).mean()) if post_px.shape == pre_reload_px.shape else 999.0
                mad_vs_orig = float(np.abs(post_px - orig_preview).mean()) if post_px.shape == orig_preview.shape else 0.0
                # Test undo/clear on restored session
                page.locator('[data-act="single"]').click()
                page.locator('[data-act="tab"][data-v="grade"]').click()
                page.locator('[data-act="gradeSub"][data-v="ai"]').click()
                page.locator('[data-act="eraserUndo"]').click()
                page.wait_for_timeout(200)
                after_undo_cnt = page.evaluate("() => window.__AW_TEST__.photo()?.eraserPatches?.length || 0")
                after_undo_px = grab_preview_rgb(page)
                undo_diff = float(np.abs(after_undo_px - orig_preview).mean()) if after_undo_px.shape == orig_preview.shape else 999.0
                rec(
                    "[4/5] 2-Layer Autosave Reload Round-Trip & Undo",
                    mad_vs_pre < 1.5 and mad_vs_orig > 0.1 and after_undo_cnt == 0 and undo_diff < 0.05,
                    f"mad_vs_pre={mad_vs_pre:.3f}, mad_vs_orig={mad_vs_orig:.3f}, afterUndo={after_undo_cnt}, undoDiff={undo_diff:.3f}",
                )
                d_ctx.close()

                # [5/5] Mobile 390x844 Sub-Dock & Gesture Conflict Guard
                m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
                mp = m_ctx.new_page()
                mp.on("pageerror", lambda e: js_errors.append("mob:" + str(e)))
                mp.on(
                    "console",
                    lambda m: con_errors.append("mob:" + m.text)
                    if m.type == "error" and "Failed to load resource" not in m.text
                    else None,
                )
                mp.goto(url, wait_until="load", timeout=30000)
                mp.wait_for_function("() => !!window.__AW_TEST__ && !!window.AWEngine?.AiEraser", timeout=20000)
                mp.locator("#photos").set_input_files(str(img_path))
                mp.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.photo()?.name === 'blemish.png'", timeout=15000)
                mp.wait_for_timeout(250)
                # Switch to single mode -> open AI 보정 -> sub-dock 지우개
                mp.evaluate("() => document.querySelector('[data-act=\"single\"]')?.click()")
                mp.wait_for_timeout(200)
                mp.locator('[data-mob-card="tab-ai"]').click()
                mp.wait_for_timeout(250)
                mp.locator('[data-mob-subsec="eraser"]').click()
                mp.wait_for_selector("#aiEraserPanel", state="visible", timeout=5000)
                mp.locator('[data-act="eraserToggle"]').click()
                mp.wait_for_timeout(100)
                mb = mp.locator("#preview").bounding_box()
                mcx, mcy = mb["x"] + mb["width"] * 0.5, mb["y"] + mb["height"] * 0.5
                mp.mouse.move(mcx - 8, mcy)
                mp.mouse.down()
                mp.mouse.move(mcx + 8, mcy, steps=4)
                mp.mouse.up()
                mp.wait_for_function("() => (window.__AW_TEST__.photo()?.eraserPatches?.length || 0) === 1", timeout=5000)
                mp.wait_for_timeout(150)
                mob_info = mp.evaluate("""() => ({
                    patches: window.__AW_TEST__.photo()?.eraserPatches?.length || 0,
                    transform: getComputedStyle(document.getElementById('preview')).transform,
                    holdHidden: document.getElementById('mobOrigHoldBadge').hidden
                })""")
                m_ctx.close()
                browser.close()

                no_pan = "matrix(1, 0, 0, 1, 0, 0)" in mob_info["transform"] or mob_info["transform"] == "none"
                rec(
                    "[5/5] Mobile 390x844 Sub-Dock, Gesture Guard & Zero JS/Console Errors",
                    mob_info["patches"] == 1 and no_pan and mob_info["holdHidden"] and len(js_errors) == 0 and len(con_errors) == 0,
                    f"{mob_info}, jsErr={len(js_errors)}, conErr={len(con_errors)}",
                )
        finally:
            httpd.shutdown()

    if js_errors:
        print("JS ERRORS:", js_errors, flush=True)
    if con_errors:
        print("CONSOLE ERRORS:", con_errors, flush=True)
    passed = sum(1 for _, ok in results if ok)
    print(f"\nPhase C AI Eraser Suite: {passed}/{len(results)} PASS", flush=True)
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
