#!/usr/bin/env python3
"""Regression test for Stage-Light Auto-Detection No-Stage-Light Gate & Red/Pink Skin Protection.

Verifies:
1. Natural-light portrait (skin + brown/beige coat + neutral street/sky + small red car taillight/sign):
   - Auto stage-light detection returns detected=False (does NOT force Red 354deg @ 80%).
   - Canvas pixels remain 100% untouched; exact guidance toast is shown.
2. Natural-light edge cases (large brown/maroon jacket, bright red sweater in daylight, warm golden-hour):
   - All return detected=False (no false stage-light activation).
3. Real Red (354deg), Magenta (312deg), and Blue (242deg) stage-light concert portraits:
   - Auto detection succeeds with matching castLabel & meaningful cast neutralization.
   - Under Red/Pink stage light (both auto & manual 80% + rim 70% with segMask/cmMc),
     face & hand skin preserves warm rosy OKLab chroma and never turns gray.
4. Zero JS/console errors.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socketserver
import sys
import threading
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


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
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, port


def make_natural_portrait_brown_and_red_prop(path: Path):
    """Natural daylight portrait: overcast sky/gray street + brown coat + skin + hands + small red taillight/sign."""
    w, h = 900, 600
    img = Image.new("RGB", (w, h), (168, 174, 182))
    d = ImageDraw.Draw(img)
    # Bright neutral overcast sky top + neutral street bottom
    d.rectangle([0, 0, w, 240], fill=(214, 218, 224))
    d.rectangle([0, 240, w, h], fill=(122, 126, 130))
    # White building facade on left (neutral highlights)
    d.rectangle([20, 120, 230, 440], fill=(228, 229, 232))
    # Person wearing warm brown/camel coat (large area)
    d.rounded_rectangle([310, 270, 590, 595], radius=48, fill=(134, 88, 62))
    # Darker brown/burgundy scarf accent
    d.rectangle([380, 255, 520, 320], fill=(108, 62, 54))
    # Hair
    d.ellipse([365, 70, 535, 225], fill=(42, 34, 30))
    # Healthy natural face skin + rosy cheeks
    d.ellipse([388, 102, 512, 258], fill=(214, 170, 146))
    d.ellipse([402, 180, 434, 206], fill=(212, 152, 136))
    d.ellipse([466, 180, 498, 206], fill=(212, 152, 136))
    # Natural hands visible in lower foreground
    d.ellipse([348, 430, 412, 496], fill=(208, 162, 138))
    d.ellipse([488, 430, 552, 496], fill=(208, 162, 138))
    # Small red car brake light & red street sign (~3.5% area)
    d.rounded_rectangle([720, 285, 815, 345], radius=8, fill=(235, 36, 44))
    d.ellipse([95, 165, 165, 235], fill=(225, 40, 48))
    img.save(path, "PNG")


def make_natural_red_sweater(path: Path):
    """Natural daylight portrait wearing a bright red sweater against neutral sky/wall."""
    w, h = 900, 600
    img = Image.new("RGB", (w, h), (218, 222, 226))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 340, w, h], fill=(162, 166, 170))
    # Bright red sweater (~20% area, localized lower-center)
    d.rounded_rectangle([300, 270, 600, 595], radius=44, fill=(202, 38, 48))
    d.ellipse([370, 75, 530, 220], fill=(38, 32, 28))
    d.ellipse([392, 105, 508, 258], fill=(214, 170, 146))
    img.save(path, "PNG")


def make_warm_golden_hour(path: Path):
    """Gentle warm golden-hour natural portrait (low-moderate warm tint, NOT neon stage light)."""
    w, h = 900, 600
    img = Image.new("RGB", (w, h), (214, 194, 170))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 280, w, h], fill=(148, 132, 114))
    d.rounded_rectangle([320, 280, 580, 595], radius=44, fill=(138, 116, 98))
    d.ellipse([388, 102, 512, 258], fill=(224, 184, 154))
    img.save(path, "PNG")


def make_stage_light_portrait(path: Path, mode: str):
    """Realistic concert stage portrait bathed in strong red, magenta, or blue stage lighting."""
    w, h = 900, 600
    if mode == "red":
        bg_top, bg_bot = (205, 26, 46), (118, 18, 32)
        beam_col = (244, 58, 76)
        coat_col = (142, 34, 48)
        face_col = (228, 92, 92)
        hand_col = (218, 88, 86)
        rim_col = (242, 46, 68)
    elif mode == "magenta":
        bg_top, bg_bot = (198, 40, 174), (104, 24, 96)
        beam_col = (236, 72, 214)
        coat_col = (128, 42, 118)
        face_col = (214, 114, 178)
        hand_col = (206, 110, 170)
        rim_col = (235, 58, 208)
    else:  # blue
        bg_top, bg_bot = (34, 62, 216), (20, 34, 128)
        beam_col = (68, 108, 244)
        coat_col = (38, 56, 148)
        face_col = (138, 146, 206)
        hand_col = (134, 142, 198)
        rim_col = (56, 96, 245)

    img = Image.new("RGB", (w, h), bg_top)
    d = ImageDraw.Draw(img)
    for y in range(0, h, 4):
        t = y / h
        c = tuple(int(bg_top[k] * (1 - t) + bg_bot[k] * t) for k in range(3))
        d.rectangle([0, y, w, min(h, y + 4)], fill=c)
    # Stage spotlight beams across upper/side background
    d.polygon([(80, 0), (260, 0), (420, 520), (160, 520)], fill=beam_col)
    d.polygon([(640, 0), (820, 0), (760, 520), (500, 520)], fill=beam_col)
    # Person with strong stage rim & cast
    d.rounded_rectangle([300, 260, 600, 595], radius=50, fill=rim_col)
    d.rounded_rectangle([318, 276, 582, 595], radius=44, fill=coat_col)
    d.ellipse([358, 66, 542, 232], fill=rim_col)
    d.ellipse([372, 80, 528, 224], fill=(48, 26, 36) if mode != "blue" else (24, 30, 58))
    d.ellipse([388, 102, 512, 258], fill=face_col)
    d.ellipse([348, 430, 412, 496], fill=hand_col)
    d.ellipse([488, 430, 552, 496], fill=hand_col)
    img.save(path, "PNG")


def run():
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = ""):
        results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    tmp_dir = ROOT / "tests"
    f_nat = tmp_dir / "_tmp_sl_natural.png"
    f_red_sw = tmp_dir / "_tmp_sl_nat_red_sweater.png"
    f_golden = tmp_dir / "_tmp_sl_nat_golden.png"
    f_red = tmp_dir / "_tmp_sl_stage_red.png"
    f_mag = tmp_dir / "_tmp_sl_stage_magenta.png"
    f_blue = tmp_dir / "_tmp_sl_stage_blue.png"

    make_natural_portrait_brown_and_red_prop(f_nat)
    make_natural_red_sweater(f_red_sw)
    make_warm_golden_hour(f_golden)
    make_stage_light_portrait(f_red, "red")
    make_stage_light_portrait(f_mag, "magenta")
    make_stage_light_portrait(f_blue, "blue")

    httpd, port = start_server()
    base_url = f"http://127.0.0.1:{port}/index.html"

    try:
        with sync_playwright() as p:
            launch_kw = {"headless": True}
            if os.path.exists(CHROME):
                launch_kw["executable_path"] = CHROME
            browser = p.chromium.launch(**launch_kw)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            errs: list[str] = []
            page.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
            page.on("console", lambda m: errs.append(f"console.error: {m.text}") if m.type == "error" else None)

            page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.detectStageCast && !!window.__AW_TEST__?.applyStageLightRemoval", timeout=20000)
            page.wait_for_timeout(350)
            if page.locator("#onboardToast [data-ob='skip']").count():
                try:
                    page.locator("#onboardToast [data-ob='skip']").click(timeout=1000)
                except Exception:
                    pass

            # 1. Natural-light portrait (skin + brown coat + small red taillight/sign) -> No-Stage-Light!
            page.set_input_files("#photos", str(f_nat))
            page.wait_for_function("() => window.__AW_TEST__.photo()?.name?.includes('_tmp_sl_natural')", timeout=15000)
            page.wait_for_timeout(250)
            r_nat = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const waitPaint = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
              // Prevent external MediaPipe seg fetch during unit check by attaching a clean person silhouette segMask
              const seg = document.createElement('canvas'); seg.width = 180; seg.height = 120;
              const sg = seg.getContext('2d');
              sg.fillStyle = '#fff';
              sg.fillRect(60, 14, 60, 106);
              p.segMask = { id: T.nextSegId(), canvas: seg };
              T.markDirty(1); T.paint(true); await waitPaint();
              const before = T.preview.getContext('2d').getImageData(0, 0, T.preview.width, T.preview.height).data.slice();
              const det = await T.runAutoStageLight(false);
              await waitPaint();
              const after = T.preview.getContext('2d').getImageData(0, 0, T.preview.width, T.preview.height).data;
              let maxDiff = 0;
              for (let i = 0; i < before.length; i += 16) maxDiff = Math.max(maxDiff, Math.abs(before[i] - after[i]));
              const toast = document.getElementById('toast')?.textContent?.trim() || '';
              return {
                detected: det.detected,
                confidence: det.confidence,
                metrics: det.metrics,
                slOn: !!(p.stageLight?.on),
                slStr: p.stageLight?.strength || 0,
                maxDiff,
                toast,
              };
            }""")
            ok1 = (
                (not r_nat["detected"])
                and (not r_nat["slOn"])
                and r_nat["slStr"] == 0
                and r_nat["maxDiff"] == 0
                and "강한 무대 색조명이 감지되지 않았습니다" in r_nat["toast"]
            )
            check("1. Natural-light portrait (skin + brown coat + small red props) rejected by No-Stage-Light gate", ok1, json.dumps(r_nat, ensure_ascii=False))

            # 2. Natural-light edge cases: bright red sweater in daylight + warm golden-hour -> No-Stage-Light!
            edge_res = {}
            for key, path in [("red_sweater", f_red_sw), ("golden_hour", f_golden)]:
                page.set_input_files("#photos", str(path))
                page.wait_for_function(f"() => window.__AW_TEST__.photo()?.name?.includes('{path.stem}')", timeout=15000)
                page.wait_for_timeout(150)
                edge_res[key] = page.evaluate("""async () => {
                  const T = window.__AW_TEST__;
                  const p = T.photo();
                  const seg = document.createElement('canvas'); seg.width = 180; seg.height = 120;
                  seg.getContext('2d').fillStyle = '#fff';
                  seg.getContext('2d').fillRect(60, 14, 60, 106);
                  p.segMask = { id: T.nextSegId(), canvas: seg };
                  const det = await T.runAutoStageLight(false);
                  return { detected: det.detected, confidence: det.confidence, slOn: !!(p.stageLight?.on), metrics: det.metrics };
                }""")
            ok2 = all((not v["detected"]) and (not v["slOn"]) for v in edge_res.values())
            check("2. Daylight red sweater & warm golden-hour portraits rejected (no false positives)", ok2, json.dumps(edge_res))

            # 3. Manual Red preset (354deg, str=80%, rim=70%) on natural-light skin & hands -> preserves warm vitality (NOT gray!)
            page.set_input_files("#photos", str(f_nat))
            page.wait_for_function("() => window.__AW_TEST__.photo()?.name?.includes('_tmp_sl_natural')", timeout=15000)
            page.wait_for_timeout(150)
            r_man_skin = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const ref = await T.resolvePhotoSrc(p, false);
              const img = ref.img;
              const w = 450, h = 300;
              const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
              const ctx = cv.getContext('2d', { willReadFrequently: true });
              ctx.drawImage(img, 0, 0, w, h);
              if (ref.owned) img.close?.();
              // Person seg mask + skin mask covering face & hands
              const seg = document.createElement('canvas'); seg.width = w; seg.height = h;
              const sg = seg.getContext('2d'); sg.fillStyle = '#fff';
              sg.fillRect(150, 35, 150, 265);
              const mcSkin = new Float32Array(w * h);
              const fillEllipse = (cx, cy, rx, ry) => {
                for (let y = Math.max(0, Math.floor(cy - ry)); y <= Math.min(h - 1, Math.ceil(cy + ry)); y++) {
                  for (let x = Math.max(0, Math.floor(cx - rx)); x <= Math.min(w - 1, Math.ceil(cx + rx)); x++) {
                    if (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1) mcSkin[y * w + x] = 1;
                  }
                }
              };
              fillEllipse(225, 90, 31, 39);   // face
              fillEllipse(190, 231, 16, 16);  // left hand
              fillEllipse(260, 231, 16, 16);  // right hand
              const sampleLab = (x, y) => {
                const d = ctx.getImageData(x, y, 1, 1).data;
                const [L, a, b] = T.rgbToOklab(d[0] / 255, d[1] / 255, d[2] / 255);
                return { rgb: [d[0], d[1], d[2]], L: +L.toFixed(4), a: +a.toFixed(4), b: +b.toFixed(4), C: +Math.hypot(a, b).toFixed(4) };
              };
              const faceBefore = sampleLab(225, 90);
              const handBefore = sampleLab(190, 231);
              const propBefore = sampleLab(384, 157); // red taillight (non-skin)
              const sl = { on: true, castMode: 'red', castHue: 354, castRgb: [235, 58, 82], strength: 80, rimAmt: 70, blackDepth: 15, skinProt: 85, strokes: [] };
              T.applyStageLightRemoval(ctx, w, h, sl, seg, { mc: { w, h, skin: mcSkin } });
              const faceAfter = sampleLab(225, 90);
              const handAfter = sampleLab(190, 231);
              const propAfter = sampleLab(384, 157);
              return {
                faceBefore, faceAfter,
                handBefore, handAfter,
                propBefore, propAfter,
                faceChromaKeep: +(faceAfter.C / Math.max(1e-4, faceBefore.C)).toFixed(3),
                handChromaKeep: +(handAfter.C / Math.max(1e-4, handBefore.C)).toFixed(3),
                propRedDrop: +(propBefore.a - propAfter.a).toFixed(4),
              };
            }""")
            ok3 = (
                r_man_skin["faceAfter"]["a"] >= 0.025
                and r_man_skin["faceAfter"]["b"] >= 0.028
                and r_man_skin["faceChromaKeep"] >= 0.78
                and r_man_skin["handAfter"]["a"] >= 0.024
                and r_man_skin["handChromaKeep"] >= 0.78
                and r_man_skin["propRedDrop"] >= 0.06
            )
            check("3. Manual Red (354deg, str=80%, rim=70%) preserves healthy face & hand vitality while neutralizing red", ok3, json.dumps(r_man_skin))

            # 4. Real Red, Magenta, and Blue concert stage-light portraits -> auto-detected, neutralized & skin stays alive
            stage_results = {}
            for mode, fpath, expected_lbl in [
                ("red", f_red, "레드·핑크 조명"),
                ("magenta", f_mag, "마젠타·보라 조명"),
                ("blue", f_blue, "블루·인디고 조명"),
            ]:
                page.set_input_files("#photos", str(fpath))
                page.wait_for_function(f"() => window.__AW_TEST__.photo()?.name?.includes('{fpath.stem}')", timeout=15000)
                page.wait_for_timeout(150)
                stage_results[mode] = page.evaluate("""async (mode) => {
                  const T = window.__AW_TEST__;
                  const p = T.photo();
                  const ref = await T.resolvePhotoSrc(p, false);
                  const img = ref.img;
                  const seg = document.createElement('canvas'); seg.width = 180; seg.height = 120;
                  seg.getContext('2d').fillStyle = '#fff';
                  seg.getContext('2d').fillRect(60, 14, 60, 106);
                  p.segMask = { id: T.nextSegId(), canvas: seg };
                  const det = await T.runAutoStageLight(false);

                  // Directly render before & after on a clean canvas to measure backdrop cast drop & face/hand vitality
                  const w = 450, h = 300;
                  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
                  const ctx = cv.getContext('2d', { willReadFrequently: true });
                  ctx.drawImage(img, 0, 0, w, h);
                  if (ref.owned) img.close?.();
                  const mcSkin = new Float32Array(w * h);
                  for (let y = 50; y <= 130; y++) {
                    for (let x = 194; x <= 256; x++) {
                      if (((x - 225) / 31) ** 2 + ((y - 90) / 39) ** 2 <= 1) mcSkin[y * w + x] = 1;
                    }
                  }
                  const sampleLab = (x, y) => {
                    const d = ctx.getImageData(x, y, 1, 1).data;
                    const [L, a, b] = T.rgbToOklab(d[0] / 255, d[1] / 255, d[2] / 255);
                    return { rgb: [d[0], d[1], d[2]], L: +L.toFixed(4), a: +a.toFixed(4), b: +b.toFixed(4), C: +Math.hypot(a, b).toFixed(4) };
                  };
                  const bgBefore = sampleLab(40, 60);
                  const faceBefore = sampleLab(225, 90);
                  T.applyStageLightRemoval(ctx, w, h, p.stageLight, seg, { mc: { w, h, skin: mcSkin } });
                  const bgAfter = sampleLab(40, 60);
                  const faceAfter = sampleLab(225, 90);
                  return {
                    detected: det.detected,
                    confidence: det.confidence,
                    castLabel: det.castLabel,
                    castHue: det.castHue,
                    strength: det.strength,
                    slOn: !!(p.stageLight?.on),
                    bgBefore, bgAfter,
                    bgChromaDrop: +(bgBefore.C - bgAfter.C).toFixed(4),
                    faceBefore, faceAfter,
                  };
                }""", mode)

            ok_red = (
                stage_results["red"]["detected"]
                and stage_results["red"]["slOn"]
                and stage_results["red"]["castLabel"] == "레드·핑크 조명"
                and stage_results["red"]["bgChromaDrop"] >= 0.045
                and stage_results["red"]["faceAfter"]["a"] < stage_results["red"]["faceBefore"]["a"] - 0.015
                and stage_results["red"]["faceAfter"]["a"] >= 0.028
                and stage_results["red"]["faceAfter"]["C"] >= 0.040
            )
            ok_mag = (
                stage_results["magenta"]["detected"]
                and stage_results["magenta"]["slOn"]
                and stage_results["magenta"]["castLabel"] == "마젠타·보라 조명"
                and stage_results["magenta"]["bgChromaDrop"] >= 0.045
                and stage_results["magenta"]["faceAfter"]["C"] < stage_results["magenta"]["faceBefore"]["C"]
            )
            ok_blue = (
                stage_results["blue"]["detected"]
                and stage_results["blue"]["slOn"]
                and stage_results["blue"]["castLabel"] == "블루·인디고 조명"
                and stage_results["blue"]["bgChromaDrop"] >= 0.045
                and stage_results["blue"]["faceAfter"]["C"] < stage_results["blue"]["faceBefore"]["C"]
            )
            check("4a. Real Red stage light auto-detected, red backdrop neutralized & face vitality preserved", ok_red, json.dumps(stage_results["red"], ensure_ascii=False))
            check("4b. Real Magenta stage light auto-detected & neutralized cleanly", ok_mag, json.dumps(stage_results["magenta"], ensure_ascii=False))
            check("4c. Real Blue stage light auto-detected & neutralized cleanly", ok_blue, json.dumps(stage_results["blue"], ensure_ascii=False))

            real_errs = [e for e in errs if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e]
            check("5. Zero unexpected JS/console errors", len(real_errs) == 0, "; ".join(real_errs[:4]))

            ctx.close()
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        for f in (f_nat, f_red_sw, f_golden, f_red, f_mag, f_blue):
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nSUMMARY: {passed}/{total} PASS")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(run())
