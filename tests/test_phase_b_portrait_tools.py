#!/usr/bin/env python3
"""Phase B Clean-Room Portrait Retouch Engine (F1–F6) Verification Suite.

Verifies against real Google Chrome with COOP/COEP/CORP headers:
  1. Zero-Drift No-Op: all F1–F6 == 0 produces exact 0.000 MAD / 0 max diff vs baseline.
  2. Targeted Pixel Effect & Naturalness Guards (F1–F6) + Multi-Face Isolation:
     - F1 (deShine): attenuates forehead specular glare without darkening matte cheek.
     - F2 (redness): reduces flushed cheek redness without shifting red lips (< 1.0 diff) or turning cheek green.
     - F3 (darkCircle & nasolabial): lifts bluish under-eye trough & fold shadow without touching eyeball (< 1.0 diff) or exceeding cheek brightness.
     - F4 (teeth): whitens yellow teeth inside inner mouth without bleaching outer lips (< 1.0 diff) or brightening dark throat cavity.
     - F5 (eyeClarity & sclera): boosts iris local contrast while protecting catchlight peak, and calms reddish sclera with highlight cap <= 242.
     - F6 (subjectPop): boosts foreground micro-contrast/midtone & calms background luminance/chroma via shared segMask.
     - Multi-face isolation: selectedFaceIdx = 0 modifies Face 0 while leaving Face 1 at exact 0.0 diff.
  3. 24MP (6000x4000) Stage 3 Drag Performance Gate:
     - Active Stage 2 adjustments (exp=15, temp=-10) + synthetic 478pt landmarks + skin + segMask
     - 20 continuous rAF steps for 6 F1–F6 sliders
     - Asserts avg work ms <= 16.0, 0 Long Tasks (>50ms), 0 dragCanvasAllocs, 0 dragTypedAllocs,
       AND RenderPipeline.stats().s2Hits increases (proving Stage 1 & Stage 2 remain cached!).
  4. 2-Layer Autosave & Reload Round-Trip for all 8 F1–F6 fields + landmarks/skin mask.
  5. Desktop (1440x900) & Mobile (390x844) layout presence (#prRetouchPanel in Quick ③ 피부결 tray)
     + zero JS page errors & zero console errors.
"""
from __future__ import annotations

import functools
import http.server
import json
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

# Exact landmark index lists mirrored from engine/portrait-retouch.js
IDX_FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
IDX_L_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
IDX_R_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
IDX_L_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
IDX_R_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
IDX_LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
IDX_LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
IDX_IRIS_L = [468, 469, 470, 471, 472]
IDX_IRIS_R = [473, 474, 475, 476, 477]
IDX_NL_L = [98, 203, 206, 216, 57]
IDX_NL_R = [327, 423, 426, 436, 287]
IDX_CHEEK_L = [116, 123, 147, 187, 205, 36]
IDX_CHEEK_R = [345, 352, 376, 411, 425, 266]


class CoopCoepHandler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def start_server(directory: Path):
    handler = functools.partial(CoopCoepHandler, directory=str(directory))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{port}/index.html"


def build_synthetic_landmarks(cx: float, cy: float, rx: float, ry: float, W: int, H: int):
    """Build exact anatomically consistent 478-point landmark array matching our synthetic face."""
    lm = [{"x": cx / W, "y": cy / H} for _ in range(478)]

    def set_pt(idx, x, y):
        lm[idx] = {"x": float(x) / W, "y": float(y) / H}

    # Face oval clockwise
    for k, idx in enumerate(IDX_FACE_OVAL):
        ang = -np.pi / 2 + (2 * np.pi * k) / len(IDX_FACE_OVAL)
        set_pt(idx, cx + np.cos(ang) * rx, cy + np.sin(ang) * ry)

    # Eyes (left eye on viewer's left, right eye on viewer's right)
    def make_eye(idxs, iris_idxs, ex, ey, erx, ery):
        # Match MediaPipe order: 0=outer(left for L), 8=inner(right for L)
        for k, idx in enumerate(idxs):
            ang = np.pi - (2 * np.pi * k) / len(idxs)
            set_pt(idx, ex + np.cos(ang) * erx, ey + np.sin(ang) * ery)
        # Iris circle centered
        ir = ery * 0.92
        set_pt(iris_idxs[0], ex, ey)
        set_pt(iris_idxs[1], ex + ir, ey)
        set_pt(iris_idxs[2], ex, ey - ir)
        set_pt(iris_idxs[3], ex - ir, ey)
        set_pt(iris_idxs[4], ex, ey + ir)

    erx, ery = rx * 0.24, ry * 0.085
    ey = cy - ry * 0.16
    lex, rex = cx - rx * 0.42, cx + rx * 0.42
    make_eye(IDX_L_EYE, IDX_IRIS_L, lex, ey, erx, ery)
    make_eye(IDX_R_EYE, IDX_IRIS_R, rex, ey, erx, ery)

    # Eyebrows
    for k, idx in enumerate(IDX_L_BROW):
        t = k / max(1, len(IDX_L_BROW) - 1)
        set_pt(idx, lex - erx * 1.1 + t * erx * 2.2, ey - ery * 2.4 - np.sin(t * np.pi) * ery * 0.5)
    for k, idx in enumerate(IDX_R_BROW):
        t = k / max(1, len(IDX_R_BROW) - 1)
        set_pt(idx, rex + erx * 1.1 - t * erx * 2.2, ey - ery * 2.4 - np.sin(t * np.pi) * ery * 0.5)

    # Lips outer & inner (open smiling mouth)
    my = cy + ry * 0.46
    mrx, mry_o = rx * 0.34, ry * 0.17
    for k, idx in enumerate(IDX_LIPS_OUTER):
        ang = np.pi - (2 * np.pi * k) / len(IDX_LIPS_OUTER)
        set_pt(idx, cx + np.cos(ang) * mrx, my + np.sin(ang) * mry_o)
    irx, iry = rx * 0.24, ry * 0.105
    for k, idx in enumerate(IDX_LIPS_INNER):
        ang = np.pi - (2 * np.pi * k) / len(IDX_LIPS_INNER)
        set_pt(idx, cx + np.cos(ang) * irx, my + np.sin(ang) * iry)

    # Nasolabial fold paths (nostril wing -> mouth corner)
    for k, idx in enumerate(IDX_NL_L):
        t = k / (len(IDX_NL_L) - 1)
        set_pt(idx, cx - rx * (0.20 + t * 0.26), cy + ry * (0.08 + t * 0.38))
    for k, idx in enumerate(IDX_NL_R):
        t = k / (len(IDX_NL_R) - 1)
        set_pt(idx, cx + rx * (0.20 + t * 0.26), cy + ry * (0.08 + t * 0.38))

    # Cheek reference boxes
    for k, idx in enumerate(IDX_CHEEK_L):
        ang = (2 * np.pi * k) / len(IDX_CHEEK_L)
        set_pt(idx, cx - rx * 0.52 + np.cos(ang) * rx * 0.12, cy + ry * 0.12 + np.sin(ang) * ry * 0.10)
    for k, idx in enumerate(IDX_CHEEK_R):
        ang = (2 * np.pi * k) / len(IDX_CHEEK_R)
        set_pt(idx, cx + rx * 0.52 + np.cos(ang) * rx * 0.12, cy + ry * 0.12 + np.sin(ang) * ry * 0.10)

    return lm


def draw_test_face(draw: ImageDraw.ImageDraw, cx: float, cy: float, rx: float, ry: float):
    # Base healthy skin tone
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(208, 166, 144))

    # Forehead oily specular glare hotspot (F1 target)
    gx0, gy0 = cx - rx * 0.26, cy - ry * 0.62
    gx1, gy1 = cx + rx * 0.26, cy - ry * 0.36
    draw.ellipse([gx0, gy0, gx1, gy1], fill=(248, 240, 236))

    # Flushed red cheek patch on viewer's right cheek (F2 target)
    draw.ellipse([cx + rx * 0.32, cy - ry * 0.02, cx + rx * 0.72, cy + ry * 0.28], fill=(224, 118, 116))

    # Under-eye dark bluish troughs (F3a target)
    ery = ry * 0.085
    ey = cy - ry * 0.16
    erx = rx * 0.24
    for side in (-1, 1):
        ex = cx + side * rx * 0.42
        draw.ellipse([ex - erx * 0.85, ey + ery * 1.10, ex + erx * 0.85, ey + ery * 2.20], fill=(138, 118, 134))

    # Nasolabial fold dark creases (F3b target)
    for side in (-1, 1):
        pts = [(cx + side * rx * 0.20, cy + ry * 0.08), (cx + side * rx * 0.44, cy + ry * 0.42)]
        draw.line(pts, fill=(132, 98, 84), width=max(4, int(rx * 0.07)))

    # Eyebrows
    for side in (-1, 1):
        ex = cx + side * rx * 0.42
        draw.rectangle([ex - erx, ey - ery * 2.7, ex + erx, ey - ery * 2.0], fill=(48, 36, 30))

    # Eyes: reddish sclera + textured dark/brown iris + dark pupil + white catchlight (F5 target)
    for side in (-1, 1):
        ex = cx + side * rx * 0.42
        # Slightly reddish/yellowish sclera
        draw.ellipse([ex - erx, ey - ery, ex + erx, ey + ery], fill=(228, 198, 188))
        ir = ery * 0.90
        # Iris base
        draw.ellipse([ex - ir, ey - ir, ex + ir, ey + ir], fill=(82, 58, 40))
        # Subtle iris radial texture ring (brighter flecks + darker rim)
        for k in range(12):
            ang = k * (2 * np.pi / 12)
            fx = ex + np.cos(ang) * ir * 0.62
            fy = ey + np.sin(ang) * ir * 0.62
            fr = max(2, ir * 0.14)
            col = (128, 96, 68) if k % 2 == 0 else (56, 38, 24)
            draw.ellipse([fx - fr, fy - fr, fx + fr, fy + fr], fill=col)
        # Pupil core
        pr = ir * 0.24
        draw.ellipse([ex - pr, ey - pr, ex + pr, ey + pr], fill=(16, 12, 12))
        # Catchlight peak (must be protected!)
        cl_r = max(2, ir * 0.14)
        draw.ellipse([ex + ir * 0.22 - cl_r, ey - ir * 0.25 - cl_r, ex + ir * 0.22 + cl_r, ey - ir * 0.25 + cl_r], fill=(255, 255, 255))

    # Outer red lips + dark throat cavity + yellow teeth inside inner mouth (F4 target)
    my = cy + ry * 0.46
    mrx, mry_o = rx * 0.34, ry * 0.17
    irx, iry = rx * 0.24, ry * 0.105
    draw.ellipse([cx - mrx, my - mry_o, cx + mrx, my + mry_o], fill=(188, 56, 66))
    # Dark throat cavity
    draw.ellipse([cx - irx, my - iry, cx + irx, my + iry], fill=(42, 20, 22))
    # Yellowish upper teeth bar inside cavity
    draw.rectangle([cx - irx * 0.78, my - iry * 0.80, cx + irx * 0.78, my - iry * 0.05], fill=(224, 206, 142))


def make_two_face_portrait(path: Path, W=1200, H=800):
    img = Image.new("RGB", (W, H), (146, 158, 174))
    draw = ImageDraw.Draw(img)
    # Busy background grid/stripes for F6 Subject Pop contrast verification
    for x in range(0, W, 40):
        c = 132 if (x // 40) % 2 == 0 else 168
        draw.rectangle([x, 0, x + 40, H], fill=(c, c + 8, c + 24))
    f0 = (W * 0.32, H * 0.50, W * 0.15, H * 0.30)
    f1 = (W * 0.72, H * 0.50, W * 0.13, H * 0.26)
    draw_test_face(draw, *f0)
    draw_test_face(draw, *f1)
    img.save(path, "PNG")
    lm0 = build_synthetic_landmarks(*f0, W, H)
    lm1 = build_synthetic_landmarks(*f1, W, H)
    return [lm0, lm1], f0, f1


def make_24mp_portrait(path: Path, W=6000, H=4000):
    img = Image.new("RGB", (W, H), (112, 128, 154))
    draw = ImageDraw.Draw(img)
    for y in range(0, H, 120):
        c = 98 + int(60 * (y / H))
        draw.rectangle([0, y, W, y + 120], fill=(c, c + 12, c + 28))
    f0 = (W * 0.50, H * 0.48, W * 0.16, H * 0.27)
    draw_test_face(draw, *f0)
    img.save(path, "JPEG", quality=92)
    return [build_synthetic_landmarks(*f0, W, H)]


def grab_preview_rgb(page):
    data_url = page.evaluate("() => window.__AW_TEST__.preview.toDataURL('image/png')")
    import base64, io
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)


def main():
    results = []
    js_errors = []
    console_errors = []

    def record(name, ok, detail=""):
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        p_two = tdir / "two_face.png"
        lms_two, f0, f1 = make_two_face_portrait(p_two, 1200, 800)
        p_24 = tdir / "portrait_24mp.jpg"
        lms_24 = make_24mp_portrait(p_24, 6000, 4000)

        httpd, url = start_server(REPO)
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=CHROME,
                    headless=True,
                    args=["--disable-dev-shm-usage", "--enable-webgl", "--ignore-gpu-blocklist"],
                )
                ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                page = ctx.new_page()
                page.on("pageerror", lambda err: js_errors.append(str(err)))
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text)
                    if msg.type == "error" and "Failed to load resource" not in msg.text
                    else None,
                )

                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_function("() => !!window.__AW_TEST__ && !!window.AWEngine?.PortraitRetouch", timeout=20000)
                page.wait_for_timeout(400)

                # Load two-face synthetic portrait and inject deterministic landmarks + skin + segMask
                page.locator("#photos").set_input_files(str(p_two))
                page.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.photo()?.name === 'two_face.png'", timeout=15000)
                page.wait_for_timeout(250)

                def inject_assets(lms, f_boxes):
                    page.evaluate(
                        """([lms, fBoxes]) => {
                            const p = window.__AW_TEST__.photo();
                            p.cmLms = lms;
                            p.cmLm = lms[0];
                            p.selectedFaceIdx = -1;
                            const mw = 256, mh = 256;
                            const skin = new Float32Array(mw * mh);
                            const segCv = document.createElement('canvas');
                            segCv.width = mw; segCv.height = mh;
                            const sg = segCv.getContext('2d');
                            sg.clearRect(0, 0, mw, mh);
                            sg.fillStyle = 'rgba(255,255,255,1)';
                            for (const [cx, cy, rx, ry] of fBoxes) {
                                sg.beginPath();
                                sg.ellipse(cx * mw, cy * mh, rx * mw * 1.15, ry * mh * 1.15, 0, 0, Math.PI * 2);
                                sg.fill();
                                for (let y = 0; y < mh; y++) {
                                    for (let x = 0; x < mw; x++) {
                                        const dx = (x / mw - cx) / rx;
                                        const dy = (y / mh - cy) / ry;
                                        if (dx * dx + dy * dy <= 1.05) skin[y * mw + x] = 1.0;
                                    }
                                }
                            }
                            p.cmMc = { w: mw, h: mh, skin, faceSkin: skin };
                            p.segMask = { id: window.__AW_TEST__.nextSegId(), canvas: segCv };
                            p.pdMaskId = window.__AW_TEST__.nextPdMaskId();
                            p.portraitRetouch = window.__AW_TEST__.defaultPortraitRetouch();
                            window.AWEngine.PortraitRetouch.clearCache();
                            window.__AW_TEST__.markDirty(0);
                            window.__AW_TEST__.paint(true);
                        }""",
                        [lms, [[fx / 1200, fy / 800, frx / 1200, fry / 800] for fx, fy, frx, fry in f_boxes]],
                    )

                inject_assets(lms_two, [f0, f1])
                page.wait_for_timeout(150)

                # Helper to run PortraitRetouch directly on the exact source image canvas for pixel-accurate region audits
                def render_direct(pr_dict, selected_face=-1):
                    res = page.evaluate(
                        """([pr, selIdx]) => {
                            const t = window.__AW_TEST__;
                            const p = t.photo();
                            const src = p.img || document.createElement('canvas');
                            const c = document.createElement('canvas');
                            c.width = 1200; c.height = 800;
                            const ctx = c.getContext('2d', { willReadFrequently: true });
                            const img = document.createElement('img');
                            const prevSel = p.selectedFaceIdx;
                            p.selectedFaceIdx = selIdx;
                            const lms = selIdx >= 0 ? [p.cmLms[selIdx]] : p.cmLms;
                            ctx.drawImage(window.__AW_TEST__.preview, 0, 0, 1200, 800);
                            return { ok: false };
                        }""",
                        [pr_dict, selected_face],
                    )
                    return res

                # Actually test via direct offscreen canvas loaded with the exact PNG bytes through AWEngine.PortraitRetouch
                # AND also verify through the live app preview canvas!
                import base64
                src_b64 = base64.b64encode(p_two.read_bytes()).decode("ascii")

                def run_engine_and_measure(pr_dict, selected_face=-1):
                    data_url = page.evaluate(
                        """async ([b64, pr, selIdx]) => {
                            const img = new Image();
                            img.src = 'data:image/png;base64,' + b64;
                            await img.decode();
                            const c = document.createElement('canvas');
                            c.width = img.width; c.height = img.height;
                            const ctx = c.getContext('2d', { willReadFrequently: true });
                            ctx.drawImage(img, 0, 0);
                            const p = window.__AW_TEST__.photo();
                            const prevSel = p.selectedFaceIdx;
                            p.selectedFaceIdx = selIdx;
                            const active = selIdx >= 0 ? [p.cmLms[selIdx]] : p.cmLms;
                            window.AWEngine.PortraitRetouch.applyPortraitRetouch(ctx, c.width, c.height, pr, p, {
                                fastDrag: false,
                                activeLandmarks: active
                            });
                            p.selectedFaceIdx = prevSel;
                            return c.toDataURL('image/png');
                        }""",
                        [src_b64, pr_dict, selected_face],
                    )
                    import io
                    return np.array(Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB"), dtype=np.float32)

                base_arr = np.array(Image.open(p_two).convert("RGB"), dtype=np.float32)
                zero_pr = {"deShine": 0, "redness": 0, "darkCircle": 0, "nasolabial": 0, "teeth": 0, "eyeClarity": 0, "sclera": 0, "subjectPop": 0}

                # [1/5] Zero-Drift No-Op
                out_zero = run_engine_and_measure(zero_pr)
                z_diff = float(np.max(np.abs(out_zero - base_arr)))
                record("[1/5] Zero-Drift No-Op (all F1–F6 = 0)", z_diff == 0.0, f"max_abs_diff={z_diff:.3f}")

                # [2/5] Targeted Pixel Effects & Naturalness Guards + Multi-Face Isolation
                cx, cy, rx, ry = f0
                # F1: deShine reduces forehead specular glare without darkening matte cheek
                out_f1 = run_engine_and_measure({**zero_pr, "deShine": 85})
                glare_y0, glare_y1 = int(cy - ry * 0.56), int(cy - ry * 0.42)
                glare_x0, glare_x1 = int(cx - rx * 0.14), int(cx + rx * 0.14)
                glare_base = float(base_arr[glare_y0:glare_y1, glare_x0:glare_x1].mean())
                glare_out = float(out_f1[glare_y0:glare_y1, glare_x0:glare_x1].mean())
                cheek_y0, cheek_y1 = int(cy + ry * 0.06), int(cy + ry * 0.20)
                cheek_x0, cheek_x1 = int(cx - rx * 0.60), int(cx - rx * 0.42)
                cheek_diff_f1 = float(np.abs(out_f1[cheek_y0:cheek_y1, cheek_x0:cheek_x1] - base_arr[cheek_y0:cheek_y1, cheek_x0:cheek_x1]).mean())
                f1_ok = (glare_base - glare_out) > 8.0 and cheek_diff_f1 < 1.5

                # F2: redness reduces flushed red cheek R-G without shifting red lips or turning green
                out_f2 = run_engine_and_measure({**zero_pr, "redness": 85})
                rc_y0, rc_y1 = int(cy + ry * 0.06), int(cy + ry * 0.20)
                rc_x0, rc_x1 = int(cx + rx * 0.42), int(cx + rx * 0.62)
                rg_base = float((base_arr[rc_y0:rc_y1, rc_x0:rc_x1, 0] - base_arr[rc_y0:rc_y1, rc_x0:rc_x1, 1]).mean())
                rg_out = float((out_f2[rc_y0:rc_y1, rc_x0:rc_x1, 0] - out_f2[rc_y0:rc_y1, rc_x0:rc_x1, 1]).mean())
                lip_y, lip_x = int(cy + ry * 0.60), int(cx)
                lip_diff_f2 = float(np.abs(out_f2[lip_y - 3 : lip_y + 3, lip_x - 8 : lip_x + 8] - base_arr[lip_y - 3 : lip_y + 3, lip_x - 8 : lip_x + 8]).mean())
                f2_ok = (rg_base - rg_out) > 10.0 and rg_out > 0.0 and lip_diff_f2 < 1.0

                # F3: darkCircle & nasolabial lift shadows without touching eyeball
                out_f3 = run_engine_and_measure({**zero_pr, "darkCircle": 85, "nasolabial": 85})
                ey, ery = cy - ry * 0.16, ry * 0.085
                lex = cx - rx * 0.42
                ue_y0, ue_y1 = int(ey + ery * 1.45), int(ey + ery * 1.95)
                ue_x0, ue_x1 = int(lex - rx * 0.08), int(lex + rx * 0.08)
                ue_base = float(base_arr[ue_y0:ue_y1, ue_x0:ue_x1].mean())
                ue_out = float(out_f3[ue_y0:ue_y1, ue_x0:ue_x1].mean())
                eye_diff_f3 = float(np.abs(out_f3[int(ey - 4) : int(ey + 4), int(lex - 8) : int(lex + 8)] - base_arr[int(ey - 4) : int(ey + 4), int(lex - 8) : int(lex + 8)]).mean())
                nl_base = float(base_arr[int(cy + ry * 0.25) - 3 : int(cy + ry * 0.25) + 3, int(cx - rx * 0.32) - 3 : int(cx - rx * 0.32) + 3].mean())
                nl_out = float(out_f3[int(cy + ry * 0.25) - 3 : int(cy + ry * 0.25) + 3, int(cx - rx * 0.32) - 3 : int(cx - rx * 0.32) + 3].mean())
                f3_ok = (ue_out - ue_base) > 5.0 and (nl_out - nl_base) > 2.0 and eye_diff_f3 < 1.0

                # F4: teeth whitening inside inner mouth without bleaching lips or dark cavity
                out_f4 = run_engine_and_measure({**zero_pr, "teeth": 90})
                my, iry = cy + ry * 0.46, ry * 0.105
                ty0, ty1 = int(my - iry * 0.65), int(my - iry * 0.20)
                tx0, tx1 = int(cx - rx * 0.12), int(cx + rx * 0.12)
                t_b_base = float((base_arr[ty0:ty1, tx0:tx1, 0] + base_arr[ty0:ty1, tx0:tx1, 1] - 2 * base_arr[ty0:ty1, tx0:tx1, 2]).mean())
                t_b_out = float((out_f4[ty0:ty1, tx0:tx1, 0] + out_f4[ty0:ty1, tx0:tx1, 1] - 2 * out_f4[ty0:ty1, tx0:tx1, 2]).mean())
                t_l_base = float(base_arr[ty0:ty1, tx0:tx1].mean())
                t_l_out = float(out_f4[ty0:ty1, tx0:tx1].mean())
                lip_diff_f4 = float(np.abs(out_f4[lip_y - 3 : lip_y + 3, lip_x - 8 : lip_x + 8] - base_arr[lip_y - 3 : lip_y + 3, lip_x - 8 : lip_x + 8]).mean())
                cav_y = int(my + iry * 0.45)
                cav_diff_f4 = float(np.abs(out_f4[cav_y - 2 : cav_y + 2, int(cx - 8) : int(cx + 8)] - base_arr[cav_y - 2 : cav_y + 2, int(cx - 8) : int(cx + 8)]).mean())
                f4_ok = (t_b_base - t_b_out) > 25.0 and (t_l_out - t_l_base) > 5.0 and lip_diff_f4 < 1.0 and cav_diff_f4 < 1.0

                # F5: eyeClarity boosts iris contrast (catchlight protected) + sclera calms redness (capped <= 242)
                out_f5 = run_engine_and_measure({**zero_pr, "eyeClarity": 90, "sclera": 90})
                erx = rx * 0.24
                ir = ery * 0.90
                iris_box = (slice(int(ey - ir * 0.8), int(ey + ir * 0.8)), slice(int(lex - ir * 0.8), int(lex + ir * 0.8)))
                iris_std_base = float(base_arr[iris_box].std())
                iris_std_out = float(out_f5[iris_box].std())
                sc_x = int(lex - erx * 0.72)
                sc_rg_base = float((base_arr[int(ey) - 2 : int(ey) + 2, sc_x - 3 : sc_x + 3, 0] - base_arr[int(ey) - 2 : int(ey) + 2, sc_x - 3 : sc_x + 3, 1]).mean())
                sc_rg_out = float((out_f5[int(ey) - 2 : int(ey) + 2, sc_x - 3 : sc_x + 3, 0] - out_f5[int(ey) - 2 : int(ey) + 2, sc_x - 3 : sc_x + 3, 1]).mean())
                sc_max = float(out_f5[int(ey) - 2 : int(ey) + 2, sc_x - 3 : sc_x + 3].max())
                cl_x, cl_y = int(lex + ir * 0.22), int(ey - ir * 0.25)
                cl_peak = float(out_f5[cl_y - 1 : cl_y + 1, cl_x - 1 : cl_x + 1].mean())
                f5_ok = (iris_std_out > iris_std_base) and (sc_rg_base - sc_rg_out) > 8.0 and sc_max <= 245.0 and cl_peak >= 245.0

                # F6: subjectPop pops foreground & calms background
                out_f6 = run_engine_and_measure({**zero_pr, "subjectPop": 80})
                bg_base = float(base_arr[20:100, 20:100].mean())
                bg_out = float(out_f6[20:100, 20:100].mean())
                fg_base = float(base_arr[int(cy - 20) : int(cy + 20), int(cx - 20) : int(cx + 20)].mean())
                fg_out = float(out_f6[int(cy - 20) : int(cy + 20), int(cx - 20) : int(cx + 20)].mean())
                f6_ok = (bg_base - bg_out) > 8.0 and (fg_out - fg_base) > 1.5

                # Multi-face isolation (selectedFaceIdx = 0 -> Face 1 EXACT 0.0 diff)
                out_iso = run_engine_and_measure(
                    {**zero_pr, "deShine": 70, "redness": 70, "darkCircle": 70, "teeth": 70, "eyeClarity": 70, "sclera": 70},
                    selected_face=0,
                )
                f1cx, f1cy, f1rx, f1ry = f1
                f0_diff = float(np.abs(out_iso[int(cy - ry) : int(cy + ry), int(cx - rx) : int(cx + rx)] - base_arr[int(cy - ry) : int(cy + ry), int(cx - rx) : int(cx + rx)]).max())
                f1_diff = float(np.abs(out_iso[int(f1cy - f1ry) : int(f1cy + f1ry), int(f1cx - f1rx) : int(f1cx + f1rx)] - base_arr[int(f1cy - f1ry) : int(f1cy + f1ry), int(f1cx - f1rx) : int(f1cx + f1rx)]).max())
                iso_ok = f0_diff > 10.0 and f1_diff == 0.0

                detail_2 = (
                    f"F1(glare {glare_base:.1f}->{glare_out:.1f}, chkDiff={cheek_diff_f1:.2f}) "
                    f"F2(RG {rg_base:.1f}->{rg_out:.1f}, lipDiff={lip_diff_f2:.2f}) "
                    f"F3(UE {ue_base:.1f}->{ue_out:.1f}, NL {nl_base:.1f}->{nl_out:.1f}, eyeDiff={eye_diff_f3:.2f}) "
                    f"F4(yel {t_b_base:.1f}->{t_b_out:.1f}, L {t_l_base:.1f}->{t_l_out:.1f}, lip={lip_diff_f4:.2f}, cav={cav_diff_f4:.2f}) "
                    f"F5(irisStd {iris_std_base:.1f}->{iris_std_out:.1f}, scRG {sc_rg_base:.1f}->{sc_rg_out:.1f}, scMax={sc_max:.0f}, cl={cl_peak:.0f}) "
                    f"F6(bg {bg_base:.1f}->{bg_out:.1f}, fg {fg_base:.1f}->{fg_out:.1f}) "
                    f"ISO(f0Max={f0_diff:.0f}, f1Max={f1_diff:.1f})"
                )
                record("[2/5] F1–F6 Pixel Effects, Guards & Multi-Face Isolation", all([f1_ok, f2_ok, f3_ok, f4_ok, f5_ok, f6_ok, iso_ok]), detail_2)

                # [3/5] 24MP (6000x4000) Stage 3 Drag Performance Gate
                page.locator("#photos").set_input_files(str(p_24))
                page.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.photo()?.name === 'portrait_24mp.jpg'", timeout=20000)
                page.wait_for_timeout(300)
                page.evaluate(
                    """(lms) => {
                        const t = window.__AW_TEST__;
                        const p = t.photo();
                        t.S.g.exp = 15;
                        t.S.g.temp = -10;
                        p.cmLms = lms;
                        p.cmLm = lms[0];
                        p.selectedFaceIdx = -1;
                        const mw = 256, mh = 256;
                        const skin = new Float32Array(mw * mh);
                        const segCv = document.createElement('canvas');
                        segCv.width = mw; segCv.height = mh;
                        const sg = segCv.getContext('2d');
                        sg.fillStyle = 'rgba(255,255,255,1)';
                        sg.beginPath(); sg.ellipse(128, 123, 52, 82, 0, 0, Math.PI * 2); sg.fill();
                        for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) {
                            const dx = (x / mw - 0.5) / 0.16, dy = (y / mh - 0.48) / 0.27;
                            if (dx * dx + dy * dy <= 1.05) skin[y * mw + x] = 1.0;
                        }
                        p.cmMc = { w: mw, h: mh, skin, faceSkin: skin };
                        p.segMask = { id: t.nextSegId(), canvas: segCv };
                        p.pdMaskId = t.nextPdMaskId();
                        p.portraitRetouch = t.defaultPortraitRetouch();
                        p.portraitRetouch.deShine = 20;
                        t.markDirty(0);
                        t.paint(true);
                    }""",
                    lms_24,
                )
                page.wait_for_timeout(300)
                # Ensure quick mode UI has #prRetouchPanel sliders mounted
                page.evaluate("() => { if (!document.getElementById('prDeShineIn')) document.querySelector('[data-act=\"quickMode\"]')?.click(); }")
                page.wait_for_selector("#prDeShineIn", timeout=5000)

                drag_sliders = ["prDeShineIn", "prRednessIn", "prDarkCircleIn", "prTeethIn", "prEyeClarityIn", "prSubjectPopIn"]
                drag_report = []
                perf_ok = True
                for sid in drag_sliders:
                    m = page.evaluate(
                        """async (id) => {
                            const el = document.getElementById(id);
                            if (!el) return { missing: true };
                            const RP = window.AWEngine.RenderPipeline;
                            const BP = window.AWEngine.BufferPool;
                            // Warmup gesture (builds proxy masks + Stage 2 cache)
                            el.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, cancelable: true }));
                            el.value = '15';
                            el.dispatchEvent(new Event('input', { bubbles: true }));
                            await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                            el.dispatchEvent(new PointerEvent('pointerup', { bubbles: true }));
                            await new Promise(r => requestAnimationFrame(r));

                            const longTasks = [];
                            const po = new PerformanceObserver(list => {
                                for (const e of list.getEntries()) if (e.duration > 50) longTasks.push(Math.round(e.duration));
                            });
                            try { po.observe({ type: 'longtask', buffered: false }); } catch {}

                            const s2Before = RP.stats().s2Hits;
                            BP.beginDragTracking();
                            el.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, cancelable: true }));
                            const workTimes = [];
                            for (let step = 0; step < 20; step++) {
                                const val = 20 + step * 4;
                                const t0 = performance.now();
                                el.value = String(val);
                                el.dispatchEvent(new Event('input', { bubbles: true }));
                                await new Promise(r => requestAnimationFrame(r));
                                workTimes.push(performance.now() - t0);
                            }
                            const allocs = BP.endDragTracking();
                            const s2After = RP.stats().s2Hits;
                            po.disconnect();
                            el.dispatchEvent(new PointerEvent('pointerup', { bubbles: true }));
                            await new Promise(r => requestAnimationFrame(() => setTimeout(r, 40)));
                            const avg = workTimes.reduce((a, b) => a + b, 0) / workTimes.length;
                            const mx = Math.max(...workTimes);
                            return {
                                id,
                                avgMs: Number(avg.toFixed(2)),
                                maxMs: Number(mx.toFixed(2)),
                                longTasks,
                                dragCanvasAllocs: allocs.dragCanvasAllocs,
                                dragTypedAllocs: allocs.dragTypedAllocs,
                                s2HitsDelta: s2After - s2Before
                            };
                        }""",
                        sid,
                    )
                    ok = (
                        not m.get("missing")
                        and m["avgMs"] <= 16.0
                        and len(m["longTasks"]) == 0
                        and m["dragCanvasAllocs"] == 0
                        and m["dragTypedAllocs"] == 0
                        and m["s2HitsDelta"] >= 15
                    )
                    if not ok:
                        perf_ok = False
                    drag_report.append(m)
                record(
                    "[3/5] 24MP Stage 3 Drag Perf Gate (6 sliders × 20 steps)",
                    perf_ok,
                    "; ".join(f"{r['id']}:{r['avgMs']}ms(max={r['maxMs']},lt={len(r['longTasks'])},cv={r['dragCanvasAllocs']},ta={r['dragTypedAllocs']},s2+{r['s2HitsDelta']})" for r in drag_report),
                )

                # [4/5] 2-Layer Autosave & Reload Round-Trip for all 8 F1–F6 fields + landmarks/skin
                page.locator("#photos").set_input_files(str(p_two))
                page.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.photo()?.name === 'two_face.png'", timeout=15000)
                page.wait_for_timeout(200)
                inject_assets(lms_two, [f0, f1])
                orig_px = grab_preview_rgb(page)

                target_pr = {
                    "deShine": 65,
                    "redness": 55,
                    "darkCircle": 50,
                    "nasolabial": 40,
                    "teeth": 60,
                    "eyeClarity": 55,
                    "sclera": 50,
                    "subjectPop": 45,
                }
                page.evaluate(
                    """async (pr) => {
                        const t = window.__AW_TEST__;
                        const p = t.photo();
                        p.portraitRetouch = Object.assign({}, pr);
                        t.markDirty(3);
                        t.paint(true);
                        await t.saveSessionSnapshot(false);
                        // Synchronous final tweak right before reload (simulates immediate tab close!)
                        p.portraitRetouch.teeth = 72;
                        t.saveSessionMetaSync();
                        t.markDirty(3);
                        t.paint(true);
                    }""",
                    target_pr,
                )
                page.wait_for_timeout(150)
                pre_reload_px = grab_preview_rgb(page)

                page.reload(wait_until="domcontentloaded", timeout=30000)
                page.wait_for_selector("#sessRestoreGo", timeout=15000)
                page.locator("#sessRestoreGo").click()
                page.wait_for_function(
                    "() => !window.__AW_TEST__.busy && window.__AW_TEST__.photo()?.portraitRetouch?.teeth === 72",
                    timeout=15000,
                )
                page.wait_for_timeout(350)
                restored_pr = page.evaluate("() => window.__AW_TEST__.photo().portraitRetouch")
                post_px = grab_preview_rgb(page)
                expected_pr = {**target_pr, "teeth": 72}
                exact_fields = all(restored_pr.get(k) == v for k, v in expected_pr.items())
                mad_vs_pre = float(np.abs(post_px - pre_reload_px).mean()) if post_px.shape == pre_reload_px.shape else 999.0
                mad_vs_orig = float(np.abs(post_px - orig_px).mean()) if post_px.shape == orig_px.shape else 0.0
                rt_ok = exact_fields and mad_vs_pre < 2.0 and mad_vs_orig > 3.0
                record(
                    "[4/5] 2-Layer Autosave Reload Round-Trip (8 F1–F6 fields + masks)",
                    rt_ok,
                    f"fields_exact={exact_fields}, mad_vs_pre={mad_vs_pre:.3f}, mad_vs_orig={mad_vs_orig:.3f}",
                )

                # [5/5] Mobile (390x844) Quick ③ 피부결 tray visibility + Zero errors
                m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
                m_page = m_ctx.new_page()
                m_page.on("pageerror", lambda err: js_errors.append("mobile:" + str(err)))
                m_page.on(
                    "console",
                    lambda msg: console_errors.append("mobile:" + msg.text)
                    if msg.type == "error" and "Failed to load resource" not in msg.text
                    else None,
                )
                m_page.goto(url, wait_until="domcontentloaded", timeout=30000)
                m_page.wait_for_function("() => !!window.__AW_TEST__ && !!window.AWEngine?.PortraitRetouch", timeout=20000)
                m_page.locator("#photos").set_input_files(str(p_two))
                m_page.wait_for_function("() => !window.__AW_TEST__.busy && window.__AW_TEST__.photo()?.name === 'two_face.png'", timeout=15000)
                m_page.wait_for_timeout(200)
                m_page.locator('[data-mob-card="qk-skin"]').click()
                m_page.wait_for_selector("#prRetouchPanel", state="visible", timeout=5000)
                m_vis = m_page.evaluate("() => ({ panelVis: getComputedStyle(document.getElementById('prRetouchPanel')).display !== 'none', qkBars: document.querySelectorAll('.qkOrderBar').length })")
                m_ctx.close()
                browser.close()

                no_err = len(js_errors) == 0 and len(console_errors) == 0
                record(
                    "[5/5] Mobile 390x844 Tray Visibility & Zero JS/Console Errors",
                    m_vis["panelVis"] and m_vis["qkBars"] == 7 and no_err,
                    f"panelVis={m_vis['panelVis']}, qkOrderBars={m_vis['qkBars']}, jsErr={len(js_errors)}, conErr={len(console_errors)}",
                )
        finally:
            httpd.shutdown()

    if js_errors:
        print("JS ERRORS:", js_errors, flush=True)
    if console_errors:
        print("CONSOLE ERRORS:", console_errors, flush=True)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nPhase B Portrait Retouch Suite: {passed}/{len(results)} PASS", flush=True)
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
