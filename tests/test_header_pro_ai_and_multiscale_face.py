#!/usr/bin/env python3
"""Regression test suite for:
A. Top-header '고급 AI' ON/OFF pill toggle switch (Desktop + Mobile 390x844/360x800):
   - Placement immediately left of Help (?) on PC, compact 'AI' chip on Mobile, zero overflow/wrapping
   - Uncached OFF->ON triggers download confirm modal + % progress + cancel, completes to ON & caches
   - ON->OFF preserves Cache Storage; cached OFF->ON activates immediately with zero network download
   - 100% bidirectional sync with Settings modal, Mobile menu, Quick Mode status badges, and localStorage reload
   - Dynamic hover tooltip (title) accuracy

B. Multi-scale face detection & small-face 19-part / multiclass masking:
   - Shared multi-scale cascade (768px -> 1440px -> 2x2 overlapping 1024px tiles + brightness(1.35) contrast(1.1))
   - Exact inverse coordinate transformation from 2x2 tiles back to full-image [0..1] coords
   - Mid-range 3:2 portrait (face 5~8% of frame width) + dark/backlit + frontal/side portraits
   - Relaxed 0.0005 skin/face mask cutoff (accepts ~0.10% skin area previously rejected by 0.002)
   - ROI-guided 19-part SegFormer mask generation & full-frame projection
   - End-to-end '원클릭 AI 그림자 제거' (runAiFaceShadow) & 'AI 피부결 보정' (runAiSkinRetouch) success
"""
from __future__ import annotations

import functools
import http.server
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
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


R2_HITS: list[str] = []
R2_SLOW_MODE = {"slow": False}
DUMMY_ONNX = bytes([0x08, 0x07, 0x12, 0x04]) + (b"AWONNX" * 24000)  # ~144KB (>100KB check)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/r2-models/") and self.path.endswith(".onnx"):
            R2_HITS.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(DUMMY_ONNX)))
            self.end_headers()
            if R2_SLOW_MODE["slow"]:
                chunk = 16384
                try:
                    for off in range(0, len(DUMMY_ONNX), chunk):
                        self.wfile.write(DUMMY_ONNX[off:off + chunk])
                        self.wfile.flush()
                        time.sleep(0.08)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            else:
                try:
                    self.wfile.write(DUMMY_ONNX)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            return
        return super().do_GET()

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


def make_midrange_portrait(
    path: Path,
    size: tuple[int, int] = (2400, 1600),
    face_cx: float = 0.52,
    face_cy: float = 0.22,
    face_w_ratio: float = 0.065,
    dark: bool = False,
) -> dict:
    """Create a realistic 3:2 high-res mid-range portrait where face width is 5-8% of frame width."""
    w, h = size
    bg_col = (18, 22, 28) if dark else (58, 72, 92)
    img = Image.new("RGB", (w, h), bg_col)
    d = ImageDraw.Draw(img)

    # Background scenery gradient bands
    for y in range(0, h, 8):
        t = y / h
        if dark:
            c = (int(14 + 14 * t), int(18 + 16 * t), int(24 + 18 * t))
        else:
            c = (int(54 + 42 * t), int(68 + 46 * t), int(88 + 38 * t))
        d.rectangle([0, y, w, min(h, y + 8)], fill=c)

    fw = int(round(w * face_w_ratio))
    fh = int(round(fw * 1.28))
    cx = int(round(w * face_cx))
    cy = int(round(h * face_cy))
    x0, y0, x1, y1 = cx - fw // 2, cy - fh // 2, cx + fw // 2, cy + fh // 2

    # Torso / coat (full/mid-range body)
    body_col = (26, 28, 36) if dark else (44, 52, 68)
    d.rounded_rectangle(
        [cx - int(fw * 1.35), y1 + int(fh * 0.14), cx + int(fw * 1.35), min(h - 10, y1 + int(fh * 4.4))],
        radius=int(fw * 0.45),
        fill=body_col,
    )
    # Neck
    skin_lit = (92, 68, 56) if dark else (208, 164, 138)
    skin_shad = (54, 40, 34) if dark else (126, 94, 78)
    d.rectangle([cx - int(fw * 0.24), y1 - int(fh * 0.1), cx + int(fw * 0.24), y1 + int(fh * 0.26)], fill=skin_shad)

    # Hair crown
    hair_col = (16, 13, 12) if dark else (38, 30, 26)
    d.ellipse([x0 - int(fw * 0.12), y0 - int(fh * 0.18), x1 + int(fw * 0.12), y0 + int(fh * 0.72)], fill=hair_col)

    # Face oval with shaded left half (for shadow removal verification) + subtle texture dots
    d.ellipse([x0, y0, x1, y1], fill=skin_lit)
    d.pieslice([x0, y0, x1, y1], start=90, end=270, fill=skin_shad)
    # Subtle blemishes/texture spots on lit cheek
    dot_col = (72, 52, 44) if dark else (172, 124, 104)
    for dx, dy in [(0.18, 0.08), (0.24, 0.16), (0.14, 0.20), (-0.18, 0.12)]:
        px, py = int(cx + fw * dx), int(cy + fh * dy)
        r = max(2, fw // 38)
        d.ellipse([px - r, py - r, px + r, py + r], fill=dot_col)

    # Eyes & lips
    eye_col = (24, 20, 18) if dark else (36, 28, 24)
    ew = max(4, int(fw * 0.14))
    eh = max(3, int(fh * 0.06))
    ey = cy - int(fh * 0.08)
    for ex in (cx - int(fw * 0.22), cx + int(fw * 0.22)):
        d.ellipse([ex - ew // 2, ey - eh // 2, ex + ew // 2, ey + eh // 2], fill=eye_col)
    lip_col = (84, 42, 44) if dark else (178, 86, 88)
    d.ellipse([cx - int(fw * 0.16), cy + int(fh * 0.22), cx + int(fw * 0.16), cy + int(fh * 0.30)], fill=lip_col)

    img.save(path, "PNG")
    return {
        "w": w,
        "h": h,
        "x": x0 / w,
        "y": y0 / h,
        "bw": (x1 - x0) / w,
        "bh": (y1 - y0) / h,
        "cx": face_cx,
        "cy": face_cy,
    }


def run():
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = ""):
        results.append((name, bool(ok), detail))
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))

    tmp_dir = ROOT / "tests"
    mid_img = tmp_dir / "_tmp_midrange_3x2.png"
    dark_img = tmp_dir / "_tmp_midrange_dark.png"
    frontal_img = tmp_dir / "_tmp_frontal_portrait.png"
    side_img = tmp_dir / "_tmp_side_portrait.png"

    mid_gt = make_midrange_portrait(mid_img, (2400, 1600), face_cx=0.52, face_cy=0.22, face_w_ratio=0.065, dark=False)
    dark_gt = make_midrange_portrait(dark_img, (2400, 1600), face_cx=0.49, face_cy=0.24, face_w_ratio=0.060, dark=True)
    front_gt = make_midrange_portrait(frontal_img, (1500, 1000), face_cx=0.50, face_cy=0.38, face_w_ratio=0.24, dark=False)
    side_gt = make_midrange_portrait(side_img, (1800, 1200), face_cx=0.76, face_cy=0.26, face_w_ratio=0.075, dark=False)

    httpd, port = start_server()
    base_url = f"http://127.0.0.1:{port}/index.html"

    try:
        with sync_playwright() as p:
            launch_kw = {"headless": True}
            if os.path.exists(CHROME):
                launch_kw["executable_path"] = CHROME
            browser = p.chromium.launch(**launch_kw)

            # ===================================================================
            # PART A-1: DESKTOP HEADER LAYOUT, OVERFLOW, DOWNLOAD FLOW, SYNC & LS
            # ===================================================================
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            d_errors: list[str] = []
            page.on("pageerror", lambda e: d_errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: d_errors.append(f"console.error: {m.text}") if m.type == "error" else None)

            R2_HITS.clear()
            R2_SLOW_MODE["slow"] = False

            page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.changePro && !!document.getElementById('hdrAiProBtn')", timeout=20000)
            page.wait_for_timeout(450)
            if page.locator("#onboardToast [data-ob='skip']").count():
                try:
                    page.locator("#onboardToast [data-ob='skip']").click(timeout=1000)
                except Exception:
                    pass

            # 1. Desktop placement immediately left of Help (?) & zero overflow across widths
            desktop_layouts = {}
            for vw, vh in [(1440, 900), (1280, 800), (1100, 900)]:
                page.set_viewport_size({"width": vw, "height": vh})
                page.wait_for_timeout(150)
                desktop_layouts[vw] = page.evaluate("""() => {
                  const hdr = document.querySelector('header');
                  const brand = document.querySelector('header .brand').getBoundingClientRect();
                  const modes = document.getElementById('modes').getBoundingClientRect();
                  const tools = document.querySelector('header .tools').getBoundingClientRect();
                  const aiBtn = document.getElementById('hdrAiProBtn');
                  const helpBtn = document.querySelector('header .tools [data-act="help"]');
                  const ar = aiBtn.getBoundingClientRect();
                  const hr = helpBtn.getBoundingClientRect();
                  const cs = getComputedStyle(aiBtn);
                  const hcs = getComputedStyle(hdr);
                  const noOverflow = hdr.scrollWidth <= hdr.clientWidth + 1 && tools.right <= window.innerWidth + 1;
                  const noCollide = brand.right <= modes.left + 1 && modes.right <= tools.left + 1;
                  const leftOfHelp = aiBtn.nextElementSibling === helpBtn && ar.right <= hr.left + 1 && Math.abs(ar.top + ar.height/2 - (hr.top + hr.height/2)) < 6;
                  const singleRow = hdr.getBoundingClientRect().height <= 80 && ar.height <= 36;
                  return {
                    vis: ar.width > 40 && ar.height >= 26,
                    leftOfHelp,
                    noOverflow,
                    noCollide,
                    singleRow,
                    radius: parseFloat(cs.borderRadius),
                    title: aiBtn.title,
                    ariaChecked: aiBtn.getAttribute('aria-checked'),
                    w: Math.round(ar.width),
                    hdrH: Math.round(hdr.getBoundingClientRect().height),
                  };
                }""")
            page.set_viewport_size({"width": 1440, "height": 900})
            page.wait_for_timeout(120)
            ok_pc_layout = all(
                v["vis"] and v["leftOfHelp"] and v["noOverflow"] and v["noCollide"] and v["singleRow"] and v["radius"] >= 14
                for v in desktop_layouts.values()
            ) and ("고급 AI 꺼짐" in desktop_layouts[1440]["title"]) and (desktop_layouts[1440]["ariaChecked"] == "false")
            check("A1. Desktop header pill placement (left of ?) & zero overflow (1440/1280/1100)", ok_pc_layout, json.dumps(desktop_layouts, ensure_ascii=False))

            # 2. Uncached OFF -> ON opens download confirm modal, supports live % progress + mid-stream cancel
            page.evaluate("""async () => {
              localStorage.removeItem(window.__AW_TEST__.AW_PRO_AI_KEY);
              if ('caches' in window) await caches.delete(window.__AW_TEST__.AW_ONNX_CACHE);
            }""")
            R2_HITS.clear()
            R2_SLOW_MODE["slow"] = True

            # Click header toggle while uncached -> confirm modal opens
            page.locator("#hdrAiProBtn").click()
            page.wait_for_selector("#r2DlGo", timeout=5000)
            modal_has_cancel = page.locator("#r2DlCancel").is_visible()
            # Start download, verify live streaming progress UI shows % and click mid-stream cancel
            page.locator("#r2DlGo").click()
            page.wait_for_timeout(180)
            prog_vis = page.evaluate("""() => {
              const w = document.getElementById('r2DlProgWrap');
              const t = document.getElementById('r2DlProgTxt')?.textContent || '';
              const c = document.getElementById('r2DlCancel')?.textContent || '';
              const hdrTitle = document.getElementById('hdrAiProBtn')?.title || '';
              return { wrapOpen: w ? !w.hidden : false, hasPct: t.includes('%'), cancelTxt: c, hdrTitle };
            }""")
            page.locator("#r2DlCancel").click()
            page.wait_for_timeout(200)
            after_cancel = page.evaluate("""() => ({
              modalOpen: !!document.getElementById('modal')?.open,
              ariaChecked: document.getElementById('hdrAiProBtn').getAttribute('aria-checked'),
              parseOn: window.__AW_TEST__.AI_PARSE.enabled,
              hdProOn: window.__AW_TEST__.AI_HD.proOn
            })""")
            check(
                "A2. Uncached OFF->ON download modal, live % progress & mid-stream cancel keeps OFF",
                modal_has_cancel and prog_vis["wrapOpen"] and prog_vis["hasPct"] and ("취소" in prog_vis["cancelTxt"])
                and (not after_cancel["modalOpen"]) and after_cancel["ariaChecked"] == "false"
                and (not after_cancel["parseOn"]) and (not after_cancel["hdProOn"]),
                f"prog={prog_vis} cancel={after_cancel}",
            )

            # Now clear cache and complete full download -> activates ON and caches both models
            page.evaluate("""async () => {
              if ('caches' in window) await caches.delete(window.__AW_TEST__.AW_ONNX_CACHE);
            }""")
            R2_SLOW_MODE["slow"] = False
            R2_HITS.clear()
            page.locator("#hdrAiProBtn").click()
            page.wait_for_selector("#r2DlGo", timeout=5000)
            page.locator("#r2DlGo").click()
            page.wait_for_function(
                "() => document.getElementById('hdrAiProBtn').getAttribute('aria-checked') === 'true' && !document.getElementById('modal')?.open",
                timeout=10000,
            )
            after_dl = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const btn = document.getElementById('hdrAiProBtn');
              const parseCached = await T._isOnnxCached(T.AI_PARSE.url);
              const hdCached = await T._isOnnxCached('/r2-models/photo-x4.onnx');
              const inds = [...document.querySelectorAll('.aiModeInd')].map(e => ({ cls: e.className, txt: e.textContent.trim() }));
              return {
                ariaChecked: btn.getAttribute('aria-checked'),
                hasOnCls: btn.classList.contains('on'),
                title: btn.title,
                parseOn: T.AI_PARSE.enabled,
                hdProOn: T.AI_HD.proOn,
                parseCached,
                hdCached,
                inds,
                ls: localStorage.getItem(T.AW_PRO_AI_KEY),
              };
            }""")
            ok_dl_on = (
                after_dl["ariaChecked"] == "true"
                and after_dl["hasOnCls"]
                and "고급 AI 켜짐" in after_dl["title"]
                and after_dl["parseOn"]
                and after_dl["hdProOn"]
                and after_dl["parseCached"]
                and after_dl["hdCached"]
                and any("on" in x["cls"] and "19분류" in x["txt"] for x in after_dl["inds"])
                and len(R2_HITS) == 2
            )
            check("A3. Download completes -> ON active, cached, Quick badge synced, tooltip updated", ok_dl_on, json.dumps({"hits": R2_HITS, **after_dl}, ensure_ascii=False))

            # 3. ON -> OFF keeps cache; OFF -> ON (already cached) activates immediately with ZERO download
            R2_HITS.clear()
            page.locator("#hdrAiProBtn").click()
            page.wait_for_timeout(150)
            after_off = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const btn = document.getElementById('hdrAiProBtn');
              return {
                ariaChecked: btn.getAttribute('aria-checked'),
                hasOnCls: btn.classList.contains('on'),
                title: btn.title,
                parseOn: T.AI_PARSE.enabled,
                hdProOn: T.AI_HD.proOn,
                parseCached: await T._isOnnxCached(T.AI_PARSE.url),
                hdCached: await T._isOnnxCached('/r2-models/photo-x4.onnx'),
                inds: [...document.querySelectorAll('.aiModeInd')].map(e => e.textContent.trim()),
              };
            }""")
            # Now click ON again (models already cached -> zero modal, zero fetch!)
            page.locator("#hdrAiProBtn").click()
            page.wait_for_timeout(200)
            after_re_on = page.evaluate("""() => ({
              modalOpen: !!document.getElementById('modal')?.open,
              ariaChecked: document.getElementById('hdrAiProBtn').getAttribute('aria-checked'),
              parseOn: window.__AW_TEST__.AI_PARSE.enabled,
              hdProOn: window.__AW_TEST__.AI_HD.proOn,
            })""")
            ok_cache_toggle = (
                after_off["ariaChecked"] == "false"
                and (not after_off["hasOnCls"])
                and "고급 AI 꺼짐" in after_off["title"]
                and after_off["parseCached"]
                and after_off["hdCached"]
                and any("기본 내장 마스크" in s for s in after_off["inds"])
                and (not after_re_on["modalOpen"])
                and after_re_on["ariaChecked"] == "true"
                and after_re_on["parseOn"]
                and after_re_on["hdProOn"]
                and len(R2_HITS) == 0
            )
            check("A4. ON->OFF preserves cache & cached OFF->ON activates immediately without redownload", ok_cache_toggle, f"off={after_off} reOn={after_re_on} hits={len(R2_HITS)}")

            # 4. Bidirectional sync with Settings modal & localStorage persistence across reload
            page.locator("#settingsBtn").click()
            page.wait_for_selector("#setAiMasterChk", timeout=5000)
            set_initial = page.evaluate("""() => ({
              master: document.getElementById('setAiMasterChk').checked,
              parse: document.getElementById('setAiParseChk').checked,
              hd: document.getElementById('setAiHdChk').checked,
            })""")
            # Uncheck master inside Settings -> header pill & Quick badge immediately switch OFF
            page.locator("#setAiMasterChk").uncheck()
            page.wait_for_timeout(150)
            after_set_off = page.evaluate("""() => ({
              hdrChecked: document.getElementById('hdrAiProBtn').getAttribute('aria-checked'),
              mobChecked: document.getElementById('mobAiProBtn').getAttribute('aria-checked'),
              menuChecked: document.getElementById('aiMenuMasterChk').checked,
              inds: [...document.querySelectorAll('.aiModeInd')].map(e => e.textContent.trim()),
            })""")
            # Re-check master inside Settings (cached -> instant ON) -> header pill immediately switches ON
            page.locator("#setAiMasterChk").check()
            page.wait_for_timeout(200)
            after_set_on = page.evaluate("""() => ({
              hdrChecked: document.getElementById('hdrAiProBtn').getAttribute('aria-checked'),
              mobChecked: document.getElementById('mobAiProBtn').getAttribute('aria-checked'),
              menuChecked: document.getElementById('aiMenuMasterChk').checked,
              inds: [...document.querySelectorAll('.aiModeInd')].map(e => e.textContent.trim()),
            })""")
            page.keyboard.press("Escape")
            page.wait_for_timeout(120)

            # Reload page -> verify localStorage persists ON state cleanly
            page.reload(wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.changePro && !!document.getElementById('hdrAiProBtn')", timeout=20000)
            page.wait_for_timeout(350)
            after_reload = page.evaluate("""() => ({
              hdrChecked: document.getElementById('hdrAiProBtn').getAttribute('aria-checked'),
              hasOnCls: document.getElementById('hdrAiProBtn').classList.contains('on'),
              title: document.getElementById('hdrAiProBtn').title,
              parseOn: window.__AW_TEST__.AI_PARSE.enabled,
              hdProOn: window.__AW_TEST__.AI_HD.proOn,
              inds: [...document.querySelectorAll('.aiModeInd')].map(e => e.textContent.trim()),
            })""")
            ok_sync_ls = (
                set_initial["master"] and set_initial["parse"] and set_initial["hd"]
                and after_set_off["hdrChecked"] == "false"
                and after_set_off["mobChecked"] == "false"
                and (not after_set_off["menuChecked"])
                and any("기본 내장 마스크" in s for s in after_set_off["inds"])
                and after_set_on["hdrChecked"] == "true"
                and after_set_on["mobChecked"] == "true"
                and after_set_on["menuChecked"]
                and any("19분류" in s for s in after_set_on["inds"])
                and after_reload["hdrChecked"] == "true"
                and after_reload["hasOnCls"]
                and after_reload["parseOn"]
                and after_reload["hdProOn"]
                and any("19분류" in s for s in after_reload["inds"])
            )
            check("A5. 100% bidirectional sync (Settings/Quick/Mobile) & localStorage persistence across reload", ok_sync_ls, json.dumps({"init": set_initial, "off": after_set_off, "on": after_set_on, "reload": after_reload}, ensure_ascii=False))

            # ===================================================================
            # PART B: MULTI-SCALE FACE DETECTION, 19-PART ROI MASK, SHADOW & SKIN
            # ===================================================================
            # Reset Pro AI OFF cleanly before Part B tests
            page.evaluate("""() => {
              window.__AW_TEST__.changePro('Master', false);
              localStorage.removeItem(window.__AW_TEST__.AW_PRO_AI_KEY);
            }""")
            page.wait_for_timeout(150)

            # Upload mid-range 3:2 image (face = 6.5% width)
            page.set_input_files("#photos", str(mid_img))
            page.wait_for_function("() => window.__AW_TEST__.photo()?.w === 2400", timeout=15000)
            page.wait_for_timeout(300)

            # B1. Multi-scale pass order: 768 -> 1440 -> 2x2 overlapping 1024px tiles + inverse coordinate transform
            ms_res = page.evaluate("""async (gt) => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const ref = await T.resolvePhotoSrc(p, false);
              const img = ref.img;
              const makeLmAt = (nx, ny, nw, nh) => {
                // Build 478 MediaPipe landmarks approximating face oval & eyes/lips inside [nx..nx+nw, ny..ny+nh]
                const pts = Array.from({ length: 478 }, (_, i) => {
                  const ang = (i / 478) * Math.PI * 2;
                  return {
                    x: nx + nw * (0.5 + 0.48 * Math.cos(ang)),
                    y: ny + nh * (0.5 + 0.48 * Math.sin(ang)),
                    z: 0
                  };
                });
                const oval = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
                oval.forEach((idx, k) => {
                  const a = (k / oval.length) * Math.PI * 2 - Math.PI / 2;
                  pts[idx] = { x: nx + nw * (0.5 + 0.48 * Math.cos(a)), y: ny + nh * (0.5 + 0.48 * Math.sin(a)), z: 0 };
                });
                const setRing = (idxs, cx, cy, rx, ry) => idxs.forEach((idx, k) => {
                  const a = (k / idxs.length) * Math.PI * 2;
                  pts[idx] = { x: nx + nw * (cx + rx * Math.cos(a)), y: ny + nh * (cy + ry * Math.sin(a)), z: 0 };
                });
                setRing([33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], 0.30, 0.42, 0.08, 0.035);
                setRing([362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398], 0.70, 0.42, 0.08, 0.035);
                setRing([70,63,105,66,107,55,65,52,53,46], 0.30, 0.32, 0.09, 0.025);
                setRing([300,293,334,296,336,285,295,282,283,276], 0.70, 0.32, 0.09, 0.025);
                setRing([61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185], 0.50, 0.76, 0.14, 0.05);
                setRing([98,97,2,326,327,294,278,344,440,275,4,45,220,115,48,64], 0.50, 0.58, 0.06, 0.04);
                return pts;
              };

              // Pixel-based realistic mock FaceLandmarker:
              // Scans actual pixels of the input canvas for warm skin-toned region and only succeeds
              // if the detected face box in the canvas is >= minFacePx wide (and optionally luma >= minLuma).
              const makePixelDetector = (minFacePx, minLuma = 0) => ({
                detect(cvEl) {
                  const w = cvEl.width, h = cvEl.height;
                  const d = cvEl.getContext('2d').getImageData(0, 0, w, h).data;
                  let x0 = w, y0 = h, x1 = -1, y1 = -1, cnt = 0, lumSum = 0;
                  for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                      const i = (y * w + x) * 4;
                      const r = d[i], g = d[i+1], b = d[i+2];
                      // Skin detector (warm R > G > B and above dark background)
                      if (r > 60 && r > g + 10 && g > b + 6 && (r - b) > 18) {
                        if (x < x0) x0 = x; if (x > x1) x1 = x;
                        if (y < y0) y0 = y; if (y > y1) y1 = y;
                        cnt++;
                        lumSum += 0.299 * r + 0.587 * g + 0.114 * b;
                      }
                    }
                  }
                  const fw = x1 - x0 + 1, fh = y1 - y0 + 1;
                  const meanLum = cnt ? lumSum / cnt : 0;
                  if (cnt < 25 || fw < minFacePx || meanLum < minLuma) return { faceLandmarks: [] };
                  // Ensure whole face is inside canvas (not cut in half)
                  if (x0 <= 2 || x1 >= w - 3 || y0 <= 2 || y1 >= h - 3) return { faceLandmarks: [] };
                  return { faceLandmarks: [makeLmAt(x0 / w, y0 / h, fw / w, fh / h)] };
                }
              });

              // Scenario 1: Misses 768px (face ~50px), hits 1440px (face ~93px)
              T.setFaceLandmarker(makePixelDetector(75));
              const box1440 = await T.detectMainFaceBoxSafe(img);
              const diag1440 = window.__AW_LAST_FACE_DETECT__;

              // Scenario 2: Misses 768px (~50px) AND 1440px (~93px), hits 2x2 1024px tile (face ~114px)!
              T.setFaceLandmarker(makePixelDetector(104));
              const boxTile = await T.detectMainFaceBoxSafe(img);
              const diagTile = window.__AW_LAST_FACE_DETECT__;
              const lmTile = await T.detectFaceLandmarksSafe(img, false);
              const diagLmTile = window.__AW_LAST_FACE_DETECT__;

              const errTileCx = boxTile ? Math.abs((boxTile.x + boxTile.w * 0.5) - gt.cx) : 999;
              const errTileCy = boxTile ? Math.abs((boxTile.y + boxTile.h * 0.5) - gt.cy) : 999;
              const errTileW = boxTile ? Math.abs(boxTile.w - gt.bw) : 999;

              return {
                pass1440Labels: diag1440.passes.map(x => `${x.label}:${x.w}`),
                hit1440: diag1440.hitPass,
                box1440,
                passTileLabels: diagTile.passes.map(x => `${x.label}:${x.w}`),
                hitTile: diagTile.hitPass,
                tileCount: diagTile.tileCount,
                boxTile,
                lmTileLen: lmTile?.length || 0,
                lmHit: diagLmTile.hitPass,
                errTileCx: +errTileCx.toFixed(4),
                errTileCy: +errTileCy.toFixed(4),
                errTileW: +errTileW.toFixed(4),
              };
            }""", mid_gt)

            ok_ms = (
                ms_res["pass1440Labels"][0].startswith("768:768")
                and ms_res["hit1440"] == "1440"
                and ms_res["hitTile"] is not None
                and ms_res["hitTile"].startswith("tile")
                and ms_res["lmHit"].startswith("tile")
                and ms_res["lmTileLen"] == 478
                and ms_res["errTileCx"] < 0.015
                and ms_res["errTileCy"] < 0.025
                and ms_res["errTileW"] < 0.015
            )
            check("B1. Multi-scale 768->1440->2x2 1024px tile cascade & exact inverse coords", ok_ms, json.dumps(ms_res))

            # B2. Dark / backlit portrait brightness(1.35) contrast(1.1) assist verification
            page.set_input_files("#photos", str(dark_img))
            page.wait_for_function("() => window.__AW_TEST__.photo()?.name?.includes('_tmp_midrange_dark')", timeout=15000)
            page.wait_for_timeout(250)
            bright_res = page.evaluate("""async (gt) => {
              const T = window.__AW_TEST__;
              const ref = await T.resolvePhotoSrc(T.photo(), false);
              const img = ref.img;
              const lumaLog = [];
              T.setFaceLandmarker({
                detect(cvEl) {
                  const w = cvEl.width, h = cvEl.height;
                  const d = cvEl.getContext('2d').getImageData(0, 0, w, h).data;
                  // Measure average luminance of the top 30% warm/skin-colored pixels (or max region) to detect brightness boost
                  let x0 = w, y0 = h, x1 = -1, y1 = -1, cnt = 0, maxLum = 0;
                  const skinLums = [];
                  for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                      const i = (y * w + x) * 4;
                      const r = d[i], g = d[i+1], b = d[i+2];
                      if (r > 42 && r > g + 8 && g > b + 4) {
                        if (x < x0) x0 = x; if (x > x1) x1 = x;
                        if (y < y0) y0 = y; if (y > y1) y1 = y;
                        cnt++;
                        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
                        skinLums.push(lum);
                        if (lum > maxLum) maxLum = lum;
                      }
                    }
                  }
                  skinLums.sort((a, b) => a - b);
                  const p90Lum = skinLums.length ? skinLums[Math.floor(skinLums.length * 0.9)] : 0;
                  lumaLog.push({ w, p90Lum: +p90Lum.toFixed(1), fw: x1 - x0 + 1, cnt });
                  // Only succeed after brightness(1.35) contrast(1.1) boosts lit cheek p90 above 90 AND on tile >= 92px
                  if (cnt < 25 || (x1 - x0 + 1) < 92 || p90Lum < 90) return { faceLandmarks: [] };
                  const nx = x0 / w, ny = y0 / h, nw = (x1 - x0 + 1) / w, nh = (y1 - y0 + 1) / h;
                  const pts = Array.from({ length: 478 }, (_, k) => {
                    const a = (k / 478) * Math.PI * 2;
                    return { x: nx + nw * (0.5 + 0.48 * Math.cos(a)), y: ny + nh * (0.5 + 0.48 * Math.sin(a)), z: 0 };
                  });
                  pts[10] = { x: nx + nw * 0.50, y: ny + nh * 0.04, z: 0 };
                  pts[152] = { x: nx + nw * 0.50, y: ny + nh * 0.96, z: 0 };
                  pts[33] = { x: nx + nw * 0.24, y: ny + nh * 0.42, z: 0 };
                  pts[133] = { x: nx + nw * 0.38, y: ny + nh * 0.42, z: 0 };
                  pts[362] = { x: nx + nw * 0.62, y: ny + nh * 0.42, z: 0 };
                  pts[263] = { x: nx + nw * 0.76, y: ny + nh * 0.42, z: 0 };
                  pts[4] = { x: nx + nw * 0.50, y: ny + nh * 0.58, z: 0 };
                  pts[1] = { x: nx + nw * 0.50, y: ny + nh * 0.60, z: 0 };
                  pts[0] = { x: nx + nw * 0.50, y: ny + nh * 0.73, z: 0 };
                  pts[17] = { x: nx + nw * 0.50, y: ny + nh * 0.79, z: 0 };
                  pts[61] = { x: nx + nw * 0.36, y: ny + nh * 0.76, z: 0 };
                  pts[291] = { x: nx + nw * 0.64, y: ny + nh * 0.76, z: 0 };
                  return { faceLandmarks: [pts] };
                }
              });
              const box = await T.detectMainFaceBoxSafe(img);
              const diag = window.__AW_LAST_FACE_DETECT__;
              const normal768 = lumaLog[0]?.p90Lum || 0;
              const bright768 = lumaLog[1]?.p90Lum || 0;
              return {
                hitPass: diag.hitPass,
                brightUsed: diag.brightUsed,
                normal768,
                bright768,
                lumaBoosted: bright768 > normal768 + 15,
                box,
                errCx: box ? +Math.abs((box.x + box.w * 0.5) - gt.cx).toFixed(4) : 999,
              };
            }""", dark_gt)
            ok_bright = (
                bright_res["brightUsed"]
                and bright_res["lumaBoosted"]
                and bright_res["hitPass"].endswith("+bright")
                and bright_res["errCx"] < 0.02
            )
            check("B2. Dark/backlit brightness(1.35) contrast(1.1) assist + tile detection", ok_bright, json.dumps(bright_res))

            # B3. 19-part SegFormer ROI-guided mask generation & full-frame projection on 3:2 6.5% face
            page.set_input_files("#photos", str(mid_img))
            page.wait_for_function("() => window.__AW_TEST__.photo()?.name?.includes('_tmp_midrange_3x2')", timeout=15000)
            page.wait_for_timeout(250)
            seg_res = page.evaluate("""async (gt) => {
              const T = window.__AW_TEST__;
              const ref = await T.resolvePhotoSrc(T.photo(), false);
              const img = ref.img;
              // Re-install pixel face detector that succeeds on tile
              T.setFaceLandmarker({
                detect(cvEl) {
                  const w = cvEl.width, h = cvEl.height;
                  const d = cvEl.getContext('2d').getImageData(0, 0, w, h).data;
                  let x0 = w, y0 = h, x1 = -1, y1 = -1, cnt = 0;
                  for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                      const i = (y * w + x) * 4;
                      if (d[i] > 100 && d[i] > d[i+1] + 15 && d[i+1] > d[i+2] + 8) {
                        if (x < x0) x0 = x; if (x > x1) x1 = x;
                        if (y < y0) y0 = y; if (y > y1) y1 = y;
                        cnt++;
                      }
                    }
                  }
                  const fw = x1 - x0 + 1, fh = y1 - y0 + 1;
                  if (cnt < 25 || fw < 100 || x0 <= 2 || x1 >= w - 3) return { faceLandmarks: [] };
                  const nx = x0 / w, ny = y0 / h, nw = fw / w, nh = fh / h;
                  const pts = Array.from({ length: 478 }, (_, k) => {
                    const a = (k / 478) * Math.PI * 2;
                    return { x: nx + nw * (0.5 + 0.48 * Math.cos(a)), y: ny + nh * (0.5 + 0.48 * Math.sin(a)), z: 0 };
                  });
                  const oval = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
                  oval.forEach((idx, k) => {
                    const a = (k / oval.length) * Math.PI * 2 - Math.PI / 2;
                    pts[idx] = { x: nx + nw * (0.5 + 0.48 * Math.cos(a)), y: ny + nh * (0.5 + 0.48 * Math.sin(a)), z: 0 };
                  });
                  const setRing = (idxs, cx, cy, rx, ry) => idxs.forEach((idx, k) => {
                    const a = (k / idxs.length) * Math.PI * 2;
                    pts[idx] = { x: nx + nw * (cx + rx * Math.cos(a)), y: ny + nh * (cy + ry * Math.sin(a)), z: 0 };
                  });
                  setRing([33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], 0.30, 0.42, 0.08, 0.035);
                  setRing([362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398], 0.70, 0.42, 0.08, 0.035);
                  setRing([70,63,105,66,107,55,65,52,53,46], 0.30, 0.32, 0.09, 0.025);
                  setRing([300,293,334,296,336,285,295,282,283,276], 0.70, 0.32, 0.09, 0.025);
                  setRing([61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185], 0.50, 0.76, 0.14, 0.05);
                  setRing([98,97,2,326,327,294,278,344,440,275,4,45,220,115,48,64], 0.50, 0.58, 0.06, 0.04);
                  return { faceLandmarks: [pts] };
                }
              });

              // Realistic mock 19-class SegFormer ONNX session:
              // Decodes the ImageNet-normalized [1,3,512,512] input tensor, checks skin pixel span;
              // ONLY produces face/hair/eye/lip classes if the skin region spans >= 60px inside the 512x512 tensor
              // (simulating real SegFormer losing tiny ~30px full-frame faces but excelling on ~130px ROI crops!).
              const segCalls = [];
              const m0=0.485,m1=0.456,m2=0.406,s0=0.229,s1=0.224,s2=0.225;
              T.AI_PARSE.session = {
                inputNames: ['pixel_values'],
                outputNames: ['logits'],
                async run(feeds) {
                  const tin = feeds.pixel_values;
                  const data = tin.data;
                  const S = 512, plane = S * S;
                  const ow = 128, oh = 128, olen = ow * oh;
                  let sx0 = ow, sx1 = -1, sy0 = oh, sy1 = -1;
                  const clsMap = new Uint8Array(olen);
                  for (let y = 0; y < oh; y++) {
                    const iy = Math.min(S - 1, y * 4 + 2);
                    for (let x = 0; x < ow; x++) {
                      const ix = Math.min(S - 1, x * 4 + 2);
                      const pIdx = iy * S + ix;
                      const r = (data[pIdx] * s0 + m0) * 255;
                      const g = (data[plane + pIdx] * s1 + m1) * 255;
                      const b = (data[2 * plane + pIdx] * s2 + m2) * 255;
                      if (r > 100 && r > g + 15 && g > b + 8) {
                        clsMap[y * ow + x] = 1; // skin
                        if (x < sx0) sx0 = x; if (x > sx1) sx1 = x;
                        if (y < sy0) sy0 = y; if (y > sy1) sy1 = y;
                      } else if (r < 48 && g < 38 && b < 34) {
                        clsMap[y * ow + x] = 13; // hair
                      }
                    }
                  }
                  const faceSpan512 = sx1 >= sx0 ? (sx1 - sx0 + 1) * 4 : 0;
                  segCalls.push({ faceSpan512 });
                  const logits = new Float32Array(19 * olen);
                  // Default class 0 (bg) = +5
                  for (let i = 0; i < olen; i++) logits[i] = 5;
                  if (faceSpan512 >= 60) {
                    for (let i = 0; i < olen; i++) {
                      const c = clsMap[i];
                      if (c !== 0) { logits[i] = -2; logits[c * olen + i] = 8; }
                    }
                  }
                  return { logits: { dims: [1, 19, oh, ow], data: logits } };
                }
              };
              T.AI_PARSE.enabled = true;

              // Case 1: parseFrame called WITH face ROI hint
              const fb = await T.detectMainFaceBoxSafe(img);
              const mcWithHint = await T.computeSegFormerFaceMasks(img, { faceBox: fb });
              let skinWithHint = 0, sumX = 0, sumY = 0;
              for (let y = 0; y < mcWithHint.h; y++) {
                for (let x = 0; x < mcWithHint.w; x++) {
                  if (mcWithHint.skin[y * mcWithHint.w + x] > 0.3) {
                    skinWithHint++;
                    sumX += (x + 0.5) / mcWithHint.w;
                    sumY += (y + 0.5) / mcWithHint.h;
                  }
                }
              }
              const cenX = skinWithHint ? sumX / skinWithHint : -1;
              const cenY = skinWithHint ? sumY / skinWithHint : -1;

              // Case 2: parseFrame called WITHOUT hint -> auto-detects small face and upgrades via ROI!
              segCalls.length = 0;
              const mcAutoRoi = await T.computeSegFormerFaceMasks(img, null);
              let skinAuto = 0;
              for (let i = 0; i < mcAutoRoi.skin.length; i++) if (mcAutoRoi.skin[i] > 0.3) skinAuto++;

              return {
                withHint: {
                  w: mcWithHint.w, h: mcWithHint.h, pro: mcWithHint.pro, roiUsed: mcWithHint.roiUsed,
                  skinWithHint,
                  minThresh: Math.max(4, Math.round(mcWithHint.w * mcWithHint.h * 0.0005)),
                  errCx: +Math.abs(cenX - gt.cx).toFixed(4),
                  errCy: +Math.abs(cenY - gt.cy).toFixed(4),
                },
                autoRoi: {
                  calls: segCalls,
                  roiUsed: mcAutoRoi.roiUsed,
                  skinAuto,
                }
              };
            }""", mid_gt)

            ok_seg = (
                seg_res["withHint"]["pro"]
                and seg_res["withHint"]["roiUsed"]
                and seg_res["withHint"]["skinWithHint"] > seg_res["withHint"]["minThresh"]
                and seg_res["withHint"]["errCx"] < 0.02
                and seg_res["withHint"]["errCy"] < 0.03
                and seg_res["autoRoi"]["roiUsed"]
                and seg_res["autoRoi"]["skinAuto"] > 200
                and len(seg_res["autoRoi"]["calls"]) == 2
                and seg_res["autoRoi"]["calls"][1]["faceSpan512"] >= 90
            )
            check("B3. 19-part SegFormer ROI-guided masking & auto-ROI upgrade on 6.5% face", ok_seg, json.dumps(seg_res))

            # B4. End-to-end '원클릭 AI 그림자 제거' & 'AI 피부결 보정' on mid-range 6.5% face (19-part Pro + relaxed 0.0005 cutoff)
            e2e_res = page.evaluate("""async (gt) => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const PAC = window.AWEngine.PhotoAnalysisCache;
              p.cmMc = null; p.cmLm = null; p.cmLms = null;
              p.faceLightMask = null; p.faceLightAmt = 0;
              p.skinRetouchMask = null; p.skinRetouch = null;
              PAC.invalidate(p.id);

              const waitPaint = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
              // Capture shaded face brightness BEFORE shadow lift
              T.markDirty(1);
              T.paint(true);
              await waitPaint();
              const sampleFaceRegion = () => {
                const c = T.preview;
                const ctx = c.getContext('2d');
                const w = c.width, h = c.height;
                const sx = Math.max(0, Math.floor((gt.x) * w));
                const sy = Math.max(0, Math.floor((gt.y) * h));
                const sw = Math.max(4, Math.ceil((gt.bw * 0.45) * w));
                const sh = Math.max(4, Math.ceil((gt.bh) * h));
                const d = ctx.getImageData(sx, sy, sw, sh).data;
                let s = 0, n = 0;
                for (let i = 0; i < d.length; i += 4) { s += 0.299 * d[i] + 0.587 * d[i+1] + 0.114 * d[i+2]; n++; }
                return n ? s / n : 0;
              };
              const beforeLuma = sampleFaceRegion();

              // 1) Run 원클릭 AI 그림자 제거 with 19-part Pro AI
              await T.runAiFaceShadow();
              const toastShadow = document.getElementById('toast')?.textContent || '';
              const hasShadowMask = !!(p.faceLightMask?.canvas);
              p.faceLightAmt = 80;
              T.markDirty(1);
              T.paint(true);
              await waitPaint();
              const afterShadowLuma = sampleFaceRegion();

              // 2) Run AI 피부결 보정 with 19-part Pro AI
              await T.runAiSkinRetouch();
              const toastSkin = document.getElementById('toast')?.textContent || '';
              const hasSkinMask = !!(p.skinRetouchMask?.canvas && p.skinRetouch?.on);
              const skinModeTag = p.skinRetouch?.modeTag || '';
              // Check cheek pixels in skinRetouchMask are NOT wiped out by oversized eye/lip punch
              let skinMaskActivePx = 0;
              if (p.skinRetouchMask?.canvas) {
                const mc = p.skinRetouchMask.canvas;
                const md = mc.getContext('2d').getImageData(0, 0, mc.width, mc.height).data;
                for (let i = 3; i < md.length; i += 4) if (md[i] > 60) skinMaskActivePx++;
              }

              // 3) Test relaxed 0.0005 cutoff specifically in Basic 6-class mode where skin area is ~0.10% (below old 0.002, above new 0.0005!)
              T.AI_PARSE.enabled = false;
              p.cmMc = null; p.faceLightMask = null; p.skinRetouchMask = null; p.skinRetouch = null;
              PAC.invalidate(p.id, 'mc');
              // Mock MediaPipe multiclass returning a small 0.12% skin oval (~52 pixels out of 256*171=43776; old cutoff 0.002=88 rejected it, new 0.0005=22 accepts it!)
              T.setMcSegmenter({
                segment(cvEl) {
                  const mw = cvEl.width, mh = cvEl.height, len = mw * mh;
                  const mk = () => new Float32Array(len);
                  const bg = mk(), hair = mk(), bodySkin = mk(), faceSkin = mk(), clothes = mk(), others = mk();
                  bg.fill(1);
                  const cx = Math.round(mw * gt.cx), cy = Math.round(mh * gt.cy);
                  const rx = Math.max(2, mw * 0.018), ry = Math.max(2, mh * 0.024);
                  for (let y = 0; y < mh; y++) {
                    for (let x = 0; x < mw; x++) {
                      const d2 = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
                      if (d2 <= 1) { faceSkin[y * mw + x] = 0.95; bg[y * mw + x] = 0.05; }
                    }
                  }
                  const wrap = arr => ({ width: mw, height: mh, getAsFloat32Array: () => arr });
                  return { confidenceMasks: [wrap(bg), wrap(hair), wrap(bodySkin), wrap(faceSkin), wrap(clothes), wrap(others)], close() {} };
                }
              });
              await T.runAiFaceShadow();
              const basicShadowOk = !!(p.faceLightMask?.canvas) && !(document.getElementById('toast')?.textContent || '').includes('찾지 못했어요');
              await T.runAiSkinRetouch();
              const basicSkinOk = !!(p.skinRetouchMask?.canvas && p.skinRetouch?.on) && !(document.getElementById('toast')?.textContent || '').includes('찾지 못했어요');

              return {
                hasShadowMask,
                toastShadow,
                beforeLuma: +beforeLuma.toFixed(2),
                afterShadowLuma: +afterShadowLuma.toFixed(2),
                lumaLift: +(afterShadowLuma - beforeLuma).toFixed(2),
                hasSkinMask,
                toastSkin,
                skinModeTag,
                skinMaskActivePx,
                basicShadowOk,
                basicSkinOk,
              };
            }""", mid_gt)

            ok_e2e = (
                e2e_res["hasShadowMask"]
                and ("찾지 못했어요" not in e2e_res["toastShadow"])
                and e2e_res["lumaLift"] > 3.0
                and e2e_res["hasSkinMask"]
                and ("찾지 못했어요" not in e2e_res["toastSkin"])
                and ("19부위" in e2e_res["skinModeTag"])
                and e2e_res["skinMaskActivePx"] > 100
                and e2e_res["basicShadowOk"]
                and e2e_res["basicSkinOk"]
            )
            check("B4. End-to-end AI Face Shadow & AI Skin Retouch on 6.5% mid-range portrait (Pro 19-part + Basic 0.0005 cutoff)", ok_e2e, json.dumps(e2e_res, ensure_ascii=False))

            # B5. Frontal & Side-positioned portraits regression check
            front_side_ok = True
            fs_details = {}
            for label, img_path, gt_info in [("frontal", frontal_img, front_gt), ("side", side_img, side_gt)]:
                page.set_input_files("#photos", str(img_path))
                page.wait_for_function(f"() => window.__AW_TEST__.photo()?.name?.includes('{img_path.stem}')", timeout=15000)
                page.wait_for_timeout(200)
                r = page.evaluate("""async (gt) => {
                  const T = window.__AW_TEST__;
                  const p = T.photo();
                  const PAC = window.AWEngine.PhotoAnalysisCache;
                  p.cmMc = null; p.cmLm = null; p.cmLms = null;
                  p.faceLightMask = null; p.skinRetouchMask = null; p.skinRetouch = null;
                  PAC.invalidate(p.id);
                  T.AI_PARSE.enabled = true;
                  const ref = await T.resolvePhotoSrc(p, false);
                  const box = await T.detectMainFaceBoxSafe(ref.img);
                  if (ref.owned) ref.img?.close?.();
                  await T.runAiFaceShadow();
                  const shOk = !!p.faceLightMask?.canvas;
                  await T.runAiSkinRetouch();
                  const skOk = !!(p.skinRetouchMask?.canvas && p.skinRetouch?.on);
                  return {
                    found: !!box,
                    errCx: box ? +Math.abs((box.x + box.w * 0.5) - gt.cx).toFixed(4) : 999,
                    shOk,
                    skOk,
                  };
                }""", gt_info)
                fs_details[label] = r
                if not (r["found"] and r["errCx"] < 0.025 and r["shOk"] and r["skOk"]):
                    front_side_ok = False
            check("B5. Frontal (24% face) & off-center side (7.5% face) portraits pass shadow + skin + 19-part", front_side_ok, json.dumps(fs_details))

            # Check desktop errors
            real_d_err = [e for e in d_errors if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e]
            check("A6. Desktop zero unexpected console/page errors", len(real_d_err) == 0, "; ".join(real_d_err[:4]))
            ctx.close()

            # ===================================================================
            # PART A-2: MOBILE HEADER (390x844 & 360x800) RESPONSIVE AI CHIP & SYNC
            # ===================================================================
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            m_errors: list[str] = []
            mpage.on("pageerror", lambda e: m_errors.append(f"pageerror: {e}"))
            mpage.on("console", lambda m: m_errors.append(f"console.error: {m.text}") if m.type == "error" else None)

            mpage.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_function("() => !!window.__AW_TEST__?.changePro && !!document.getElementById('mobAiProBtn')", timeout=20000)
            mpage.wait_for_timeout(400)
            if mpage.locator("#onboardToast [data-ob='skip']").count():
                try:
                    mpage.locator("#onboardToast [data-ob='skip']").click(timeout=1000)
                except Exception:
                    pass

            mob_layouts = {}
            for vw, vh in [(390, 844), (360, 800)]:
                mpage.set_viewport_size({"width": vw, "height": vh})
                for mode_name, act_name in [("quick", "quickMode"), ("frame", "single")]:
                    mpage.evaluate(f"() => document.querySelector('[data-mob-mode=\"{act_name}\"]')?.click()")
                    mpage.wait_for_timeout(150)
                    mob_layouts[f"{vw}_{mode_name}"] = mpage.evaluate("""() => {
                      const hdr = document.querySelector('header');
                      const bar = document.getElementById('mobTopBar');
                      const ai = document.getElementById('mobAiProBtn');
                      const kids = [...bar.children].filter(el => {
                        const r = el.getBoundingClientRect();
                        return r.width > 0 && r.height > 0 && getComputedStyle(el).display !== 'none';
                      });
                      const rects = kids.map(el => ({ id: el.id || el.className, r: el.getBoundingClientRect() }));
                      let overlap = false;
                      for (let i = 0; i < rects.length - 1; i++) {
                        if (rects[i].r.right > rects[i + 1].r.left + 1) overlap = true;
                      }
                      const ar = ai.getBoundingClientRect();
                      const hr = hdr.getBoundingClientRect();
                      const maxRight = Math.max(...rects.map(x => x.r.right));
                      return {
                        vis: ar.width >= 38 && ar.height >= 24 && ar.height <= 34,
                        text: ai.textContent.trim(),
                        hdrH: Math.round(hr.height),
                        noOverflow: hdr.scrollWidth <= hdr.clientWidth + 1 && maxRight <= window.innerWidth + 1,
                        noOverlap: !overlap,
                        singleRow: hr.height <= 56 && rects.every(x => x.r.top >= hr.top - 1 && x.r.bottom <= hr.bottom + 2),
                        maxRight: Math.round(maxRight),
                        vw: window.innerWidth,
                      };
                    }""")
            mpage.set_viewport_size({"width": 390, "height": 844})
            ok_mob_layout = all(
                v["vis"] and v["text"] == "AI" and v["noOverflow"] and v["noOverlap"] and v["singleRow"]
                for v in mob_layouts.values()
            )
            check("A7. Mobile (390x844 & 360x800) compact 'AI' chip single-row & zero overflow/overlap", ok_mob_layout, json.dumps(mob_layouts, ensure_ascii=False))

            # Mobile click toggle: uncached -> download -> ON -> synced with #aiMenuMasterChk -> OFF keeps cache
            mpage.evaluate("""async () => {
              localStorage.removeItem(window.__AW_TEST__.AW_PRO_AI_KEY);
              if ('caches' in window) await caches.delete(window.__AW_TEST__.AW_ONNX_CACHE);
            }""")
            R2_SLOW_MODE["slow"] = False
            mpage.locator("#mobAiProBtn").click()
            mpage.wait_for_selector("#r2DlGo", timeout=5000)
            mpage.locator("#r2DlGo").click()
            mpage.wait_for_function(
                "() => document.getElementById('mobAiProBtn').getAttribute('aria-checked') === 'true' && !document.getElementById('modal')?.open",
                timeout=10000,
            )
            mob_sync = mpage.evaluate("""() => ({
              mobChecked: document.getElementById('mobAiProBtn').getAttribute('aria-checked'),
              mobOn: document.getElementById('mobAiProBtn').classList.contains('on'),
              mobTitle: document.getElementById('mobAiProBtn').title,
              menuMaster: document.getElementById('aiMenuMasterChk').checked,
              hdrChecked: document.getElementById('hdrAiProBtn').getAttribute('aria-checked'),
            })""")
            mpage.locator("#mobAiProBtn").click()
            mpage.wait_for_timeout(150)
            mob_off = mpage.evaluate("""async () => ({
              mobChecked: document.getElementById('mobAiProBtn').getAttribute('aria-checked'),
              menuMaster: document.getElementById('aiMenuMasterChk').checked,
              cached: await window.__AW_TEST__._isOnnxCached(window.__AW_TEST__.AI_PARSE.url),
            })""")
            ok_mob_toggle = (
                mob_sync["mobChecked"] == "true"
                and mob_sync["mobOn"]
                and "고급 AI 켜짐" in mob_sync["mobTitle"]
                and mob_sync["menuMaster"]
                and mob_sync["hdrChecked"] == "true"
                and mob_off["mobChecked"] == "false"
                and (not mob_off["menuMaster"])
                and mob_off["cached"]
            )
            check("A8. Mobile AI chip download flow, bidirectional sync, and cache-preserving OFF", ok_mob_toggle, f"on={mob_sync} off={mob_off}")

            real_m_err = [e for e in m_errors if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e]
            check("A9. Mobile zero unexpected console/page errors", len(real_m_err) == 0, "; ".join(real_m_err[:4]))

            mctx.close()
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        for f in (mid_img, dark_img, frontal_img, side_img):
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
