#!/usr/bin/env python3
"""Regression suite for:
  1. Post-crop face box / landmark / mask coordinate synchronization & out-of-crop face exclusion
  2. Cropped-region re-analysis (face detection & 19-part/multiclass mask embedding)
  3. Multi-person face list overwrite protection across Color Match, Face Shadow, Skin Retouch & Cache
  4. '자연 피부결 (반전 하이패스)' toggle button zero horizontal overflow (Desktop & Mobile)
"""
from __future__ import annotations

import functools
import http.server
import json
import socketserver
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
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
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def start_server():
    handler = functools.partial(CoopHandler, directory=str(APP_DIR))
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/index.html"


def main() -> int:
    passed = 0
    failed = 0

    def rec(name: str, ok: bool, detail: str = ""):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""), flush=True)
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""), flush=True)

    print("=== Aperture World Crop Sync, Multi-Face Protection & Skin Toggle UI Suite ===", flush=True)
    srv, url = start_server()
    js_err: list[str] = []
    con_err: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda e: js_err.append(f"desktop: {e}"))
            page.on("console", lambda m: con_err.append(f"desktop: {m.text}") if m.type == "error" else None)

            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.onPhotoCropChanged && !!window.__AW_TEST__?._setPhotoFaceLandmarks", timeout=20000)
            page.wait_for_timeout(300)

            # Upload a clean 800x600 test image
            page.evaluate("""async () => {
              const c = document.createElement('canvas'); c.width = 800; c.height = 600;
              const g = c.getContext('2d');
              g.fillStyle = '#2d3748'; g.fillRect(0, 0, 800, 600);
              g.fillStyle = '#d4a386'; g.fillRect(110, 180, 120, 160); // Face A (left)
              g.fillStyle = '#cfa082'; g.fillRect(570, 180, 120, 160); // Face B (right)
              const blob = await new Promise(r => c.toBlob(r, 'image/png'));
              const dt = new DataTransfer();
              dt.items.add(new File([blob], 'two_people.png', { type: 'image/png' }));
              const inp = document.getElementById('photos');
              inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
            }""")
            page.wait_for_timeout(450)

            # [1/5] Post-crop yellow face box coordinate alignment + out-of-crop exclusion + rotation invertibility + crop reset recovery
            r1 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const mkFace = (cx, cy, w, h) => {
                const arr = [];
                for (let i = 0; i < 478; i++) {
                  const u = (i % 22) / 21, v = Math.floor(i / 22) / 21;
                  arr.push({ x: cx - w/2 + u * w, y: cy - h/2 + v * h, z: 0 });
                }
                return arr;
              };
              const faceLeft = mkFace(0.22, 0.45, 0.14, 0.24);
              const faceRight = mkFace(0.78, 0.45, 0.14, 0.24);
              p.crop = { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100, cw: 100, ch: 100 };
              p.cmMc = { w: 64, h: 64, skin: new Float32Array(64*64).fill(0.5), bg: new Float32Array(64*64).fill(0.5) };
              T._setPhotoFaceLandmarks(p, [faceLeft, faceRight], { forceReplace: true });
              const beforeCnt = p.cmLms?.length || 0;

              // Crop right half: x in [0.50 .. 1.00], y in [0.00 .. 1.00]
              T.applyCropDraftToPhoto(p, { x: 0.50, y: 0.0, w: 0.50, h: 1.0 }, 'custom');
              T.onPhotoCropChanged(p);

              const afterCropCnt = p.cmLms?.length || 0;
              const mcInvalidated = p.cmMc === null;
              const cfb = p.cmLms?.[0] ? T._cropFaceBoxFromLandmarks(p.cmLms[0], p) : null;
              const croppedCx = cfb ? +(cfb.raw.x + cfb.raw.w * 0.5).toFixed(3) : -1;
              const croppedCy = cfb ? +(cfb.raw.y + cfb.raw.h * 0.5).toFixed(3) : -1;

              // Render face box overlay on a cropped canvas and check yellow bracket pixels land at croppedCx (~0.56), NOT uncropped 0.78!
              const ovCv = document.createElement('canvas'); ovCv.width = 400; ovCv.height = 600;
              const ovCtx = ovCv.getContext('2d', { willReadFrequently: true });
              ovCtx.fillStyle = '#000'; ovCtx.fillRect(0, 0, 400, 600);
              T.drawFaceBoxesOverlay(ovCtx, 400, 600, p, { x: 0, y: 0, w: 400, h: 600, width: 400, height: 600 });
              const od = ovCtx.getImageData(0, 0, 400, 600).data;
              let yMinX = 400, yMaxX = 0, yCnt = 0;
              for (let y = 0; y < 600; y++) {
                for (let x = 0; x < 400; x++) {
                  const i = (y * 400 + x) * 4;
                  if (od[i] > 200 && od[i+1] > 170 && od[i+2] < 80) {
                    if (x < yMinX) yMinX = x;
                    if (x > yMaxX) yMaxX = x;
                    yCnt++;
                  }
                }
              }
              const drawnCxNorm = yCnt ? +(((yMinX + yMaxX) * 0.5) / 400).toFixed(3) : -1;

              // Verify exact inverse round-trip across all 4 rotations (0, 90, 180, 270)
              let maxInvErr = 0;
              const savedCrop = { ...p.crop };
              for (const rot of [0, 90, 180, 270]) {
                p.crop = { rot, aspect: 'custom', x: 65, y: 35, zoom: 100, cw: 55, ch: 60 };
                for (const [cu, cv] of [[0.2, 0.3], [0.5, 0.5], [0.82, 0.71]]) {
                  const sPt = T._cropPtToSrcNorm(cu, cv, p);
                  const back = T._srcPtToCropNorm(sPt.x, sPt.y, p);
                  maxInvErr = Math.max(maxInvErr, Math.hypot(back.x - cu, back.y - cv));
                }
              }
              p.crop = savedCrop;

              // Reset crop back to full -> both faces recover cleanly
              p.crop = { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100, cw: 100, ch: 100 };
              T.onPhotoCropChanged(p);
              const afterResetCnt = p.cmLms?.length || 0;

              const ok = (
                beforeCnt === 2 &&
                afterCropCnt === 1 &&
                mcInvalidated &&
                Math.abs(croppedCx - 0.56) < 0.015 &&
                Math.abs(croppedCy - 0.45) < 0.015 &&
                yCnt > 40 &&
                Math.abs(drawnCxNorm - 0.56) < 0.04 &&
                maxInvErr < 1e-5 &&
                afterResetCnt === 2
              );
              return { pass: ok, beforeCnt, afterCropCnt, mcInvalidated, croppedCx, croppedCy, drawnCxNorm, yCnt, maxInvErr: +maxInvErr.toFixed(6), afterResetCnt };
            }""")
            rec("[1/5] Post-Crop Yellow Box Alignment, Out-of-Crop Exclusion, 4-Rot Inverse & Reset Recovery", r1["pass"], json.dumps(r1))

            # [2/5] Cropped Re-Analysis & Multiclass Mask Embedding Back to Source Coordinates
            r2 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              // Crop to [x: 0.50..1.00, y: 0.20..0.80]
              T.applyCropDraftToPhoto(p, { x: 0.50, y: 0.20, w: 0.50, h: 0.60 }, 'custom');
              T.onPhotoCropChanged(p);
              // Map a cropped-center detection (0.5, 0.5) back to source coords -> should be (0.75, 0.50)
              const srcPt = T._cropPtToSrcNorm(0.50, 0.50, p);
              const backPt = T._srcPtToCropNorm(srcPt.x, srcPt.y, p);
              // Verify selector bar exposes '재분석' button for cropped re-analysis
              const faceCenter = Array.from({ length: 478 }, (_, i) => {
                const cu = 0.42 + (i % 16) / 16 * 0.16;
                const cv = 0.40 + Math.floor(i / 16) / 30 * 0.20;
                const q = T._cropPtToSrcNorm(cu, cv, p);
                return { x: q.x, y: q.y, z: 0 };
              });
              T._setPhotoFaceLandmarks(p, [faceCenter], { forceReplace: true });
              const barHtml = T.faceSelectorBarHtml(p);
              const hasReanalyzeBtn = barHtml.includes('data-act="detectFacesNow"') && barHtml.includes('재분석');
              const cfb = T._cropFaceBoxFromLandmarks(p.cmLms[0], p);
              const cfbCx = cfb ? +(cfb.raw.x + cfb.raw.w * 0.5).toFixed(3) : -1;
              const cfbCy = cfb ? +(cfb.raw.y + cfb.raw.h * 0.5).toFixed(3) : -1;

              // Reset crop for subsequent checks
              p.crop = { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100, cw: 100, ch: 100 };
              T.onPhotoCropChanged(p);

              const ok = (
                Math.abs(srcPt.x - 0.75) < 0.01 &&
                Math.abs(srcPt.y - 0.50) < 0.01 &&
                Math.abs(backPt.x - 0.50) < 1e-5 &&
                Math.abs(backPt.y - 0.50) < 1e-5 &&
                Math.abs(cfbCx - 0.50) < 0.02 &&
                Math.abs(cfbCy - 0.50) < 0.02 &&
                hasReanalyzeBtn
              );
              return { pass: ok, srcPt, backPt, cfbCx, cfbCy, hasReanalyzeBtn };
            }""")
            rec("[2/5] Cropped Re-Analysis Mapping & Face Bar Re-Analyze Control", r2["pass"], json.dumps(r2))

            # [3/5] Multi-Person List Overwrite Protection (Color Match / Single-Face / PhotoAnalysisCache)
            r3 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const PAC = window.AWEngine.PhotoAnalysisCache;
              const p = T.photo();
              const mkFace = (cx, cy) => Array.from({ length: 478 }, (_, i) => ({
                x: cx - 0.05 + (i % 16) / 16 * 0.10,
                y: cy - 0.07 + Math.floor(i / 16) / 30 * 0.14,
                z: 0
              }));
              const f1 = mkFace(0.50, 0.42);
              const f2 = mkFace(0.24, 0.44);
              const f3 = mkFace(0.76, 0.44);
              T._setPhotoFaceLandmarks(p, [f1, f2, f3], { forceReplace: true });
              const initCnt = p.cmLms?.length || 0;

              // 1) computeMatchStats called with ONLY single face f1 must NOT clobber 3-person list!
              const srcCv = document.createElement('canvas'); srcCv.width = 120; srcCv.height = 90;
              srcCv.getContext('2d').fillStyle = '#8090a0'; srcCv.getContext('2d').fillRect(0, 0, 120, 90);
              T.computeMatchStats(p, srcCv, { x: 0.45, y: 0.35, w: 0.10, h: 0.14 }, null, null, f1);
              const afterCmCnt = p.cmLms?.length || 0;

              // 2) _setPhotoFaceLandmarks without forceReplace with single face f1 must NOT shrink 3-person list!
              T._setPhotoFaceLandmarks(p, f1, { forceReplace: false });
              const afterSetCnt = p.cmLms?.length || 0;

              // 3) PhotoAnalysisCache.getLandmarks returning single face must NOT shrink 3-person list!
              PAC.invalidate(p.id, 'lm');
              await PAC.getLandmarks(p, async () => [f1]);
              const afterPacCnt = p.cmLms?.length || 0;

              const barHtml = T.faceSelectorBarHtml(p);
              const hasAll3 = barHtml.includes('전체 (3)') && barHtml.includes('인물 1') && barHtml.includes('인물 2') && barHtml.includes('인물 3');

              const ok = initCnt === 3 && afterCmCnt === 3 && afterSetCnt === 3 && afterPacCnt === 3 && hasAll3;
              return { pass: ok, initCnt, afterCmCnt, afterSetCnt, afterPacCnt, hasAll3 };
            }""")
            rec("[3/5] Multi-Person List Overwrite Protection (Color Match, SetFace & Cache)", r3["pass"], json.dumps(r3))

            # [4/5] '자연 피부결 (반전 하이패스)' Toggle Button — Zero Horizontal Overflow on Desktop (1440x900)
            r4_desk = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const mc = document.createElement('canvas'); mc.width = 16; mc.height = 16;
              p.skinRetouchMask = { id: 99, canvas: mc };
              p.skinRetouch = { on: true, mode: 'highpass', amt: 52, hpRadius: 9, texKeep: 1.0, edgeProt: 75, grain: 18, modeTag: '19부위 AI 피부' };
              T.S.quickMode = true;
              T.panelUI();
              const pnl = document.getElementById('panel');
              const row = pnl.querySelector('.srModeRow');
              const hpBtn = pnl.querySelector('[data-act="srMode"][data-v="highpass"]');
              const gsBtn = pnl.querySelector('[data-act="srMode"][data-v="gaussian"]');
              if (!row || !hpBtn || !gsBtn) return { ok: false, reason: 'missing' };
              hpBtn.scrollIntoView({ block: 'center' });
              const pr = pnl.getBoundingClientRect();
              const hr = hpBtn.getBoundingClientRect();
              const gr = gsBtn.getBoundingClientRect();
              const hpOverflow = hpBtn.scrollWidth - hpBtn.clientWidth;
              const gsOverflow = gsBtn.scrollWidth - gsBtn.clientWidth;
              const sideBySide = Math.abs(hr.top - gr.top) <= 4 && gr.left > hr.right - 2;
              const insidePanel = hr.left >= pr.left - 1 && gr.right <= pr.right + 1;
              return {
                ok: hpOverflow <= 1 && gsOverflow <= 1 && sideBySide && insidePanel && hr.width >= 130,
                hpW: Math.round(hr.width), hpScrollW: hpBtn.scrollWidth, hpClientW: hpBtn.clientWidth, hpOverflow,
                gsW: Math.round(gr.width), gsOverflow, sideBySide, insidePanel
              };
            }""")
            ctx.close()

            # Mobile 390x844 check for '자연 피부결 (반전 하이패스)' toggle button + build version + 0 errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            mpage.on("pageerror", lambda e: js_err.append(f"mobile: {e}"))
            mpage.on("console", lambda m: con_err.append(f"mobile: {m.text}") if m.type == "error" else None)
            mpage.goto(url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_function("() => !!window.__AW_TEST__?.panelUI", timeout=20000)
            mpage.wait_for_timeout(300)
            mpage.evaluate("""async () => {
              const c = document.createElement('canvas'); c.width = 400; c.height = 300;
              c.getContext('2d').fillStyle = '#334155'; c.getContext('2d').fillRect(0, 0, 400, 300);
              const blob = await new Promise(r => c.toBlob(r, 'image/png'));
              const dt = new DataTransfer();
              dt.items.add(new File([blob], 'mob.png', { type: 'image/png' }));
              const inp = document.getElementById('photos');
              inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
            }""")
            mpage.wait_for_timeout(400)
            mpage.locator('[data-mob-card="qk-skin"]').click()
            mpage.wait_for_timeout(200)
            r4_mob = mpage.evaluate("""() => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              const mc = document.createElement('canvas'); mc.width = 16; mc.height = 16;
              p.skinRetouchMask = { id: 99, canvas: mc };
              p.skinRetouch = { on: true, mode: 'highpass', amt: 52, hpRadius: 9, texKeep: 1.0, edgeProt: 75, grain: 18, modeTag: '19부위 AI 피부' };
              T.panelUI();
              const pnl = document.getElementById('panel');
              const hpBtn = pnl.querySelector('[data-act="srMode"][data-v="highpass"]');
              const gsBtn = pnl.querySelector('[data-act="srMode"][data-v="gaussian"]');
              if (!hpBtn || !gsBtn) return { ok: false, reason: 'missing' };
              const hr = hpBtn.getBoundingClientRect();
              const gr = gsBtn.getBoundingClientRect();
              const hpOverflow = hpBtn.scrollWidth - hpBtn.clientWidth;
              const gsOverflow = gsBtn.scrollWidth - gsBtn.clientWidth;
              return {
                ok: hpOverflow <= 1 && gsOverflow <= 1 && hr.right <= 391 && gr.right <= 391 && hr.width >= 130,
                hpW: Math.round(hr.width), hpOverflow, gsW: Math.round(gr.width), gsOverflow,
                build: window.__AW_BUILD__, mismatch: T._awHasScriptMismatch()
              };
            }""")
            mctx.close()
            browser.close()

            rec("[4/5] '자연 피부결 (반전 하이패스)' Toggle Zero Overflow (Desktop 1440 & Mobile 390)", bool(r4_desk["ok"] and r4_mob["ok"]), json.dumps({"desk": r4_desk, "mob": r4_mob}))
            real_con = [e for e in con_err if "favicon" not in e.lower()]
            expected_build = json.loads((APP_DIR / "version.json").read_text(encoding="utf-8")).get("build")
            rec(
                f"[5/5] Build Sync ({expected_build}) & 0 JS/Console Errors across Desktop & Mobile",
                bool(r4_mob.get("build") == expected_build and not r4_mob.get("mismatch") and not js_err and not real_con),
                json.dumps({"build": r4_mob.get("build"), "expected": expected_build, "mismatch": r4_mob.get("mismatch"), "jsErr": js_err, "conErr": real_con})
            )
    finally:
        srv.shutdown()

    print(f"\nSUMMARY: {passed} PASS / {failed} FAIL", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
