#!/usr/bin/env python3
"""Unit & browser regression suite for:
  1. 2x2 Tile Crop Inverse Coordinate Transform (fullX = tileX + x*tileW, fullY = tileY + y*tileH, fullW = w*tileW, fullH = h*tileH; error < 1%)
  2. Non-Human False Positive Rejection (car grille / metallic bumper / wall / background pattern rejected via skin-tone ratio + landmark eye/nose/mouth geometry + confidence >= 0.40)
  3. Genuine Human Face Recall (central 3/4 portrait, dark/backlit portrait, B&W monochrome portrait, dark concert stage portrait)
"""
from __future__ import annotations

import functools
import http.server
import json
import re
import socketserver
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
INDEX_HTML = APP_DIR / "index.html"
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

    print("=== Aperture World Tile Inverse Transform & Non-Human Face Guard Suite ===", flush=True)

    # [1/6] Static guard: minFaceDetectionConfidence & minFacePresenceConfidence in [0.25..0.30] (preserves 3/4 profile recall)
    html = INDEX_HTML.read_text(encoding="utf-8")
    m_det = re.search(r"minFaceDetectionConfidence\s*:\s*([0-9.]+)", html)
    m_pres = re.search(r"minFacePresenceConfidence\s*:\s*([0-9.]+)", html)
    det_conf = float(m_det.group(1)) if m_det else 0.0
    pres_conf = float(m_pres.group(1)) if m_pres else 0.0
    rec(
        "[1/6] Static FaceLandmarker Confidence Balanced (0.25..0.30 for 3/4 profile recall)",
        0.25 <= det_conf <= 0.30 and 0.25 <= pres_conf <= 0.30,
        json.dumps({"minFaceDetectionConfidence": det_conf, "minFacePresenceConfidence": pres_conf}),
    )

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
            page.wait_for_function("() => !!window.__AW_TEST__?._mapTileBoxToFull && !!window.__AW_TEST__?._validateDetectedFace", timeout=20000)
            page.wait_for_timeout(250)

            # [2/5] Pure unit test: 2x2 tile inverse transform math across aspect ratios (coord error < 1%)
            r2 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const tiles = [
                [0.00, 0.00, 0.58, 0.58],
                [0.42, 0.00, 0.58, 0.58],
                [0.00, 0.24, 0.58, 0.58],
                [0.42, 0.24, 0.58, 0.58],
                [0.20, 0.08, 0.60, 0.64]
              ];
              const dims = [[2400, 1600], [4000, 3000], [1920, 1080], [1200, 1800], [1500, 1000]];
              const boxes = [
                { x: 0.12, y: 0.18, w: 0.16, h: 0.22 },
                { x: 0.45, y: 0.40, w: 0.14, h: 0.20 },
                { x: 0.72, y: 0.64, w: 0.18, h: 0.24 }
              ];
              let maxErr = 0, tested = 0;
              for (const [iw, ih] of dims) {
                for (const [tx, ty, tw, th] of tiles) {
                  const tr = T._makeTileRect(tx, ty, tw, th, iw, ih);
                  for (const b of boxes) {
                    const expX = tx + b.x * tw;
                    const expY = ty + b.y * th;
                    const expW = b.w * tw;
                    const expH = b.h * th;
                    const mapped = T._mapTileBoxToFull(b, tr);
                    const e = Math.max(
                      Math.abs(mapped.x - expX),
                      Math.abs(mapped.y - expY),
                      Math.abs(mapped.w - expW),
                      Math.abs(mapped.h - expH)
                    );
                    if (e > maxErr) maxErr = e;
                    // Also check 478-pt landmark mapping consistency
                    const lms = [
                      { x: b.x, y: b.y, z: 0 },
                      { x: b.x + b.w, y: b.y + b.h, z: 0 }
                    ];
                    const ml = T._mapTileLandmarksToFull(lms, tr);
                    const eLm = Math.max(
                      Math.abs(ml[0].x - expX),
                      Math.abs(ml[0].y - expY),
                      Math.abs((ml[1].x - ml[0].x) - expW),
                      Math.abs((ml[1].y - ml[0].y) - expH)
                    );
                    if (eLm > maxErr) maxErr = eLm;
                    tested++;
                  }
                }
              }
              return { pass: maxErr < 0.01 && tested === 75, maxErr: +maxErr.toFixed(6), tested };
            }""")
            rec("[2/6] 2x2 Tile Inverse Transform Math (75 cases, error < 1%)", r2["pass"], json.dumps(r2))

            # [3/5] End-to-End Car-Grille False-Positive Rejection + Real Centered Face Tile Detection (< 1% error)
            r3 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const W = 2400, H = 1600;
              const c = document.createElement('canvas'); c.width = W; c.height = H;
              const g = c.getContext('2d', { willReadFrequently: true });
              // Bright parking garage background (neutral gray/white)
              g.fillStyle = '#c8c8c6'; g.fillRect(0, 0, W, H);
              // White car front + symmetric black/silver diamond grille on left (x: 0.22..0.45, y: 0.40..0.74)
              g.fillStyle = '#ededeb'; g.fillRect(0, 620, 920, 560);
              g.fillStyle = '#2d2d2f'; g.fillRect(540, 680, 480, 440);
              g.strokeStyle = '#9a9a9c'; g.lineWidth = 6;
              for (let x = 560; x < 1000; x += 28) {
                g.beginPath(); g.moveTo(x, 690); g.lineTo(x + 24, 1110); g.stroke();
              }
              // Real central human portrait face (gt: cx=0.53, cy=0.50, bw=0.075, bh=0.145)
              const gtCx = 0.53, gtCy = 0.50, gtW = 0.075, gtH = 0.145;
              const fx = Math.round((gtCx - gtW/2) * W), fy = Math.round((gtCy - gtH/2) * H);
              const fw = Math.round(gtW * W), fh = Math.round(gtH * H);
              g.fillStyle = '#d49e84';
              g.beginPath(); g.ellipse(fx + fw/2, fy + fh/2, fw/2, fh/2, 0, 0, Math.PI * 2); g.fill();
              // Dark hair + eyes + rosy lips
              g.fillStyle = '#2a1d19';
              g.fillRect(fx + fw*0.24, fy + fh*0.38, fw*0.14, fh*0.06);
              g.fillRect(fx + fw*0.62, fy + fh*0.38, fw*0.14, fh*0.06);
              g.fillStyle = '#c26b6d';
              g.fillRect(fx + fw*0.36, fy + fh*0.72, fw*0.28, fh*0.07);

              const makeAnatLm = (nx, ny, nw, nh) => {
                const pts = Array.from({ length: 478 }, (_, k) => {
                  const a = (k / 478) * Math.PI * 2;
                  return { x: nx + nw * (0.5 + 0.5 * Math.cos(a)), y: ny + nh * (0.5 + 0.5 * Math.sin(a)), z: 0 };
                });
                pts[10] = { x: nx + nw*0.50, y: ny + nh*0.04, z: 0 };
                pts[152] = { x: nx + nw*0.50, y: ny + nh*0.96, z: 0 };
                pts[33] = { x: nx + nw*0.24, y: ny + nh*0.42, z: 0 };
                pts[133] = { x: nx + nw*0.38, y: ny + nh*0.42, z: 0 };
                pts[362] = { x: nx + nw*0.62, y: ny + nh*0.42, z: 0 };
                pts[263] = { x: nx + nw*0.76, y: ny + nh*0.42, z: 0 };
                pts[4] = { x: nx + nw*0.50, y: ny + nh*0.58, z: 0 };
                pts[1] = { x: nx + nw*0.50, y: ny + nh*0.60, z: 0 };
                pts[0] = { x: nx + nw*0.50, y: ny + nh*0.73, z: 0 };
                pts[17] = { x: nx + nw*0.50, y: ny + nh*0.79, z: 0 };
                pts[61] = { x: nx + nw*0.36, y: ny + nh*0.76, z: 0 };
                pts[291] = { x: nx + nw*0.64, y: ny + nh*0.76, z: 0 };
                return pts;
              };

              // Adversarial mock FaceLandmarker:
              //  - On 768px & 1440px full frame, hallucinates ONLY a huge fake face on the car grille!
              //  - On 2x2 1024px tile, finds the real warm-skin face in the canvas!
              const mockFl = {
                detect(cvEl) {
                  const w = cvEl.width, h = cvEl.height;
                  const d = cvEl.getContext('2d').getImageData(0, 0, w, h).data;
                  // Scan for warm skin region in current canvas
                  let x0 = w, y0 = h, x1 = -1, y1 = -1, cnt = 0;
                  for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                      const i = (y * w + x) * 4;
                      if (d[i] > 150 && d[i] > d[i+1] + 20 && d[i+1] > d[i+2] + 10) {
                        if (x < x0) x0 = x; if (x > x1) x1 = x;
                        if (y < y0) y0 = y; if (y > y1) y1 = y;
                        cnt++;
                      }
                    }
                  }
                  const sfw = x1 - x0 + 1, sfh = y1 - y0 + 1;
                  const faces = [];
                  // Always hallucinate fake car-grille face on full frame (where w === 768 or 1440)
                  if (w === 768 || w === 1440) {
                    faces.push(makeAnatLm(0.24, 0.42, 0.21, 0.32));
                  }
                  // Real face detected only when upscaled inside 1024px tile (sfw >= 115px and fully interior)
                  if (cnt > 80 && sfw >= 115 && x0 > 4 && x1 < w - 5 && y0 > 4 && y1 < h - 5) {
                    faces.push(makeAnatLm(x0 / w, y0 / h, sfw / w, sfh / h));
                  }
                  return { faceLandmarks: faces };
                }
              };

              const res = T._detectFacesMultiScale(mockFl, c, { allFaces: true });
              const b0 = res.boxes[0] || null;
              const errCx = b0 ? Math.abs((b0.x + b0.w * 0.5) - gtCx) : 999;
              const errCy = b0 ? Math.abs((b0.y + b0.h * 0.5) - gtCy) : 999;
              const errW = b0 ? Math.abs(b0.w - gtW) : 999;
              const errH = b0 ? Math.abs(b0.h - gtH) : 999;
              const ok = (
                res.boxes.length === 1 &&
                res.diag.rejected >= 2 &&
                res.diag.hitPass && res.diag.hitPass.startsWith('tile') &&
                errCx < 0.01 && errCy < 0.01 && errW < 0.01 && errH < 0.01
              );
              return {
                pass: ok,
                count: res.boxes.length,
                rejected: res.diag.rejected,
                hitPass: res.diag.hitPass,
                box: b0,
                err: { cx: +errCx.toFixed(5), cy: +errCy.toFixed(5), w: +errW.toFixed(5), h: +errH.toFixed(5) }
              };
            }""")
            rec("[3/6] Car-Grille False Positive Rejected & Real Centered Face Found via Tile (< 1% err)", r3["pass"], json.dumps(r3))

            # [4/6] Geometry Collapse & Non-Human Rejected; 3/4 Profile + Hair/Hand Partial Occlusion + Real/Dark/B&W/Stage Accepted
            r4 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const mkAnat = (nx, ny, nw, nh, mode='normal') => {
                const pts = Array.from({ length: 478 }, (_, k) => {
                  const a = (k / 478) * Math.PI * 2;
                  return { x: nx + nw*(0.5 + 0.5*Math.cos(a)), y: ny + nh*(0.5 + 0.5*Math.sin(a)), z: 0 };
                });
                pts[10] = { x: nx + nw*0.50, y: ny + nh*0.04, z: 0 };
                pts[152] = { x: nx + nw*0.50, y: ny + nh*0.96, z: 0 };
                if (mode === 'corrupt') {
                  pts[33] = { x: nx + nw*0.24, y: ny + nh*0.85, z: 0 };
                  pts[133] = { x: nx + nw*0.38, y: ny + nh*0.85, z: 0 };
                  pts[362] = { x: nx + nw*0.62, y: ny + nh*0.85, z: 0 };
                  pts[263] = { x: nx + nw*0.76, y: ny + nh*0.85, z: 0 };
                  pts[4] = { x: nx + nw*0.50, y: ny + nh*0.58, z: 0 };
                  pts[0] = { x: nx + nw*0.50, y: ny + nh*0.20, z: 0 };
                  pts[17] = { x: nx + nw*0.50, y: ny + nh*0.25, z: 0 };
                  pts[61] = { x: nx + nw*0.36, y: ny + nh*0.22, z: 0 };
                  pts[291] = { x: nx + nw*0.64, y: ny + nh*0.22, z: 0 };
                } else if (mode === 'profile34') {
                  // Asymmetric 3/4 left-facing profile: foreshortened eyes & mouth + protruding nose
                  pts[33] = { x: nx + nw*0.18, y: ny + nh*0.41, z: 0 };
                  pts[133] = { x: nx + nw*0.26, y: ny + nh*0.41, z: 0 };
                  pts[362] = { x: nx + nw*0.34, y: ny + nh*0.42, z: 0 };
                  pts[263] = { x: nx + nw*0.44, y: ny + nh*0.42, z: 0 };
                  pts[4] = { x: nx + nw*0.06, y: ny + nh*0.57, z: 0 }; // strong lateral nose protrusion
                  pts[0] = { x: nx + nw*0.25, y: ny + nh*0.74, z: 0 };
                  pts[17] = { x: nx + nw*0.25, y: ny + nh*0.80, z: 0 };
                  pts[61] = { x: nx + nw*0.18, y: ny + nh*0.77, z: 0 };
                  pts[291] = { x: nx + nw*0.32, y: ny + nh*0.77, z: 0 };
                } else {
                  pts[33] = { x: nx + nw*0.24, y: ny + nh*0.42, z: 0 };
                  pts[133] = { x: nx + nw*0.38, y: ny + nh*0.42, z: 0 };
                  pts[362] = { x: nx + nw*0.62, y: ny + nh*0.42, z: 0 };
                  pts[263] = { x: nx + nw*0.76, y: ny + nh*0.42, z: 0 };
                  pts[4] = { x: nx + nw*0.50, y: ny + nh*0.58, z: 0 };
                  pts[0] = { x: nx + nw*0.50, y: ny + nh*0.73, z: 0 };
                  pts[17] = { x: nx + nw*0.50, y: ny + nh*0.79, z: 0 };
                  pts[61] = { x: nx + nw*0.36, y: ny + nh*0.76, z: 0 };
                  pts[291] = { x: nx + nw*0.64, y: ny + nh*0.76, z: 0 };
                }
                return pts;
              };
              const runVal = (bgCol, faceCol, mode='normal', occludeHairPct=0) => {
                const c = document.createElement('canvas'); c.width = 200; c.height = 200;
                const g = c.getContext('2d', { willReadFrequently: true });
                g.fillStyle = bgCol; g.fillRect(0, 0, 200, 200);
                g.fillStyle = faceCol; g.fillRect(60, 50, 80, 100);
                if (occludeHairPct > 0) {
                  // Simulate jet-black hair covering right & top of face + hand near chin, leaving only ~7-9% visible skin
                  g.fillStyle = '#151517';
                  g.fillRect(60, 50, 80, 100);
                  const skinW = Math.max(8, Math.round(80 * Math.sqrt(1 - occludeHairPct)));
                  const skinH = Math.max(10, Math.round(100 * Math.sqrt(1 - occludeHairPct)));
                  g.fillStyle = faceCol;
                  g.fillRect(76, 76, skinW, skinH);
                }
                const lm = mkAnat(0.30, 0.25, 0.40, 0.50, mode);
                const box = { x: 0.30, y: 0.25, w: 0.40, h: 0.50, area: 0.20 };
                return T._validateDetectedFace(lm, box, g, 200, 200);
              };
              const vCorruptGeom = runVal('#6080a0', '#d4a088', 'corrupt');         // Inverted eyes/mouth -> REJECT
              const vGrayCar = runVal('#4080c0', '#888888', 'normal');              // Neutral gray car -> REJECT
              const vGreenBush = runVal('#80a0c0', '#388e3c', 'normal');            // Green foliage -> REJECT
              const vRealSkin = runVal('#405060', '#c89278', 'normal');             // Normal human skin -> ACCEPT
              const vDarkSkin = runVal('#203040', '#54382c', 'normal');             // Deep shadowed skin -> ACCEPT
              const vBwMono = runVal('#303030', '#969696', 'normal');               // True B&W monochrome -> ACCEPT
              const vStageLit = runVal('#0a0812', '#c838a8', 'normal');             // Dark concert stage-lit -> ACCEPT
              const vProfile34Occl = runVal('#b8b8b6', '#d8b4a4', 'profile34', 0.90); // 3/4 profile + 90% hair/hand occlusion (~7-10% visible pale cool skin) -> ACCEPT!

              const ok = (
                !vCorruptGeom.ok && vCorruptGeom.stage === 'geometry' &&
                !vGrayCar.ok && vGrayCar.stage === 'skin' &&
                !vGreenBush.ok && vGreenBush.stage === 'skin' &&
                vRealSkin.ok && vDarkSkin.ok && vBwMono.ok && vStageLit.ok &&
                (vProfile34Occl.ok || vProfile34Occl.softOk) && vProfile34Occl.skin?.ok === true
              );
              return { pass: ok, vCorruptGeom, vGrayCar, vGreenBush, vRealSkin, vDarkSkin, vBwMono, vStageLit, vProfile34Occl };
            }""")
            rec("[4/6] Inverted/Gray/Green Rejected; 3/4 Hair-Occluded Profile & Real/Dark/B&W/Stage Accepted", r4["pass"], json.dumps(r4))

            # [5/6] End-to-End 3/4 Hair/Hand-Occluded Medium-Shot Face & Sole-Candidate Preservation (never drops valid skin candidate to empty)
            r5 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const W = 2400, H = 1600;
              const c = document.createElement('canvas'); c.width = W; c.height = H;
              const g = c.getContext('2d', { willReadFrequently: true });
              g.fillStyle = '#c4c4c2'; g.fillRect(0, 0, W, H);
              // Left car grille (achromatic)
              g.fillStyle = '#eaeae8'; g.fillRect(40, 620, 880, 560);
              g.fillStyle = '#252527'; g.fillRect(520, 680, 460, 440);
              // Central 3/4 profile face mostly covered by long dark hair + finger near chin (~10% visible pale skin)
              const gtCx = 0.52, gtCy = 0.50, gtW = 0.08, gtH = 0.16;
              const fx = Math.round((gtCx - gtW/2)*W), fy = Math.round((gtCy - gtH/2)*H);
              const fw = Math.round(gtW*W), fh = Math.round(gtH*H);
              g.fillStyle = '#1e1614'; g.fillRect(fx, fy, fw, fh); // dark hair around face
              g.fillStyle = '#ddb6a5'; g.fillRect(fx + Math.round(fw*0.20), fy + Math.round(fh*0.30), Math.round(fw*0.38), Math.round(fh*0.42)); // narrow exposed 3/4 cheek/eye/nose

              const mkProfile34 = (nx, ny, nw, nh) => {
                const pts = Array.from({ length: 478 }, (_, k) => {
                  const a = (k / 478) * Math.PI * 2;
                  return { x: nx + nw*(0.5 + 0.5*Math.cos(a)), y: ny + nh*(0.5 + 0.5*Math.sin(a)), z: 0 };
                });
                pts[10] = { x: nx + nw*0.48, y: ny + nh*0.04, z: 0 };
                pts[152] = { x: nx + nw*0.46, y: ny + nh*0.96, z: 0 };
                pts[33] = { x: nx + nw*0.18, y: ny + nh*0.42, z: 0 };
                pts[133] = { x: nx + nw*0.25, y: ny + nh*0.42, z: 0 };
                pts[362] = { x: nx + nw*0.34, y: ny + nh*0.43, z: 0 };
                pts[263] = { x: nx + nw*0.43, y: ny + nh*0.43, z: 0 };
                pts[4] = { x: nx + nw*0.06, y: ny + nh*0.58, z: 0 };
                pts[0] = { x: nx + nw*0.24, y: ny + nh*0.75, z: 0 };
                pts[17] = { x: nx + nw*0.24, y: ny + nh*0.80, z: 0 };
                pts[61] = { x: nx + nw*0.17, y: ny + nh*0.77, z: 0 };
                pts[291] = { x: nx + nw*0.30, y: ny + nh*0.77, z: 0 };
                return pts;
              };
              const mockFl = {
                detect(cvEl) {
                  if (cvEl.width === 768) {
                    // Return BOTH the car grille and the 3/4 hair-occluded face
                    return {
                      faceLandmarks: [
                        mkProfile34(0.24, 0.42, 0.20, 0.30), // car grille -> must be rejected
                        mkProfile34(gtCx - gtW/2, gtCy - gtH/2, gtW, gtH) // real 3/4 face -> must survive!
                      ]
                    };
                  }
                  return { faceLandmarks: [] };
                }
              };
              const res = T._detectFacesMultiScale(mockFl, c, { allFaces: true });
              const b0 = res.boxes[0] || null;
              const errCx = b0 ? Math.abs((b0.x + b0.w*0.5) - gtCx) : 999;
              const errCy = b0 ? Math.abs((b0.y + b0.h*0.5) - gtCy) : 999;
              return {
                pass: res.boxes.length === 1 && res.diag.rejected >= 1 && errCx < 0.01 && errCy < 0.01,
                count: res.boxes.length,
                rejected: res.diag.rejected,
                errCx: +errCx.toFixed(5),
                errCy: +errCy.toFixed(5)
              };
            }""")
            rec("[5/6] 3/4 Profile + Hair/Hand Partial Occlusion Detected & Car Grille Rejected (< 1% err)", r5["pass"], json.dumps(r5))
            ctx.close()

            # [5/5] Mobile 390x844 boot + build sync + 0 JS/console errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            mpage.on("pageerror", lambda e: js_err.append(f"mobile: {e}"))
            mpage.on("console", lambda m: con_err.append(f"mobile: {m.text}") if m.type == "error" else None)
            mpage.goto(url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_function("() => !!window.__AW_TEST__?._validateDetectedFace", timeout=20000)
            mpage.wait_for_timeout(200)
            mob = mpage.evaluate("""() => ({
              build: window.__AW_BUILD__,
              mismatch: window.__AW_TEST__._awHasScriptMismatch(),
              hasMap: typeof window.__AW_TEST__._mapTileBoxToFull === 'function'
            })""")
            mctx.close()
            browser.close()

            exp_build = json.loads((APP_DIR / "version.json").read_text(encoding="utf-8")).get("build")
            real_con = [e for e in con_err if "favicon" not in e.lower()]
            rec(
                f"[6/6] Mobile 390x844 Build Sync ({exp_build}) & 0 JS/Console Errors",
                bool(mob["build"] == exp_build and not mob["mismatch"] and mob["hasMap"] and not js_err and not real_con),
                json.dumps({"mob": mob, "expected": exp_build, "jsErr": js_err, "conErr": real_con}),
            )
    finally:
        srv.shutdown()

    print(f"\nSUMMARY: {passed} PASS / {failed} FAIL", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
