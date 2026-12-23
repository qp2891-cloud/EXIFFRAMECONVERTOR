#!/usr/bin/env python3
"""Regression suite for:
  1. Reference Color Match Neutral & Extremes Chroma Roll-off (L < 0.20, L > 0.88, white/gray/black neutral protection)
  2. 6-Region Precision Color Match (CM.regions.on) global LUT chroma cap (<= 35%) & anti-double-coating + Deep Black Anchor
  3. Primary Person ([1]) Priority Ranking (center proximity + face size + landmark confidence/completeness)
  4. AI Style Presets De-Haze / Anti-Milky Retuning (Black Lift = 0 on all base presets; >= 50% fade reduction on film/cinematic)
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

    print("=== Aperture World Color Match Clarity, Primary Face & AI Style Suite ===", flush=True)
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
            page.wait_for_function("() => !!window.__AW_TEST__?.applyTonePassToCtx && !!window.__AW_TEST__?._scorePrimaryFace", timeout=20000)
            page.wait_for_timeout(250)

            # [1/6] Color Match 85% Neutral & Extremes Chroma Roll-off (white car / gray wall / black jacket / pure black)
            r1 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const CM_ENG = window.AWEngine.ColorMatch;
              const zeroLayer = {exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0};
              const W = 160, H = 120;
              // Realistic color portrait scene containing neutral white car, gray wall, black jacket, pure black, + colored subject
              const mkSrc = () => {
                const c = document.createElement('canvas'); c.width = W; c.height = H;
                const g = c.getContext('2d', {willReadFrequently:true});
                // Mid-gray concrete wall background (128,128,128)
                g.fillStyle = 'rgb(128,128,128)'; g.fillRect(0, 0, W, H);
                // Bright white car panel (240,240,240) + off-white (224,224,224)
                g.fillStyle = 'rgb(240,240,240)'; g.fillRect(0, 0, 44, 48);
                g.fillStyle = 'rgb(224,224,224)'; g.fillRect(44, 0, 36, 48);
                // Dark black jacket (18,18,18) + pure black anchor (0,0,0)
                g.fillStyle = 'rgb(18,18,18)'; g.fillRect(0, 72, 48, 48);
                g.fillStyle = 'rgb(0,0,0)'; g.fillRect(0, 108, 12, 12);
                // Colored foreground elements (warm skin, blue denim, green foliage) so source is a real color photo
                g.fillStyle = 'rgb(206,164,142)'; g.fillRect(88, 20, 44, 48);
                g.fillStyle = 'rgb(52,98,176)'; g.fillRect(88, 68, 44, 44);
                g.fillStyle = 'rgb(58,142,74)'; g.fillRect(132, 0, 28, 120);
                return c;
              };
              // Strongly tinted warm-amber / teal-magenta reference image (would cellophane-coat neutrals without roll-off!)
              const mkRef = () => {
                const c = document.createElement('canvas'); c.width = W; c.height = H;
                const g = c.getContext('2d', {willReadFrequently:true});
                g.fillStyle = 'rgb(218,126,56)'; g.fillRect(0, 0, W, H);
                g.fillStyle = 'rgb(232,172,148)'; g.fillRect(80, 18, 46, 52);
                g.fillStyle = 'rgb(182,74,116)'; g.fillRect(80, 70, 46, 46);
                g.fillStyle = 'rgb(196,142,42)'; g.fillRect(128, 0, 32, 120);
                return c;
              };
              const srcCv = mkSrc();
              const refCv = mkRef();
              const srcSt = T.analyzeImageColorStats(srcCv);
              const refSt = T.analyzeImageColorStats(refCv);
              const lutGlobal = T.buildColorMatchLut(srcSt, refSt, 75, 85, 60, 'strongWarmRef', { fast: false, regionalActive: false });

              const outCv = document.createElement('canvas'); outCv.width = W; outCv.height = H;
              const octx = outCv.getContext('2d', {willReadFrequently:true});
              octx.drawImage(srcCv, 0, 0);
              T.applyTonePassToCtx(octx, W, H, zeroLayer, lutGlobal, 'none', 0.85);

              const inD = srcCv.getContext('2d', {willReadFrequently:true}).getImageData(0, 0, W, H).data;
              const outD = octx.getImageData(0, 0, W, H).data;
              const sampleDeltaC = (x, y) => {
                const i = (y * W + x) * 4;
                const o0 = CM_ENG.rgbToOklab(inD[i]/255, inD[i+1]/255, inD[i+2]/255);
                const o1 = CM_ENG.rgbToOklab(outD[i]/255, outD[i+1]/255, outD[i+2]/255);
                return {
                  inRgb: [inD[i], inD[i+1], inD[i+2]],
                  outRgb: [outD[i], outD[i+1], outD[i+2]],
                  inL: +o0[0].toFixed(3),
                  dC: +Math.hypot(o1[1] - o0[1], o1[2] - o0[2]).toFixed(4),
                  outC: +Math.hypot(o1[1], o1[2]).toFixed(4)
                };
              };
              const pureBlk = sampleDeltaC(4, 114);
              const darkCloth = sampleDeltaC(20, 88);
              const midGray = sampleDeltaC(62, 74);
              const offWhite = sampleDeltaC(60, 20);
              const whiteCar = sampleDeltaC(20, 20);
              const blueDenim = sampleDeltaC(108, 88);
              const greenLeaf = sampleDeltaC(146, 60);

              const blkExact = pureBlk.outRgb[0] === 0 && pureBlk.outRgb[1] === 0 && pureBlk.outRgb[2] === 0;
              const ok = (
                blkExact &&
                lutGlobal._neutralRollOff === true &&
                darkCloth.dC <= 0.012 &&
                whiteCar.dC <= 0.010 &&
                offWhite.dC <= 0.012 &&
                midGray.dC <= 0.020 &&
                Math.max(blueDenim.dC, greenLeaf.dC) >= midGray.dC * 2.5
              );
              return { pass: ok, blkExact, pureBlk, darkCloth, midGray, offWhite, whiteCar, blueDenim, greenLeaf };
            }""")
            rec("[1/7] Color Match 85% Neutral & Extremes Chroma Roll-off (White/Gray/Black + Black=0)", r1["pass"], json.dumps(r1))

            # [2/6] 6-Region Precision Color Match (CM.regions.on=true) caps global LUT (dA,dB) <= 35% + live checkbox rebuild + anti-double-coating
            r2 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const CM_ENG = window.AWEngine.ColorMatch;
              const zeroLayer = {exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0};
              const W = 120, H = 120;
              const mkPortrait = (bgRgb, skinRgb, clothRgb) => {
                const c = document.createElement('canvas'); c.width = W; c.height = H;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(W, H);
                const d = id.data;
                const bg = new Float32Array(W*H), skin = new Float32Array(W*H), hair = new Float32Array(W*H), clothes = new Float32Array(W*H);
                for (let y = 0; y < H; y++) {
                  for (let x = 0; x < W; x++) {
                    const idx = y*W+x, p = idx*4;
                    let rgb = bgRgb;
                    if (x < 6 && y < 6) { rgb = [0, 0, 0]; bg[idx] = 1; }
                    else if (x >= 36 && x < 84 && y >= 22 && y < 68) { rgb = skinRgb; skin[idx] = 1; }
                    else if (x >= 28 && x < 92 && y >= 72 && y < 114) { rgb = clothRgb; clothes[idx] = 1; }
                    else { bg[idx] = 1; }
                    d[p] = rgb[0]; d[p+1] = rgb[1]; d[p+2] = rgb[2]; d[p+3] = 255;
                  }
                }
                g.putImageData(id, 0, 0);
                return { canvas: c, mc: { w: W, h: H, bg, skin, hair, clothes } };
              };
              const src = mkPortrait([76, 132, 168], [206, 164, 142], [164, 82, 74]);
              const ref = mkPortrait([186, 118, 62], [224, 174, 162], [58, 128, 162]);
              const sSt = T.analyzeImageColorStats(src.canvas, {x:0.3,y:0.18,w:0.4,h:0.38}, null, src.mc);
              const rSt = T.analyzeImageColorStats(ref.canvas, {x:0.3,y:0.18,w:0.4,h:0.38}, null, ref.mc);

              const lutOff = T.buildColorMatchLut(sSt, rSt, 75, 85, 60, 'regTest', { fast: false, regionalActive: false });
              const lutOn  = T.buildColorMatchLut(sSt, rSt, 75, 85, 60, 'regTest', { fast: false, regionalActive: true });

              // Measure global LUT chromatic shift ratio on colored test swatches (regionalActive=true vs false)
              const probes = [
                [76/255, 132/255, 168/255],
                [206/255, 164/255, 142/255],
                [164/255, 82/255, 74/255],
                [95/255, 150/255, 90/255]
              ];
              let sumOff = 0, sumOn = 0;
              for (const rgb of probes) {
                const oIn = CM_ENG.rgbToOklab(...rgb);
                const oOff = CM_ENG.rgbToOklab(...CM_ENG.sampleCubeLutTetra(lutOff, ...rgb));
                const oOn  = CM_ENG.rgbToOklab(...CM_ENG.sampleCubeLutTetra(lutOn, ...rgb));
                sumOff += Math.hypot(oOff[1] - oIn[1], oOff[2] - oIn[2]);
                sumOn  += Math.hypot(oOn[1] - oIn[1], oOn[2] - oIn[2]);
              }
              const chromaRatio = sumOn / Math.max(1e-6, sumOff);

              // Also check live DOM checkbox (#cmRegOnChk) toggle rebuilds S.lut cleanly
              T.CM.ref = { name: 'regTest', thumb: '', stats: rSt, regionStats: null, swatches: rSt.swatches };
              T.CM.refs = [T.CM.ref]; T.CM.refIdx = 0;
              T.CM.srcStats = sSt; T.CM.srcId = T.photo()?.id || null;
              T.CM.active = true;
              T.CM.regions.on = false;
              T.S.lut = lutOff;
              T.S.quickMode = false; T.S.tab = 'grade'; T.S.gradeSub = 'tone';
              T.panelUI();
              await new Promise(r => setTimeout(r, 60));
              const chk = document.getElementById('cmRegOnChk');
              let domCapOff = T.S.lut._globalChromaCap;
              let domCapOn = null;
              if (chk) {
                chk.checked = true;
                chk.dispatchEvent(new Event('change', { bubbles: true }));
                await new Promise(r => setTimeout(r, 60));
                domCapOn = T.S.lut._globalChromaCap;
              }

              // Also verify regional fallback neutral protection (gray BG + black anchor under regional pass)
              const cReg = document.createElement('canvas'); cReg.width = W; cReg.height = H;
              const gReg = cReg.getContext('2d', {willReadFrequently:true});
              gReg.fillStyle = 'rgb(128,128,128)'; gReg.fillRect(0, 0, W, H);
              gReg.fillStyle = 'rgb(0,0,0)'; gReg.fillRect(0, 0, 8, 8);
              gReg.fillStyle = 'rgb(240,240,240)'; gReg.fillRect(10, 0, 20, 20);
              const zeroLut = T.buildColorMatchLut(sSt, sSt, 0, 0, 0, 'id', { fast: false });
              T.applyTonePassToCtx(gReg, W, H, zeroLayer, zeroLut, 'none', 1.0, {
                regional: {
                  regions: { on: true, skin: 85, clothes: 85, bg: 90, hair: 65, lips: 70, eyes: 35 },
                  srcR: { bg: { L: 0.6, a: 0, b: 0 } },
                  refR: { bg: { L: 0.6, a: 0.14, b: 0.14 } },
                  lm: null,
                  mc: src.mc
                }
              });
              const dReg = gReg.getImageData(0, 0, W, H).data;
              const regBlk = [dReg[(2*W+2)*4], dReg[(2*W+2)*4+1], dReg[(2*W+2)*4+2]];
              const regWht = CM_ENG.rgbToOklab(dReg[(10*W+18)*4]/255, dReg[(10*W+18)*4+1]/255, dReg[(10*W+18)*4+2]/255);
              const regGray = CM_ENG.rgbToOklab(dReg[(10*W+100)*4]/255, dReg[(10*W+100)*4+1]/255, dReg[(10*W+100)*4+2]/255);
              const regWhtC = Math.hypot(regWht[1], regWht[2]);
              const regGrayC = Math.hypot(regGray[1], regGray[2]);

              const ok = (
                lutOff._regionalActive === false &&
                lutOn._regionalActive === true &&
                lutOn._globalChromaCap <= 0.35 &&
                chromaRatio <= 0.35 &&
                domCapOff === 1 &&
                domCapOn !== null && domCapOn <= 0.35 &&
                regBlk[0] === 0 && regBlk[1] === 0 && regBlk[2] === 0 &&
                regWhtC <= 0.005 &&
                regGrayC <= 0.015
              );
              return {
                pass: ok,
                capOff: lutOff._globalChromaCap,
                capOn: lutOn._globalChromaCap,
                chromaRatio: +chromaRatio.toFixed(4),
                domCapOff, domCapOn,
                regBlk, regWhtC: +regWhtC.toFixed(4), regGrayC: +regGrayC.toFixed(4)
              };
            }""")
            rec("[2/7] 6-Region ON Global LUT Cap (<=35%), Live Toggle Rebuild & Regional Neutral Guard", r2["pass"], json.dumps(r2))

            # [3/6] Primary Person ([1]) Priority Ranking (center + size + landmark completeness beats edge/clipped larger face)
            r3 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const mkLm = (x, y, w, h, clipLeft=false, count=478, vis=0.98) => {
                const clamp01 = v => Math.max(0, Math.min(1, v));
                const mkPt = (u, v) => {
                  let px = x + u * w, py = y + v * h;
                  if (clipLeft && u < 0.45) px = 0.0;
                  return { x: clamp01(px), y: clamp01(py), z: 0, presence: vis };
                };
                const arr = [];
                for (let i = 0; i < count; i++) {
                  const u = (i % 22) / 21, v = Math.floor(i / 22) / Math.max(1, Math.floor(count / 22));
                  arr.push(mkPt(u, v));
                }
                if (count >= 468) {
                  arr[10] = mkPt(0.50, 0.04); arr[152] = mkPt(0.50, 0.96);
                  arr[33] = mkPt(0.24, 0.42); arr[133] = mkPt(0.38, 0.42);
                  arr[362] = mkPt(0.62, 0.42); arr[263] = mkPt(0.76, 0.42);
                  arr[4] = mkPt(0.50, 0.58); arr[1] = mkPt(0.50, 0.60);
                  arr[0] = mkPt(0.50, 0.73); arr[17] = mkPt(0.50, 0.79);
                  arr[61] = mkPt(0.36, 0.76); arr[291] = mkPt(0.64, 0.76);
                }
                return arr;
              };
              // Face A: Slightly larger edge / half-clipped bystander at left edge (x=0.0, w=0.19, h=0.24, area=0.0456)
              const lmEdgeClipped = mkLm(0.0, 0.32, 0.19, 0.24, true, 478, 0.72);
              // Face B: Central primary subject (cx=0.50, cy=0.41, w=0.14, h=0.18, area=0.0252)
              const lmCenterMain = mkLm(0.43, 0.32, 0.14, 0.18, false, 478, 0.99);
              // Face C: Larger unclipped far-right bystander (x=0.78, w=0.20, h=0.24, area=0.0480)
              const lmRightEdge = mkLm(0.78, 0.34, 0.20, 0.24, false, 478, 0.95);
              // Face D: Tiny distant background face at dead center (w=0.025, h=0.032)
              const lmTinyCenter = mkLm(0.4875, 0.404, 0.025, 0.032, false, 478, 0.95);
              // Face E: Clear near-center foreground portrait (cx=0.38, cy=0.40, w=0.24, h=0.30)
              const lmBigFg = mkLm(0.26, 0.25, 0.24, 0.30, false, 478, 0.99);

              const scoreEdgeClip = T._scorePrimaryFace({x:0.0, y:0.32, w:0.19, h:0.24, area:0.19*0.24}, lmEdgeClipped, 1);
              const scoreCenter   = T._scorePrimaryFace({x:0.43, y:0.32, w:0.14, h:0.18, area:0.14*0.18}, lmCenterMain, 1);
              const scoreRight    = T._scorePrimaryFace({x:0.78, y:0.34, w:0.20, h:0.24, area:0.20*0.24}, lmRightEdge, 1);
              const scoreTiny     = T._scorePrimaryFace({x:0.4875, y:0.404, w:0.025, h:0.032, area:0.025*0.032}, lmTinyCenter, 1);
              const scoreBigFg    = T._scorePrimaryFace({x:0.26, y:0.25, w:0.24, h:0.30, area:0.24*0.30}, lmBigFg, 1);

              // End-to-end check on _detectFacesMultiScale & analyzeFaceWithMediaPipe with mock FaceLandmarker
              const mockImg = document.createElement('canvas'); mockImg.width = 640; mockImg.height = 480;
              const mg = mockImg.getContext('2d'); mg.fillStyle = '#405060'; mg.fillRect(0, 0, 640, 480);
              mg.fillStyle = '#d4a288';
              mg.fillRect(0, 154, 122, 115);      // Face A skin
              mg.fillRect(275, 154, 90, 86);      // Face B skin
              mg.fillRect(499, 163, 128, 115);    // Face C skin
              const mockFl = {
                detect: () => ({
                  faceLandmarks: [lmEdgeClipped, lmRightEdge, lmCenterMain],
                  faceBlendshapes: []
                })
              };
              const msRes = T._detectFacesMultiScale(mockFl, mockImg, { allFaces: true });
              const mpRes = T.analyzeFaceWithMediaPipe(mockFl, mockImg, 0.55, 640);
              const msFirstCx = msRes.boxes[0] ? +(msRes.boxes[0].x + msRes.boxes[0].w * 0.5).toFixed(3) : -1;
              const mpFirstCx = mpRes.boxes[0] ? +(mpRes.boxes[0].x + mpRes.boxes[0].w * 0.5).toFixed(3) : -1;

              const ok = (
                scoreCenter > scoreEdgeClip * 1.8 &&
                scoreCenter > scoreRight * 1.25 &&
                scoreBigFg > scoreTiny * 1.8 &&
                msRes.boxes.length === 3 &&
                Math.abs(msFirstCx - 0.50) < 0.05 &&
                mpRes.boxes.length === 3 &&
                Math.abs(mpFirstCx - 0.50) < 0.05
              );
              return {
                pass: ok,
                scores: {
                  center: +scoreCenter.toFixed(4),
                  edgeClipped: +scoreEdgeClip.toFixed(4),
                  rightLarger: +scoreRight.toFixed(4),
                  bigFg: +scoreBigFg.toFixed(4),
                  tinyCenter: +scoreTiny.toFixed(4)
                },
                msFirstCx, mpFirstCx
              };
            }""")
            rec("[3/7] Primary Person ([1]) Priority Ranking (Center/Complete beats Larger Edge/Clipped)", r3["pass"], json.dumps(r3))

            # [4/6] Base AI Style Presets (auto/warm/cool/portrait/vivid/mono): Zero Black Lift + Crisp S-curve Contrast & Clarity
            r4 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const baseLayer = () => ({exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0});
              const baseIds = ['auto', 'warm', 'cool', 'portrait', 'vivid', 'mono'];
              const stripCheck = (layer, preset='none', lutAmt=0) => {
                const c = document.createElement('canvas'); c.width = 4; c.height = 1;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(4, 1);
                [[0,0,0],[10,10,10],[128,128,128],[242,242,242]].forEach(([r,gr,b], k) => {
                  id.data[k*4]=r; id.data[k*4+1]=gr; id.data[k*4+2]=b; id.data[k*4+3]=255;
                });
                g.putImageData(id, 0, 0);
                T.applyTonePassToCtx(g, 4, 1, layer, null, preset, lutAmt);
                const out = g.getImageData(0, 0, 4, 1).data;
                return { blk: [out[0], out[1], out[2]], nearBlk: [out[4], out[5], out[6]] };
              };

              const results = {};
              let allOk = true;
              for (const id of baseIds) {
                const def = T.AI_STYLE_DEFS.find(x => x.id === id);
                const d = def?.delta || {};
                const rendered = stripCheck({ ...baseLayer(), ...d }, def?.lut || 'none', (def?.lutAmt || 0) / 100);
                const blkLift = Math.max(...rendered.blk);
                const ok = !!def && (d.black || 0) <= 0 && (d.con || 0) >= 8 && (d.clarity || 0) >= 8 && blkLift === 0 && Math.max(...rendered.nearBlk) <= 14;
                if (!ok) allOk = false;
                results[id] = { ok, blackParam: d.black || 0, con: d.con || 0, clarity: d.clarity || 0, blkLift, nearBlk: rendered.nearBlk };
              }
              // Also verify real applyAiStylePreset('auto') & ('warm') on a high-DR photo keeps black lift = 0 and con >= 0
              const hiDrCv = document.createElement('canvas'); hiDrCv.width = 160; hiDrCv.height = 120;
              const hg = hiDrCv.getContext('2d');
              const grd = hg.createLinearGradient(0, 0, 160, 0);
              grd.addColorStop(0, '#000000'); grd.addColorStop(0.5, '#7c7874'); grd.addColorStop(1, '#ffffff');
              hg.fillStyle = grd; hg.fillRect(0, 0, 160, 120);
              const blob = await new Promise(res => hiDrCv.toBlob(res, 'image/png'));
              const file = new File([blob], 'hidr_test.png', { type: 'image/png' });
              const dt = new DataTransfer(); dt.items.add(file);
              const inp = document.getElementById('photos');
              inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
              await new Promise(r => setTimeout(r, 350));

              const applied = {};
              for (const id of ['auto', 'warm', 'cool', 'mono']) {
                await T.applyAiStylePreset(id);
                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                const stOut = stripCheck({ ...T.S.g }, T.S.g.lutPreset || 'none', (T.S.g.lutAmt || 0) / 100);
                const blkLift = Math.max(...stOut.blk);
                const aOk = (T.S.g.black || 0) <= 0 && (T.S.g.con || 0) > 0 && blkLift === 0;
                if (!aOk) allOk = false;
                applied[id] = { ok: aOk, black: T.S.g.black, con: T.S.g.con, shad: T.S.g.shad, clarity: T.S.g.clarity, blkLift };
              }
              return { pass: allOk, defs: results, applied };
            }""")
            rec("[4/7] Base AI Style Presets: Zero Black Lift + Crisp Contrast/Clarity", r4["pass"], json.dumps(r4))

            # [5/6] Film & Cinematic Presets: Milky Gray Fade Reduced >= 50% vs Legacy
            r5 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const baseLayer = () => ({exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0});
              const runPx = (rgb, layer, preset='none', lutAmt=0) => {
                const c = document.createElement('canvas'); c.width = 1; c.height = 1;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(1, 1);
                id.data[0]=rgb[0]; id.data[1]=rgb[1]; id.data[2]=rgb[2]; id.data[3]=255;
                g.putImageData(id, 0, 0);
                T.applyTonePassToCtx(g, 1, 1, layer, null, preset, lutAmt);
                const d = g.getImageData(0, 0, 1, 1).data;
                return [d[0], d[1], d[2]];
              };
              const film = T.AI_STYLE_DEFS.find(x => x.id === 'film');
              const cine = T.AI_STYLE_DEFS.find(x => x.id === 'cinematic');
              // Legacy film (black=+14, con=+6, shad=+10, warm 42%) vs new film (black=+5, con=+12, shad=+4, warm 34%)
              const legacyFilmPureBlk = runPx([0,0,0], { ...baseLayer(), black: 14 }, 'none', 0);
              const newFilmPureBlk = runPx([0,0,0], { ...baseLayer(), black: film.delta.black }, 'none', 0);
              const legacyFilmShad = runPx([12,12,12], { ...baseLayer(), black: 14, con: 6, shad: 10 }, 'warm', 0.42);
              const newFilmShad = runPx([12,12,12], { ...baseLayer(), ...film.delta }, film.lut, film.lutAmt / 100);
              const cineBlk = runPx([0,0,0], { ...baseLayer(), ...cine.delta }, cine.lut, cine.lutAmt / 100);
              const cineNearBlk = runPx([12,12,12], { ...baseLayer(), ...cine.delta }, cine.lut, cine.lutAmt / 100);

              const filmParamDrop = 1 - (film.delta.black / 14);
              const filmBlkFadeDrop = 1 - (Math.max(...newFilmPureBlk) / Math.max(1, Math.max(...legacyFilmPureBlk)));
              const legacyShadLift = Math.max(0, (legacyFilmShad[0]+legacyFilmShad[1]+legacyFilmShad[2])/3 - 12);
              const newShadLift = Math.max(0, (newFilmShad[0]+newFilmShad[1]+newFilmShad[2])/3 - 12);
              const filmShadFadeDrop = 1 - (newShadLift / Math.max(1, legacyShadLift));
              const ok = (
                film.delta.black <= 7 &&
                filmParamDrop >= 0.50 &&
                filmBlkFadeDrop >= 0.50 &&
                filmShadFadeDrop >= 0.50 &&
                film.delta.con >= 10 &&
                (film.delta.clarity || 0) >= 6 &&
                cine.delta.black <= -8 &&
                cine.delta.shad <= 4 &&
                cine.lutAmt <= 40 &&
                Math.max(...cineBlk) === 0 &&
                Math.max(...cineNearBlk) <= 10
              );
              return {
                pass: ok,
                filmDelta: film.delta,
                cineDelta: cine.delta,
                cineLutAmt: cine.lutAmt,
                legacyFilmPureBlk,
                newFilmPureBlk,
                legacyFilmShad,
                newFilmShad,
                filmParamDropPct: +(filmParamDrop * 100).toFixed(1),
                filmBlkFadeDropPct: +(filmBlkFadeDrop * 100).toFixed(1),
                filmShadFadeDropPct: +(filmShadFadeDrop * 100).toFixed(1),
                cineBlk,
                cineNearBlk
              };
            }""")
            rec("[5/7] Film & Cinematic Fade Reduced >= 50% (Crisp Blacks, No Milky Veil)", r5["pass"], json.dumps(r5))

            # [6/7] Tone Curve UI: Inline Panel Curve + Bottom-Right Docked HUD (Zero Center/Face Occlusion) + Header Drag & Re-Dock
            page.evaluate("""() => {
              const T = window.__AW_TEST__;
              T.clearAiStylePreset(true);
              T.S.quickMode = true;
              T.panelUI();
            }""")
            page.wait_for_timeout(200)
            inline_info = page.evaluate("""() => {
              const cv = document.getElementById('curveInlineCanvas');
              const pr = document.getElementById('preview');
              if (!cv || !pr) return { ok: false };
              cv.scrollIntoView({ block: 'center' });
              const cr = cv.getBoundingClientRect();
              const prR = pr.getBoundingClientRect();
              const overlapPreview = !(cr.right <= prR.left || cr.left >= prR.right || cr.bottom <= prR.top || cr.top >= prR.bottom);
              return { ok: cr.width > 120 && cr.height > 100 && !overlapPreview, cr, prR, overlapPreview };
            }""")
            # Sample preview luma before inline curve drag
            def sample_preview_luma():
                return page.evaluate("""() => {
                  const pr = document.getElementById('preview');
                  const c = document.createElement('canvas'); c.width = 120; c.height = 90;
                  const g = c.getContext('2d'); g.drawImage(pr, 0, 0, 120, 90);
                  const d = g.getImageData(0, 0, 120, 90).data;
                  let s = 0; for (let i = 0; i < d.length; i += 4) s += 0.299*d[i]+0.587*d[i+1]+0.114*d[i+2];
                  return s / (120 * 90);
                }""")
            luma0 = sample_preview_luma()
            ibox = page.locator("#curveInlineCanvas").bounding_box()
            icx = ibox["x"] + ibox["width"] * 0.5
            icy = ibox["y"] + ibox["height"] * 0.5
            page.mouse.move(icx, icy)
            page.mouse.down()
            page.mouse.move(icx, ibox["y"] + ibox["height"] * 0.20, steps=5)
            page.mouse.up()
            page.wait_for_timeout(220)
            luma_inline = sample_preview_luma()
            hud_still_hidden = not page.locator("#curveHud").is_visible()
            page.locator('#curvePanel [data-act="curveResetAll"]').click()
            page.wait_for_timeout(200)

            # Open docked #curveHud & verify bottom-right dock (clear of preview center/face!)
            page.locator('#curvePanel [data-act="curveOverlayToggle"]').click()
            page.wait_for_timeout(200)
            dock_info = page.evaluate("""() => {
              const hud = document.getElementById('curveHud');
              const st = document.getElementById('stage');
              const pr = document.getElementById('preview');
              const hr = hud.getBoundingClientRect();
              const sr = st.getBoundingClientRect();
              const prR = pr.getBoundingClientRect();
              const faceCx = prR.left + prR.width * 0.5;
              const faceCy = prR.top + prR.height * 0.45;
              const centerCoversFace = (hr.left <= faceCx && faceCx <= hr.right && hr.top <= faceCy && faceCy <= hr.bottom);
              const rightGap = Math.round(sr.right - hr.right);
              const bottomGap = Math.round(sr.bottom - hr.bottom);
              return {
                vis: !hud.hidden && hr.width > 160,
                centerCoversFace,
                rightGap,
                bottomGap,
                hr: { l: Math.round(hr.left), t: Math.round(hr.top), r: Math.round(hr.right), b: Math.round(hr.bottom), w: Math.round(hr.width), h: Math.round(hr.height) }
              };
            }""")
            # Drag .curveHudBar header to move HUD across stage, then double-click to re-dock
            bar_box = page.locator("#curveHud .curveHudBar").bounding_box()
            # Grab the empty/grip area near left-center of header bar (away from buttons)
            grip_x = bar_box["x"] + 8
            grip_y = bar_box["y"] + bar_box["height"] * 0.5
            page.mouse.move(grip_x, grip_y)
            page.mouse.down()
            page.mouse.move(grip_x - 180, grip_y - 140, steps=6)
            page.mouse.up()
            page.wait_for_timeout(150)
            dragged_hr = page.evaluate("""() => {
              const hr = document.getElementById('curveHud').getBoundingClientRect();
              const sr = document.getElementById('stage').getBoundingClientRect();
              return {
                l: Math.round(hr.left), t: Math.round(hr.top),
                inStage: hr.left >= sr.left - 2 && hr.top >= sr.top - 2 && hr.right <= sr.right + 2 && hr.bottom <= sr.bottom + 2
              };
            }""")
            # Double-click header grip to snap back to bottom-right dock
            bar_box2 = page.locator("#curveHud .curveHudBar").bounding_box()
            page.mouse.dblclick(bar_box2["x"] + 8, bar_box2["y"] + bar_box2["height"] * 0.5)
            page.wait_for_timeout(150)
            redocked_hr = page.evaluate("""() => {
              const hr = document.getElementById('curveHud').getBoundingClientRect();
              const sr = document.getElementById('stage').getBoundingClientRect();
              return { rightGap: Math.round(sr.right - hr.right), bottomGap: Math.round(sr.bottom - hr.bottom) };
            }""")
            page.locator('#curveHud [data-act="curveOverlayToggle"]').click()
            page.wait_for_timeout(120)

            curve_ui_ok = bool(
                inline_info["ok"]
                and hud_still_hidden
                and (luma_inline - luma0) > 8
                and dock_info["vis"]
                and not dock_info["centerCoversFace"]
                and dock_info["rightGap"] <= 24
                and dock_info["bottomGap"] <= 24
                and dragged_hr["inStage"]
                and dragged_hr["l"] <= dock_info["hr"]["l"] - 100
                and dragged_hr["t"] <= dock_info["hr"]["t"] - 80
                and redocked_hr["rightGap"] <= 24
                and redocked_hr["bottomGap"] <= 24
            )
            rec(
                "[6/7] Tone Curve UI: Inline Panel Curve + Bottom-Right Dock (Zero Face Occlusion) + Header Drag & Re-Dock",
                curve_ui_ok,
                json.dumps({
                    "inlineOk": inline_info["ok"],
                    "inlineLumaDelta": round(luma_inline - luma0, 2),
                    "hudStillHidden": hud_still_hidden,
                    "dock": dock_info,
                    "dragged": dragged_hr,
                    "redocked": redocked_hr
                })
            )
            ctx.close()

            # [7/7] Mobile 390x844 Engine Boot + Docked Curve No-Overlap + Zero JS/Console Errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            mpage.on("pageerror", lambda e: js_err.append(f"mobile: {e}"))
            mpage.on("console", lambda m: con_err.append(f"mobile: {m.text}") if m.type == "error" else None)
            mpage.goto(url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_function("() => !!window.__AW_TEST__?._scorePrimaryFace", timeout=20000)
            mpage.wait_for_timeout(200)
            mob = mpage.evaluate("""() => ({
              hasScore: typeof window.__AW_TEST__?._scorePrimaryFace === 'function',
              hasCM: typeof window.AWEngine?.ColorMatch?.buildColorMatchLutPack === 'function',
              mismatch: window.__AW_TEST__._awHasScriptMismatch()
            })""")
            mctx.close()
            browser.close()

            real_con = [e for e in con_err if "favicon" not in e.lower()]
            rec(
                "[7/7] Mobile 390x844 Engine Loaded & 0 JS/Console Errors",
                bool(mob["hasScore"] and mob["hasCM"] and not mob["mismatch"] and not js_err and not real_con),
                json.dumps({"mob": mob, "jsErr": js_err, "conErr": real_con})
            )
    finally:
        srv.shutdown()

    print(f"\nSUMMARY: {passed} PASS / {failed} FAIL", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
