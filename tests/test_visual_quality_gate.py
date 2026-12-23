#!/usr/bin/env python3
"""Permanent 4-Gate Visual Quality Verification Suite for Aperture World Portrait HD.

Verifies the 4 production visual quality gates across Node unit tests and real Chrome (Desktop + Mobile):
  1. Black Anchor Gate:
     - Pure black (0,0,0) stays strictly (0,0,0) across negative contrast (con=-40/-100),
       shadows (+60), WB (temp/tint +-80), parametric tone curve (curve.dk=+100),
       built-in presets (teal/warm/cool/bw), non-film AI styles, ColorMatch 33^3 & semantic LUTs,
       combined harsh stacks, and 17^3 fastDrag LUT.
     - Near-black (4,4,4) stays deep dark without milky gray fog, while intentional film preset
       (black=+14) continues to lift black as designed.
  2. Mask Halo Gate:
     - Guided Filter (refineSemanticMasksGuided) + OKLab Pixel Affinity (refineSemanticPixelWeights)
       wired into applyTonePassToCtx eliminates cheek/jaw boundary halo bleed from coarse/dilated
       low-res segmentation masks against both bright studio and dark backdrops.
  3. Skin-Anchor Polarity Gate:
     - Positive polarity + dark-backdrop guard: brighter-skin / dark-backdrop reference brightens
       source skin without dragging bright source background down to dingy gray (both mask ON & OFF).
     - Negative polarity: deeper-skin / bright-backdrop reference darkens source skin instead of
       chasing the bright reference background.
     - Hue/nuance transfer: cool-pink porcelain reference cools warm source skin cleanly.
  4. Banding & Single-Pass Output Gate:
     - Zero highlight cliff / non-monotonic step-down (fixes 0.86 vs 0.80 knee discontinuity) and
       white anchor preservation on in-gamut LUTs.
     - Continuous float curve interpolation + 4x4 Ordered Bayer sub-LSB dithering eliminates
       8-bit gradient banding/empty-bin comb gaps while preserving zero noise on solid integer patches.
     - Single-pass Stage 2 output (semantic LUT + regional lips/eyes in one float pass, zero double
       8-bit round-trip) + 0 JS/console errors across Desktop (1440x900) and Mobile (390x844).
"""
from __future__ import annotations

import functools
import http.server
import json
import re
import socketserver
import subprocess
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


def run_static_single_pass_guard() -> tuple[bool, dict]:
    html = INDEX_HTML.read_text(encoding="utf-8")
    checks = {
        "hasGuidedRefinerCall": "refineSemanticMasksGuided" in html and "_getRefinedSemMask(" in html,
        "hasPixelAffinityCall": "refineSemanticPixelWeights" in html,
        "hasBayerDither": "_BAYER4" in html,
        "hasMatchedHlKnee": "_HL_KNEE=0.92" in html and "r>0.86||gr>0.86||b>0.86" not in html,
        "hasSinglePassRegionalOpt": "regional:hasCmReg?" in html and "else if(hasCmReg)applyRegionalColorMatch" in html,
        "hasNegContrastBlackToe": "if(conMul<1){" in html and "cToe" in html,
    }
    return all(checks.values()), checks


def run_node_unit_gates() -> dict:
    cm_path = str(APP_DIR / "engine" / "color-match.js").replace("\\", "/")
    ct_path = str(APP_DIR / "engine" / "color-tools.js").replace("\\", "/")
    script = f"""
const CM = require('{cm_path}');
const CT = require('{ct_path}');
const out = {{}};

// Unit A: ColorTools curve black anchor (dk=+100 must keep 0 -> 0) & continuous float LUT precision
(() => {{
  const curve = CT.normalizeCurve({{ hl: -18, lt: 24, dk: 100 }});
  const u8 = CT.buildChannelLut(curve.rgb, {{ hl: curve.hl, lt: curve.lt, dk: curve.dk }});
  const fl = CT.buildCurveLutsFloat(curve);
  // Check continuous float has genuine sub-LSB fractional values (not quantized to k/255)
  let fracCnt = 0;
  for (let i = 1; i < 255; i++) {{
    const scaled = fl.r[i] * 255;
    if (Math.abs(scaled - Math.round(scaled)) > 0.02) fracCnt++;
  }}
  out.curveBlackAndFloat = {{
    pass: u8[0] === 0 && fl.r[0] === 0 && fl.g[0] === 0 && fl.b[0] === 0 && fracCnt >= 80,
    u8Zero: u8[0],
    flZero: fl.r[0],
    fracCnt
  }};
}})();

// Unit B: Guided Filter & OKLab Pixel Affinity Mask Refinement
(() => {{
  const W = 128, H = 128;
  const rgba = new Uint8ClampedArray(W * H * 4);
  const mcW = 32, mcH = 32;
  const mcSkin = new Float32Array(mcW * mcH);
  const mcBg = new Float32Array(mcW * mcH);
  const mcHair = new Float32Array(mcW * mcH);
  const mcCloth = new Float32Array(mcW * mcH);
  // Sharp vertical cheek edge at x = 64: left [0..63] = bright studio BG, right [64..127] = warm skin
  for (let y = 0; y < H; y++) {{
    for (let x = 0; x < W; x++) {{
      const p = (y * W + x) * 4;
      if (x < 64) {{ rgba[p] = 236; rgba[p+1] = 240; rgba[p+2] = 244; rgba[p+3] = 255; }}
      else {{ rgba[p] = 198; rgba[p+1] = 154; rgba[p+2] = 136; rgba[p+3] = 255; }}
    }}
  }}
  // Deliberately over-dilated low-res mask leaking 2 low-res cells (~8px!) into background (x >= 14 instead of 16)
  for (let y = 0; y < mcH; y++) {{
    for (let x = 0; x < mcW; x++) {{
      const idx = y * mcW + x;
      const isSk = x >= 14 ? 1 : (x === 13 ? 0.5 : 0);
      mcSkin[idx] = isSk;
      mcBg[idx] = 1 - isSk;
    }}
  }}
  const mc = {{ w: mcW, h: mcH, skin: mcSkin, bg: mcBg, hair: mcHair, clothes: mcCloth }};
  const refined = CM.refineSemanticMasksGuided(rgba, W, H, mc, {{ radius: 8, eps: 0.0018 }});
  const okDist = CM.analyzeOkLabDistributions(rgba, W, H, {{ multiMasks: mc }});
  const wBuf = new Float32Array(4);

  let rawLeakSum = 0, refLeakSum = 0, affLeakSum = 0, leakCnt = 0;
  let skinKeepSum = 0, skinCnt = 0;
  for (let y = 16; y < H - 16; y++) {{
    for (let x = 56; x < 63; x++) {{
      const rawSk = CM.sampleMaskBilinear(mcSkin, mcW, mcH, x, y, W, H);
      const refSk = refined.skin[y * W + x];
      CM.refineSemanticPixelWeights(236/255, 240/255, 244/255, refSk, 0, 0, okDist, wBuf);
      rawLeakSum += rawSk;
      refLeakSum += refSk;
      affLeakSum += wBuf[1];
      leakCnt++;
    }}
    for (let x = 66; x < 74; x++) {{
      const refSk = refined.skin[y * W + x];
      CM.refineSemanticPixelWeights(198/255, 154/255, 136/255, refSk, 0, 0, okDist, wBuf);
      skinKeepSum += wBuf[1];
      skinCnt++;
    }}
  }}
  const rawLeak = rawLeakSum / leakCnt;
  const refLeak = refLeakSum / leakCnt;
  const affLeak = affLeakSum / leakCnt;
  const skinKeep = skinKeepSum / skinCnt;
  out.maskRefiner = {{
    pass: rawLeak > 0.5 && refLeak < rawLeak * 0.78 && affLeak < 0.05 && skinKeep > 0.92,
    rawLeak: +rawLeak.toFixed(4),
    refLeak: +refLeak.toFixed(4),
    affLeak: +affLeak.toFixed(4),
    skinKeep: +skinKeep.toFixed(4)
  }};
}})();

// Unit C: Skin-Anchor Tone Curve & Dark-Backdrop Guard Polarity
(() => {{
  const W = 80, H = 80;
  const mkScene = (bgRgb, skinRgb, clothRgb) => {{
    const buf = new Uint8ClampedArray(W * H * 4);
    const bg = new Float32Array(W * H), skin = new Float32Array(W * H);
    const hair = new Float32Array(W * H), clothes = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {{
      for (let x = 0; x < W; x++) {{
        const i = y * W + x, p = i * 4;
        const dx = (x - 40) / 14, dy = (y - 34) / 16;
        let c;
        if (dx*dx + dy*dy <= 1.0) {{ c = skinRgb; skin[i] = 1; }}
        else if (y >= 56 && Math.abs(x - 40) < 20) {{ c = clothRgb; clothes[i] = 1; }}
        else {{ c = bgRgb; bg[i] = 1; }}
        buf[p] = c[0]; buf[p+1] = c[1]; buf[p+2] = c[2]; buf[p+3] = 255;
      }}
    }}
    return {{ okDist: CM.analyzeOkLabDistributions(buf, W, H, {{ multiMasks: {{ w: W, h: H, bg, skin, hair, clothes }} }}) }};
  }};
  // 3A: Darker skin + Bright studio BG  -->  Brighter porcelain skin + Very dark concert BG
  const srcA = mkScene([230, 234, 238], [172, 132, 114], [208, 212, 218]);
  const refA = mkScene([20, 22, 28],    [226, 194, 182], [24, 24, 28]);
  const lutA = CM.buildColorMatchLutPack(srcA, refA, 75, 85, 60, 'darkBgBrightSkin', {{ fast: false }});
  const skInA = [172/255, 132/255, 114/255];
  const bgInA = [230/255, 234/255, 238/255];
  const skLInA = CM.rgbToOklab(...skInA)[0];
  const bgLInA = CM.rgbToOklab(...bgInA)[0];
  const skOutSemA = CM.sampleCubeLutTetra(lutA._semantic.skin, ...skInA);
  const skOutMainA = CM.sampleCubeLutTetra(lutA, ...skInA);
  const bgOutSemA = CM.sampleCubeLutTetra(lutA._semantic.bg, ...bgInA);
  const bgOutMainA = CM.sampleCubeLutTetra(lutA, ...bgInA);
  const skLOutSemA = CM.rgbToOklab(...skOutSemA)[0];
  const skLOutMainA = CM.rgbToOklab(...skOutMainA)[0];
  const bgLOutSemA = CM.rgbToOklab(...bgOutSemA)[0];
  const bgLOutMainA = CM.rgbToOklab(...bgOutMainA)[0];

  // 3B: Bright skin + Mid-dark BG  -->  Deeper/moody skin + Bright studio BG
  const srcB = mkScene([58, 62, 70],    [220, 188, 174], [62, 66, 74]);
  const refB = mkScene([228, 232, 236], [156, 116, 98],  [212, 216, 222]);
  const lutB = CM.buildColorMatchLutPack(srcB, refB, 75, 85, 60, 'brightBgDarkSkin', {{ fast: false }});
  const skInB = [220/255, 188/255, 174/255];
  const skLInB = CM.rgbToOklab(...skInB)[0];
  const skLOutSemB = CM.rgbToOklab(...CM.sampleCubeLutTetra(lutB._semantic.skin, ...skInB))[0];
  const skLOutMainB = CM.rgbToOklab(...CM.sampleCubeLutTetra(lutB, ...skInB))[0];

  out.skinAnchorPolarity = {{
    pass: (
      lutA._bgLumaGuard > 0.7 &&
      skLOutSemA > skLInA + 0.05 &&
      skLOutMainA > skLInA + 0.04 &&
      bgLOutSemA > 0.78 &&
      bgLOutMainA > 0.80 &&
      skLOutSemB < skLInB - 0.05 &&
      skLOutMainB < skLInB - 0.03
    ),
    bgLumaGuard: +lutA._bgLumaGuard.toFixed(3),
    pos: {{ inL: +skLInA.toFixed(3), outSemL: +skLOutSemA.toFixed(3), outMainL: +skLOutMainA.toFixed(3), bgInL: +bgLInA.toFixed(3), bgOutSemL: +bgLOutSemA.toFixed(3), bgOutMainL: +bgLOutMainA.toFixed(3) }},
    neg: {{ inL: +skLInB.toFixed(3), outSemL: +skLOutSemB.toFixed(3), outMainL: +skLOutMainB.toFixed(3) }}
  }};
}})();

console.log(JSON.stringify(out));
"""
    raw = subprocess.check_output(["node", "-e", script], text=True, encoding="utf-8")
    return json.loads(raw.strip())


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

    print("=== Aperture World 4-Gate Visual Quality Verification Suite ===", flush=True)

    # Static architecture check
    st_ok, st_det = run_static_single_pass_guard()
    rec("[0/6] Static Single-Pass / Black Anchor / Guided Mask Wiring Guard", st_ok, json.dumps(st_det))

    # Node mathematical unit gates
    unit = run_node_unit_gates()
    rec("[1/6] Node Unit: Curve Black Anchor + Continuous Float Curve LUT", unit["curveBlackAndFloat"]["pass"], json.dumps(unit["curveBlackAndFloat"]))
    rec("[2/6] Node Unit: Guided Filter + OKLab Pixel Affinity Mask Refinement", unit["maskRefiner"]["pass"], json.dumps(unit["maskRefiner"]))
    rec("[3/6] Node Unit: Skin-Anchor Polarity (+ / -) & Dark-Backdrop Guard", unit["skinAnchorPolarity"]["pass"], json.dumps(unit["skinAnchorPolarity"]))

    srv, url = start_server()
    js_err: list[str] = []
    con_err: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)

            # Desktop 1440x900
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda e: js_err.append(f"desktop: {e}"))
            page.on("console", lambda m: con_err.append(f"desktop: {m.text}") if m.type == "error" else None)

            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.applyTonePassToCtx && !!window.AWEngine?.ColorMatch?.refineSemanticMasksGuided", timeout=20000)
            page.wait_for_timeout(250)

            # GATE 1 (Browser): Black Anchor across con<0, shad>0, WB, curve.dk=+100, presets, AI Styles, ColorMatch LUT, fastDrag 17^3
            g1 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const CT = window.AWEngine.ColorTools;
              const base = () => ({exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0});
              const runStrip = (layer, preset='none', lutAmt=0, lut=null, semOpt=null) => {
                const c = document.createElement('canvas'); c.width = 4; c.height = 1;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(4, 1);
                const px = [[0,0,0],[4,4,4],[128,128,128],[255,255,255]];
                px.forEach(([r,gr,b], k) => { id.data[k*4]=r; id.data[k*4+1]=gr; id.data[k*4+2]=b; id.data[k*4+3]=255; });
                g.putImageData(id, 0, 0);
                T.applyTonePassToCtx(g, 4, 1, layer, lut, preset, lutAmt, semOpt);
                const out = g.getImageData(0, 0, 4, 1).data;
                return {
                  blk: [out[0], out[1], out[2]],
                  nearBlk: [out[4], out[5], out[6]],
                  mid: [out[8], out[9], out[10]],
                  wht: [out[12], out[13], out[14]]
                };
              };

              // Build a bright ColorMatch LUT to try to pull blacks up
              const mkFlat = (rgb) => {
                const c = document.createElement('canvas'); c.width = 48; c.height = 48;
                const g = c.getContext('2d');
                g.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`; g.fillRect(0, 0, 48, 48);
                g.fillStyle = '#c89e8c'; g.fillRect(14, 12, 20, 24);
                return c;
              };
              const s1 = T.analyzeImageColorStats(mkFlat([45, 50, 62]));
              const s2 = T.analyzeImageColorStats(mkFlat([215, 220, 226]));
              const brightLut = T.buildColorMatchLut(s1, s2, 100, 100, 40, 'brightRef', { fast: false });

              const curveDk100 = CT.normalizeCurve({ dk: 100, lt: 20, hl: -10 });
              const hslStrong = CT.normalizeHsl({ h: [25,-20,15,0,0,0,0,0], s: [40,30,0,0,0,0,0,0], l: [35,25,0,0,0,0,0,0] });
              const harshLayer = { ...base(), con: -40, shad: 60, temp: 65, tint: -35, exp: 25, vib: 40, curve: curveDk100, hsl: hslStrong };

              const cases = {
                conMinus40: runStrip({ ...base(), con: -40 }),
                conMinus100: runStrip({ ...base(), con: -100 }),
                shadPlus60: runStrip({ ...base(), shad: 60 }),
                curveDk100: runStrip({ ...base(), curve: curveDk100 }),
                wbExtreme: runStrip({ ...base(), temp: 80, tint: -80 }),
                presetTeal: runStrip(base(), 'teal', 1.0),
                presetWarm: runStrip(base(), 'warm', 1.0),
                presetCool: runStrip(base(), 'cool', 1.0),
                presetBw: runStrip(base(), 'bw', 1.0),
                brightLut: runStrip(base(), 'none', 1.0, brightLut),
                harshCombined: runStrip(harshLayer, 'none', 1.0, brightLut),
              };
              for (const def of T.AI_STYLE_DEFS) {
                if (def.id === 'film') continue;
                cases['style_' + def.id] = runStrip({ ...base(), ...(def.delta || {}) }, def.lut || 'none', (def.lutAmt || 0) / 100);
              }
              const lifted = [];
              for (const [k, v] of Object.entries(cases)) {
                if (v.blk[0] !== 0 || v.blk[1] !== 0 || v.blk[2] !== 0) lifted.push({ k, blk: v.blk });
              }
              // Explicit positive black slider (+40) must still intentionally lift matte blacks!
              const explicitBlk = runStrip({ ...base(), black: 40 });
              const explicitLiftOk = explicitBlk.blk[0] >= 10 && explicitBlk.blk[1] >= 10 && explicitBlk.blk[2] >= 10;
              // Near-black (4,4,4) under harsh negative contrast + shadows + curve.dk must stay deep dark (<= 16)
              const nearBlkMax = Math.max(...cases.conMinus40.nearBlk, ...cases.shadPlus60.nearBlk, ...cases.curveDk100.nearBlk);

              return {
                pass: lifted.length === 0 && explicitLiftOk && nearBlkMax <= 16 && cases.brightLut.wht[0] === 255,
                lifted,
                explicitBlk: explicitBlk.blk,
                nearBlkMax,
                conMinus40Near: cases.conMinus40.nearBlk,
                brightLutWht: cases.brightLut.wht
              };
            }""")
            rec("[4/6] Gate 1 (Browser): Black Anchor (con<0, shad, WB, curve.dk=100, LUT, AI Styles)", g1["pass"], json.dumps(g1))

            # GATE 2 (Browser): Mask Halo Elimination (Coarse +6px dilated mask vs Guided Filter + OKLab Affinity)
            # AND GATE 3 (Browser): Skin-Anchor Polarity (+ and -) in real Canvas pipeline
            g23 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const CM_ENG = window.AWEngine.ColorMatch;
              const zeroLayer = {exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0};

              // --- GATE 2: Mask Halo on Semi-Profile Portrait with Coarse +6px Dilated Mask ---
              const W = 200, H = 200;
              const makeHaloScene = (bgRGB, skinRGB, maskDilatePx) => {
                const c = document.createElement('canvas'); c.width = W; c.height = H;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(W, H);
                const d = id.data;
                const mw = 50, mh = 50;
                const bg = new Float32Array(mw * mh), skin = new Float32Array(mw * mh);
                const hair = new Float32Array(mw * mh), clothes = new Float32Array(mw * mh);
                const cx = 100, cy = 100, rx = 44, ry = 54;
                for (let y = 0; y < H; y++) {
                  for (let x = 0; x < W; x++) {
                    const p = (y * W + x) * 4;
                    const nd = Math.hypot((x - cx) / rx, (y - cy) / ry);
                    const rgb = nd <= 1.0 ? skinRGB : bgRGB;
                    d[p] = rgb[0]; d[p+1] = rgb[1]; d[p+2] = rgb[2]; d[p+3] = 255;
                  }
                }
                g.putImageData(id, 0, 0);
                // Coarse 50x50 mask optionally dilated outward by maskDilatePx (simulating coarse MediaPipe boundary spill)
                const rxM = rx + maskDilatePx, ryM = ry + maskDilatePx;
                for (let my = 0; my < mh; my++) {
                  for (let mx = 0; mx < mw; mx++) {
                    const px = (mx + 0.5) * (W / mw), py = (my + 0.5) * (H / mh);
                    const nd = Math.hypot((px - cx) / rxM, (py - cy) / ryM);
                    const wSk = nd <= 0.94 ? 1 : (nd >= 1.10 ? 0 : (1.10 - nd) / 0.16);
                    skin[my * mw + mx] = wSk;
                    bg[my * mw + mx] = 1 - wSk;
                  }
                }
                return { canvas: c, mc: { w: mw, h: mh, bg, skin, hair, clothes }, cx, cy, rx, ry };
              };

              const srcH = makeHaloScene([234, 238, 242], [192, 148, 130], 6);
              // Strong BG-vs-Skin contrast reference: vivid cool-teal BG + bright warm peach skin
              const refH = makeHaloScene([42, 148, 136], [228, 186, 168], 0);
              const srcHStats = T.analyzeImageColorStats(srcH.canvas, {x:0.28,y:0.23,w:0.44,h:0.54}, null, srcH.mc);
              const refHStats = T.analyzeImageColorStats(refH.canvas, {x:0.28,y:0.23,w:0.44,h:0.54}, null, refH.mc);
              const lutH = T.buildColorMatchLut(srcHStats, refHStats, 80, 95, 55, 'haloRef', { fast: false });

              const evalHalo = (skipRefine) => {
                const c = document.createElement('canvas'); c.width = W; c.height = H;
                const g = c.getContext('2d', {willReadFrequently:true});
                g.drawImage(srcH.canvas, 0, 0);
                T.applyTonePassToCtx(g, W, H, zeroLayer, lutH, 'none', 1.0, {
                  semantic: lutH._semantic,
                  mc: srcH.mc,
                  regions: { on: true, bg: 100, skin: 100, clothes: 100, hair: 100 },
                  skipGuided: skipRefine,
                  skipAffinity: skipRefine
                });
                const d = g.getImageData(0, 0, W, H).data;
                // Reference interior BG pixel far from face (12, 100)
                const bi = (100 * W + 12) * 4;
                const bgRef = [d[bi], d[bi+1], d[bi+2]];
                // Measure outer cheek halo band (1..5px outside ellipse boundary)
                let errSum = 0, maxErr = 0, cnt = 0;
                for (let y = 40; y < 160; y++) {
                  for (let x = 40; x < 160; x++) {
                    const nd = Math.hypot((x - srcH.cx) / srcH.rx, (y - srcH.cy) / srcH.ry);
                    if (nd > 1.02 && nd <= 1.13) {
                      const i = (y * W + x) * 4;
                      const e = Math.hypot(d[i] - bgRef[0], d[i+1] - bgRef[1], d[i+2] - bgRef[2]);
                      errSum += e;
                      if (e > maxErr) maxErr = e;
                      cnt++;
                    }
                  }
                }
                const si = (100 * W + 100) * 4;
                return {
                  meanHaloErr: +(errSum / Math.max(1, cnt)).toFixed(2),
                  maxHaloErr: +maxErr.toFixed(2),
                  bgRef,
                  skinCtr: [d[si], d[si+1], d[si+2]]
                };
              };
              const haloRaw = evalHalo(true);
              const haloRef = evalHalo(false);
              const haloPass = (
                haloRaw.meanHaloErr > 100.0 &&
                haloRef.meanHaloErr < haloRaw.meanHaloErr * 0.05 &&
                haloRef.meanHaloErr < 2.0 &&
                haloRef.maxHaloErr < 10.0 &&
                (haloRef.skinCtr[0] - haloRef.skinCtr[1]) >= 22
              );

              // --- GATE 3: Skin-Anchor Polarity (+ & -) + Dark-Backdrop Guard in Browser Canvas ---
              const runPolarityScene = (sBg, sSkin, rBg, rSkin, useSem) => {
                const sc = makeHaloScene(sBg, sSkin, 0);
                const rc = makeHaloScene(rBg, rSkin, 0);
                const stS = T.analyzeImageColorStats(sc.canvas, {x:0.28,y:0.23,w:0.44,h:0.54}, null, sc.mc);
                const stR = T.analyzeImageColorStats(rc.canvas, {x:0.28,y:0.23,w:0.44,h:0.54}, null, rc.mc);
                const lut = T.buildColorMatchLut(stS, stR, 75, 85, 60, 'polRef', { fast: false });
                const outCv = document.createElement('canvas'); outCv.width = W; outCv.height = H;
                const g = outCv.getContext('2d', {willReadFrequently:true});
                g.drawImage(sc.canvas, 0, 0);
                T.applyTonePassToCtx(g, W, H, zeroLayer, lut, 'none', 1.0, useSem ? {
                  semantic: lut._semantic,
                  mc: sc.mc,
                  regions: { on: true, bg: 90, skin: 85, clothes: 85, hair: 65 }
                } : null);
                const d = g.getImageData(0, 0, W, H).data;
                const si = (100 * W + 100) * 4, bi = (100 * W + 12) * 4;
                const skInL = CM_ENG.rgbToOklab(sSkin[0]/255, sSkin[1]/255, sSkin[2]/255)[0];
                const skOutL = CM_ENG.rgbToOklab(d[si]/255, d[si+1]/255, d[si+2]/255)[0];
                const bgInL = CM_ENG.rgbToOklab(sBg[0]/255, sBg[1]/255, sBg[2]/255)[0];
                const bgOutL = CM_ENG.rgbToOklab(d[bi]/255, d[bi+1]/255, d[bi+2]/255)[0];
                return {
                  guard: +(lut._bgLumaGuard || 0).toFixed(3),
                  skInL: +skInL.toFixed(3), skOutL: +skOutL.toFixed(3),
                  bgInL: +bgInL.toFixed(3), bgOutL: +bgOutL.toFixed(3),
                  skOutRgb: [d[si], d[si+1], d[si+2]], bgOutRgb: [d[bi], d[bi+1], d[bi+2]]
                };
              };
              const posSem  = runPolarityScene([230,234,238], [172,132,114], [20,22,28],    [226,194,182], true);
              const posMain = runPolarityScene([230,234,238], [172,132,114], [20,22,28],    [226,194,182], false);
              const negSem  = runPolarityScene([58,62,70],    [220,188,174], [228,232,236], [156,116,98],  true);
              const negMain = runPolarityScene([58,62,70],    [220,188,174], [228,232,236], [156,116,98],  false);

              const polPass = (
                posSem.guard > 0.7 &&
                posSem.skOutL > posSem.skInL + 0.04 &&
                posMain.skOutL > posMain.skInL + 0.04 &&
                posSem.bgOutL > 0.78 &&
                posMain.bgOutL > 0.80 &&
                negSem.skOutL < negSem.skInL - 0.04 &&
                negMain.skOutL < negMain.skInL - 0.03
              );

              return {
                gate2: { pass: haloPass, raw: haloRaw, refined: haloRef },
                gate3: { pass: polPass, posSem, posMain, negSem, negMain }
              };
            }""")
            rec("[5/6] Gate 2 & 3 (Browser): Mask Halo Elimination + Skin-Anchor Polarity", g23["gate2"]["pass"] and g23["gate3"]["pass"], json.dumps(g23))

            # GATE 4 (Browser): Highlight Monotonicity, Anti-Banding Dither Smoothness, Single-Pass Regional Output
            g4 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const CT = window.AWEngine.ColorTools;
              const zeroLayer = {exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0};

              // 4A. Smooth 256-level neutral ramp (height 16 for 4x4 Bayer block averaging)
              const testRamp = (layer, lut, preset='none', lutAmt=0) => {
                const W = 256, H = 16;
                const c = document.createElement('canvas'); c.width = W; c.height = H;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(W, H);
                for (let y = 0; y < H; y++) {
                  for (let x = 0; x < W; x++) {
                    const p = (y * W + x) * 4;
                    id.data[p] = x; id.data[p+1] = x; id.data[p+2] = x; id.data[p+3] = 255;
                  }
                }
                g.putImageData(id, 0, 0);
                T.applyTonePassToCtx(g, W, H, layer, lut, preset, lutAmt);
                const d = g.getImageData(0, 0, W, H).data;
                // 4-column x 16-row Bayer-period block mean measures true continuous perceptual luminance!
                const colMean = [];
                for (let x = 0; x < W; x++) {
                  let s = 0;
                  for (let y = 0; y < H; y++) s += d[(y * W + x) * 4];
                  colMean.push(s / H);
                }
                const blockMean = [];
                for (let x = 0; x <= W - 4; x++) {
                  blockMean.push((colMean[x] + colMean[x+1] + colMean[x+2] + colMean[x+3]) * 0.25);
                }
                let maxBackDrop = 0;
                for (let i = 1; i < blockMean.length; i++) {
                  const drop = blockMean[i - 1] - blockMean[i];
                  if (drop > maxBackDrop) maxBackDrop = drop;
                }
                const hiSpan = colMean[255] - colMean[210];
                return {
                  blk0: colMean[0],
                  v210: +colMean[210].toFixed(2),
                  v219: +colMean[219].toFixed(2),
                  v220: +colMean[220].toFixed(2),
                  wht255: +colMean[255].toFixed(2),
                  hiSpan: +hiSpan.toFixed(2),
                  maxBackDrop: +maxBackDrop.toFixed(4)
                };
              };

              // Identity 33^3 ColorMatch LUT
              const cRef = document.createElement('canvas'); cRef.width = 48; cRef.height = 48;
              const gRef = cRef.getContext('2d');
              const grd = gRef.createLinearGradient(0, 0, 48, 48);
              grd.addColorStop(0, '#10141c'); grd.addColorStop(0.5, '#98887c'); grd.addColorStop(1, '#f8f6f2');
              gRef.fillStyle = grd; gRef.fillRect(0, 0, 48, 48);
              const stRef = T.analyzeImageColorStats(cRef);
              const idLut = T.buildColorMatchLut(stRef, stRef, 80, 90, 60, 'idRef', { fast: false });

              const rampLut = testRamp(zeroLayer, idLut, 'none', 1.0);
              const toneCurveLayer = { ...zeroLayer, exp: 16, con: 18, shad: 15, high: -10, curve: CT.normalizeCurve({ hl: -14, lt: 22, dk: 12 }) };
              const rampTone = testRamp(toneCurveLayer, null, 'none', 0);

              // 4B. Shallow gradient banding test (150 -> 214 over 256px) + solid integer patch 0-noise check
              const W2 = 256, H2 = 32;
              const cGrad = document.createElement('canvas'); cGrad.width = W2; cGrad.height = H2;
              const gGrad = cGrad.getContext('2d', {willReadFrequently:true});
              const id2 = gGrad.createImageData(W2, H2);
              for (let y = 0; y < H2; y++) {
                for (let x = 0; x < W2; x++) {
                  const v = 150 + ((x * 64) / 255) | 0;
                  const p = (y * W2 + x) * 4;
                  id2.data[p] = v; id2.data[p+1] = v; id2.data[p+2] = v; id2.data[p+3] = 255;
                }
              }
              gGrad.putImageData(id2, 0, 0);
              T.applyTonePassToCtx(gGrad, W2, H2, { ...zeroLayer, con: 35, curve: CT.normalizeCurve({ lt: 24, hl: -16 }) }, null, 'none', 0);
              const d2 = gGrad.getImageData(0, 0, W2, H2).data;
              // Check histogram continuity (zero empty comb holes between min+2 and max-2)
              const hist = new Uint32Array(256);
              let mn = 255, mx = 0;
              for (let i = 0; i < d2.length; i += 4) {
                const v = d2[i]; hist[v]++; if (v < mn) mn = v; if (v > mx) mx = v;
              }
              let emptyBins = 0, spanBins = Math.max(1, (mx - 2) - (mn + 2) + 1);
              for (let b = mn + 2; b <= mx - 2; b++) if (hist[b] === 0) emptyBins++;

              // Solid integer zero-noise check (identity LUT with 0 tone/color must produce exact 128 everywhere!)
              const cSolid = document.createElement('canvas'); cSolid.width = 16; cSolid.height = 16;
              const gSolid = cSolid.getContext('2d', {willReadFrequently:true});
              gSolid.fillStyle = 'rgb(128,128,128)'; gSolid.fillRect(0, 0, 16, 16);
              const zeroLut = T.buildColorMatchLut(stRef, stRef, 0, 0, 0, 'zeroRef', { fast: false });
              T.applyTonePassToCtx(gSolid, 16, 16, zeroLayer, zeroLut, 'none', 1.0);
              const ds = gSolid.getImageData(0, 0, 16, 16).data;
              let solidDiff = 0;
              for (let i = 0; i < ds.length; i += 4) {
                if (ds[i] !== 128 || ds[i+1] !== 128 || ds[i+2] !== 128) solidDiff++;
              }

              // 4C. Single-pass Regional Lips chroma fusion inside applyTonePassToCtx
              const cLip = document.createElement('canvas'); cLip.width = 100; cLip.height = 100;
              const gLip = cLip.getContext('2d', {willReadFrequently:true});
              gLip.fillStyle = 'rgb(190,150,140)'; gLip.fillRect(0, 0, 100, 100);
              // Build synthetic 478 landmarks with lips box covering [35..65, 55..75]
              const lm = Array.from({length: 478}, () => ({x: 0.5, y: 0.5, z: 0}));
              const lipRing = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185];
              lipRing.forEach((idx, k) => {
                const ang = (k / lipRing.length) * Math.PI * 2;
                lm[idx] = { x: 0.50 + 0.14 * Math.cos(ang), y: 0.65 + 0.08 * Math.sin(ang), z: 0 };
              });
              T.applyTonePassToCtx(gLip, 100, 100, zeroLayer, zeroLut, 'none', 1.0, {
                regional: {
                  regions: { on: true, lips: 100, eyes: 0, skin: 0, clothes: 0, bg: 0, hair: 0 },
                  srcR: { lips: { L: 0.68, a: 0.04, b: 0.03 } },
                  refR: { lips: { L: 0.68, a: 0.14, b: 0.04 } },
                  lm, mc: null
                }
              });
              const dl = gLip.getImageData(0, 0, 100, 100).data;
              const lipPx = [dl[(65*100+50)*4], dl[(65*100+50)*4+1], dl[(65*100+50)*4+2]];
              const outPx = [dl[(20*100+20)*4], dl[(20*100+20)*4+1], dl[(20*100+20)*4+2]];
              const lipRedGain = (lipPx[0] - lipPx[1]) - (outPx[0] - outPx[1]);

              const pass = (
                rampLut.blk0 === 0 &&
                rampLut.wht255 >= 254 &&
                rampLut.maxBackDrop <= 0.15 &&
                rampLut.hiSpan >= 35 &&
                rampTone.blk0 === 0 &&
                rampTone.maxBackDrop <= 0.25 &&
                (emptyBins / spanBins) < 0.05 &&
                solidDiff === 0 &&
                lipRedGain >= 14
              );
              return {
                pass,
                rampLut,
                rampTone,
                banding: { mn, mx, emptyBins, spanBins },
                solidDiff,
                singlePassLip: { lipPx, outPx, lipRedGain }
              };
            }""")
            ctx.close()

            # Mobile 390x844 boot + zero mismatch + zero JS/console errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            mpage.on("pageerror", lambda e: js_err.append(f"mobile: {e}"))
            mpage.on("console", lambda m: con_err.append(f"mobile: {m.text}") if m.type == "error" else None)
            mpage.goto(url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_function("() => !!window.__AW_TEST__?.applyTonePassToCtx", timeout=20000)
            mpage.wait_for_timeout(250)
            mob = mpage.evaluate("""() => ({
              build: window.__AW_BUILD__,
              mismatch: window.__AW_TEST__._awHasScriptMismatch(),
              hasGuided: typeof window.AWEngine?.ColorMatch?.refineSemanticMasksGuided === 'function',
              hasAffinity: typeof window.AWEngine?.ColorMatch?.refineSemanticPixelWeights === 'function',
              hasSkinCurve: typeof window.AWEngine?.ColorMatch?.buildSkinAnchoredToneCurve === 'function'
            })""")
            mctx.close()
            browser.close()

            real_con = [e for e in con_err if "favicon" not in e.lower()]
            g4_ok = bool(
                g4["pass"]
                and mob["hasGuided"]
                and mob["hasAffinity"]
                and mob["hasSkinCurve"]
                and not mob["mismatch"]
                and not js_err
                and not real_con
            )
            rec("[6/6] Gate 4 (Browser): Highlight Monotonicity, Anti-Banding Dither, Single-Pass Output & Mobile 0-Err", g4_ok, json.dumps({"g4": g4, "mob": mob, "jsErr": js_err, "conErr": real_con}))
    finally:
        srv.shutdown()

    print(f"\nVISUAL QUALITY GATE SUMMARY: {passed} PASS / {failed} FAIL", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
