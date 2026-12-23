"""Pro Clean-Room Color Science & OKLab Optimal Transport Verification Suite.

Verifies:
  1. OKLab 3x3 Monge-Kantorovich Optimal Transport (3D covariance rotation transfer vs 1D shift)
  2. Strictly monotonic OKLab L tone curve with exact Black(0->0) & White(1->1) anchors
  3. 33^3 3D LUT size, exact Black/White anchor, 6-simplex tetrahedral neutral diagonal & 0..100% scaling
  4. Zero black lift across all White Balance (temp/tint), Shadows, Built-in LUT presets (teal/warm/cool/bw),
     and AI Style presets (including portrait/warm/cool/cinematic/vivid/mono) in real Chrome
  5. '인물 화사' preset micro-contrast (con >= 0, clarity >= 0)
  6. Semantic region-separated Color Match (MediaPipe masks): vivid green BG reference -> BG shifts green
     while skin shifts warm peach with ZERO green bleed, pure black stays (0,0,0), and skinProt=100% protects skin
  7. Live CM slider drag (17^3 fast preview) -> pointerup commit (33^3 full LUT)
  8. Mobile 390x844 boot + zero JS/console errors across Desktop & Mobile
"""
from __future__ import annotations

import functools
import http.server
import json
import socketserver
import subprocess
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


def run_node_unit_tests():
    cm_path = str(APP_DIR / "engine" / "color-match.js").replace("\\", "/")
    script = f"""
const CM = require('{cm_path}');
const results = {{}};

// 1. OKLab 3x3 MK-OT Covariance Rotation Test
(() => {{
  // Source: uncorrelated neutral 3D cloud (L varies, a/b small uncorrelated)
  const pts = [];
  for (let i = 0; i < 600; i++) {{
    const u = ((i * 37) % 100) / 100 - 0.5;
    const v = ((i * 73) % 100) / 100 - 0.5;
    const w = ((i * 19) % 100) / 100 - 0.5;
    pts.push([0.50 + u * 0.40, 0.00 + v * 0.08, 0.00 + w * 0.08]);
  }}
  const calcStats = (arr) => {{
    const n = arr.length;
    let m0 = 0, m1 = 0, m2 = 0;
    for (const p of arr) {{ m0 += p[0]; m1 += p[1]; m2 += p[2]; }}
    m0 /= n; m1 /= n; m2 /= n;
    let c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (const p of arr) {{
      const d0 = p[0] - m0, d1 = p[1] - m1, d2 = p[2] - m2;
      c00 += d0 * d0; c01 += d0 * d1; c02 += d0 * d2;
      c11 += d1 * d1; c12 += d1 * d2; c22 += d2 * d2;
    }}
    return {{ w: n, mu: [m0, m1, m2], cov: [c00/n, c01/n, c02/n, c01/n, c11/n, c12/n, c02/n, c12/n, c22/n] }};
  }};
  // Reference: split-tone teal shadows (-a,-b at low L) + warm orange highlights (+a,+b at high L)
  const refPts = pts.map(([L, a, b]) => {{
    const dL = L - 0.5;
    return [0.54 + dL * 1.15, 0.02 + dL * 0.22 + a * 0.7, 0.03 + dL * 0.28 + b * 0.7];
  }});
  const sDist = calcStats(pts);
  const rDist = calcStats(refPts);
  const ot = CM.computeMongeKantorovich3D(sDist, rDist);
  const outPts = pts.map(([L, a, b]) => {{
    const d0 = L - ot.muS[0], d1 = a - ot.muS[1], d2 = b - ot.muS[2];
    const T = ot.T;
    return [
      ot.muR[0] + T[0]*d0 + T[1]*d1 + T[2]*d2,
      ot.muR[1] + T[3]*d0 + T[4]*d1 + T[5]*d2,
      ot.muR[2] + T[6]*d0 + T[7]*d1 + T[8]*d2
    ];
  }});
  const oDist = calcStats(outPts);
  const meanErr = Math.hypot(oDist.mu[0]-rDist.mu[0], oDist.mu[1]-rDist.mu[1], oDist.mu[2]-rDist.mu[2]);
  // Check off-diagonal covariance transfer (L-a and L-b correlation!)
  const corrLaRef = rDist.cov[1] / Math.sqrt(rDist.cov[0] * rDist.cov[4]);
  const corrLaOut = oDist.cov[1] / Math.sqrt(oDist.cov[0] * oDist.cov[4]);
  const corrLbRef = rDist.cov[2] / Math.sqrt(rDist.cov[0] * rDist.cov[8]);
  const corrLbOut = oDist.cov[2] / Math.sqrt(oDist.cov[0] * oDist.cov[8]);
  results.mkOt = {{
    pass: ot.valid && meanErr < 1e-3 && corrLaOut > 0.55 && corrLbOut > 0.65 && Math.abs(corrLaOut - corrLaRef) < 0.15,
    meanErr: +meanErr.toFixed(6),
    corrLaRef: +corrLaRef.toFixed(3),
    corrLaOut: +corrLaOut.toFixed(3),
    corrLbRef: +corrLbRef.toFixed(3),
    corrLbOut: +corrLbOut.toFixed(3),
    offDiagT01: +ot.T[1].toFixed(4)
  }};
}})();

// 2. Strictly Monotonic Tone Curve + Exact Black/White Anchor
(() => {{
  const M = 65;
  const mkCdf = (pow) => {{
    const c = new Float32Array(M);
    for (let i = 0; i < M; i++) c[i] = Math.pow(i / (M - 1), pow);
    c[M - 1] = 1;
    return c;
  }};
  const cases = [[1.0, 2.2], [2.4, 0.6], [0.5, 2.8], [1.2, 0.85]];
  let allOk = true, minStep = 1, maxJump = 0;
  for (const [p1, p2] of cases) {{
    const curve = CM.buildMonotonicToneCurve(mkCdf(p1), mkCdf(p2), M);
    if (curve[0] !== 0 || curve[M - 1] !== 1) allOk = false;
    for (let i = 1; i < M; i++) {{
      const d = curve[i] - curve[i - 1];
      if (d <= 0 || !Number.isFinite(d)) allOk = false;
      if (d < minStep) minStep = d;
      if (d > maxJump) maxJump = d;
    }}
  }}
  results.toneCurve = {{ pass: allOk, minStep: +minStep.toFixed(5), maxJump: +maxJump.toFixed(5) }};
}})();

// 3. 33^3 LUT, Exact Black/White Anchor, Tetrahedral Neutral Diagonal & 0..100% Scaling
(() => {{
  const W = 64, H = 64;
  const makeRgba = (fn) => {{
    const buf = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {{
      for (let x = 0; x < W; x++) {{
        const [r, g, b] = fn(x / (W - 1), y / (H - 1));
        const i = (y * W + x) * 4;
        buf[i] = Math.round(r * 255); buf[i+1] = Math.round(g * 255); buf[i+2] = Math.round(b * 255); buf[i+3] = 255;
      }}
    }}
    return buf;
  }};
  const srcBuf = makeRgba((u, v) => [0.2 + 0.6*u, 0.2 + 0.6*u, 0.2 + 0.6*u]);
  const refBuf = makeRgba((u, v) => [0.12 + 0.82*u, 0.24 + 0.56*u, 0.36 + 0.42*u]);
  const srcStats = {{ okDist: CM.analyzeOkLabDistributions(srcBuf, W, H, {{}}) }};
  const refStats = {{ okDist: CM.analyzeOkLabDistributions(refBuf, W, H, {{}}) }};

  const t0 = Date.now();
  const lut33 = CM.buildColorMatchLutPack(srcStats, refStats, 100, 100, 0, 'ref', {{ fast: false }});
  const ms33 = Date.now() - t0;
  const t1 = Date.now();
  const lut17 = CM.buildColorMatchLutPack(srcStats, refStats, 100, 100, 0, 'ref', {{ fast: true }});
  const ms17 = Date.now() - t1;
  const lut50 = CM.buildColorMatchLutPack(srcStats, refStats, 50, 50, 0, 'ref', {{ fast: false }});
  const lut0 = CM.buildColorMatchLutPack(srcStats, refStats, 0, 0, 0, 'ref', {{ fast: false }});

  const blk = CM.sampleCubeLutTetra(lut33, 0, 0, 0);
  const wht = CM.sampleCubeLutTetra(lut33, 1, 1, 1);
  // Identity LUT neutral-gray diagonal precision check
  let maxIdErr = 0, maxGrayCross = 0;
  for (let k = 0; k <= 20; k++) {{
    const g = k / 20;
    const o = CM.sampleCubeLutTetra(lut0, g, g, g);
    maxIdErr = Math.max(maxIdErr, Math.abs(o[0]-g), Math.abs(o[1]-g), Math.abs(o[2]-g));
    maxGrayCross = Math.max(maxGrayCross, Math.abs(o[0]-o[1]), Math.abs(o[1]-o[2]));
  }}
  // Check intuitive scaling 0% < 50% < 100% AND split-tone 3D shadow/highlight separation without over-damping
  const p0 = CM.sampleCubeLutTetra(lut0, 0.28, 0.28, 0.28);
  const p50 = CM.sampleCubeLutTetra(lut50, 0.28, 0.28, 0.28);
  const p100 = CM.sampleCubeLutTetra(lut33, 0.28, 0.28, 0.28);
  const hi100 = CM.sampleCubeLutTetra(lut33, 0.78, 0.78, 0.78);
  const d50 = Math.hypot(p50[0]-p0[0], p50[1]-p0[1], p50[2]-p0[2]);
  const d100 = Math.hypot(p100[0]-p0[0], p100[1]-p0[1], p100[2]-p0[2]);
  // Shadow goes cooler (B > R), highlight goes warmer (R > B) — true 3D split-tone!
  const splitOk = (p100[2] > p100[0] + 0.06) && (hi100[0] > hi100[2] + 0.04);

  results.lut33 = {{
    pass: (
      lut33.size === 33 &&
      lut33.data.length === 33 * 33 * 33 * 3 &&
      lut17.size === 17 &&
      blk[0] === 0 && blk[1] === 0 && blk[2] === 0 &&
      wht[0] === 1 && wht[1] === 1 && wht[2] === 1 &&
      maxIdErr < 1e-5 && maxGrayCross < 1e-6 &&
      d100 > d50 * 1.7 && d100 > 0.08 && splitOk
    ),
    size33: lut33.size,
    size17: lut17.size,
    ms33,
    ms17,
    blk,
    wht,
    maxIdErr: +maxIdErr.toFixed(7),
    maxGrayCross: +maxGrayCross.toFixed(7),
    d50: +d50.toFixed(4),
    d100: +d100.toFixed(4),
    shOut: p100.map(x => +x.toFixed(3)),
    hiOut: hi100.map(x => +x.toFixed(3)),
    splitOk
  }};
}})();

console.log(JSON.stringify(results));
"""
    out = subprocess.check_output(["node", "-e", script], text=True, encoding="utf-8")
    return json.loads(out.strip())


def main() -> int:
    passed = 0
    failed = 0

    def rec(name: str, ok: bool, detail: str = ""):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))

    print("=== Aperture World Pro Color Science Verification ===")
    unit = run_node_unit_tests()
    rec("[1/8] OKLab 3x3 MK-OT 3D Covariance Rotation", unit["mkOt"]["pass"], json.dumps(unit["mkOt"]))
    rec("[2/8] Monotonic Tone Curve + Exact Black/White Anchor", unit["toneCurve"]["pass"], json.dumps(unit["toneCurve"]))
    rec("[3/8] 33^3 LUT + Tetrahedral Neutral Diagonal + 0..100% Scaling", unit["lut33"]["pass"], json.dumps(unit["lut33"]))

    srv, url = start_server()
    js_err, con_err = [], []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)

            # Desktop 1440x900
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda e: js_err.append(f"desktop: {e}"))
            page.on("console", lambda m: con_err.append(f"desktop: {m.text}") if m.type == "error" else None)

            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__?.applyTonePassToCtx", timeout=20000)
            page.wait_for_timeout(300)

            # [4/8] Zero Black Lift across WB, Shadows, Built-in LUT Presets & AI Style Presets
            r4 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const baseLayer = () => ({exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0});
              // 4-pixel test strip: pure black (0,0,0), deep shadow (12,12,12), midtone (128,128,128), highlight (245,245,245)
              const runCase = (layer, preset='none', lutAmt=0, lut=null) => {
                const c = document.createElement('canvas'); c.width = 4; c.height = 1;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(4, 1);
                const px = [[0,0,0],[12,12,12],[128,128,128],[245,245,245]];
                px.forEach(([r,gr,b], k) => { id.data[k*4]=r; id.data[k*4+1]=gr; id.data[k*4+2]=b; id.data[k*4+3]=255; });
                g.putImageData(id, 0, 0);
                T.applyTonePassToCtx(g, 4, 1, layer, lut, preset, lutAmt);
                const out = g.getImageData(0, 0, 4, 1).data;
                return {
                  black: [out[0], out[1], out[2]],
                  shadow: [out[4], out[5], out[6]],
                  mid: [out[8], out[9], out[10]],
                  high: [out[12], out[13], out[14]]
                };
              };

              const cases = {
                tempPlus80: runCase({...baseLayer(), temp: 80}),
                tempMinus80: runCase({...baseLayer(), temp: -80}),
                tintPlus80: runCase({...baseLayer(), tint: 80}),
                tintMinus80: runCase({...baseLayer(), tint: -80}),
                shadPlus50: runCase({...baseLayer(), shad: 50}),
                presetTeal: runCase(baseLayer(), 'teal', 1.0),
                presetWarm: runCase(baseLayer(), 'warm', 1.0),
                presetCool: runCase(baseLayer(), 'cool', 1.0),
                presetBw: runCase(baseLayer(), 'bw', 1.0),
              };
              // Also verify all non-film AI_STYLE_DEFS (film deliberately sets black: +14)
              for (const def of T.AI_STYLE_DEFS) {
                if (def.id === 'film') continue;
                cases['style_' + def.id] = runCase({...baseLayer(), ...(def.delta || {})}, def.lut || 'none', (def.lutAmt || 0) / 100);
              }
              const lifted = [];
              for (const [k, v] of Object.entries(cases)) {
                if (v.black[0] !== 0 || v.black[1] !== 0 || v.black[2] !== 0) {
                  lifted.push({ case: k, black: v.black });
                }
              }
              const midShiftOk = (
                cases.tempPlus80.mid[0] - cases.tempPlus80.mid[2] >= 25 &&
                cases.tempMinus80.mid[2] - cases.tempMinus80.mid[0] >= 25 &&
                cases.presetWarm.mid[0] - cases.presetWarm.mid[2] >= 25 &&
                cases.presetCool.mid[2] - cases.presetCool.mid[0] >= 25 &&
                cases.presetTeal.shadow[2] >= cases.presetTeal.shadow[0]
              );
              return {
                pass: lifted.length === 0 && midShiftOk,
                lifted,
                midShiftOk,
                samples: {
                  tempPlus80: cases.tempPlus80,
                  presetWarm: cases.presetWarm,
                  presetCool: cases.presetCool,
                  presetTeal: cases.presetTeal,
                  style_portrait: cases.style_portrait
                }
              };
            }""")
            rec("[4/8] Zero Black Lift (WB, Shadows, teal/warm/cool/bw, AI Styles)", r4["pass"], json.dumps({"lifted": r4["lifted"], "midShiftOk": r4["midShiftOk"], "warmMid": r4["samples"]["presetWarm"]["mid"], "coolMid": r4["samples"]["presetCool"]["mid"], "portraitBlk": r4["samples"]["style_portrait"]["black"]}))

            # [5/8] '인물 화사' preset micro-contrast
            r5 = page.evaluate("""() => {
              const p = window.__AW_TEST__.AI_STYLE_DEFS.find(x => x.id === 'portrait');
              return {
                pass: !!p && p.delta.con >= 0 && p.delta.clarity >= 0,
                delta: p?.delta || null
              };
            }""")
            rec("[5/8] '인물 화사' Preset Micro-Contrast (con >= 0, clarity >= 0)", r5["pass"], json.dumps(r5["delta"]))

            # [6/8] Semantic Region-Separated Color Match (Zero Background Bleed onto Skin + Black Anchor)
            r6 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const W = 120, H = 120;
              const makeScene = (bgRGB, skinRGB, hcRGB) => {
                const c = document.createElement('canvas'); c.width = W; c.height = H;
                const g = c.getContext('2d', {willReadFrequently:true});
                const id = g.createImageData(W, H);
                const d = id.data;
                const bg = new Float32Array(W * H);
                const skin = new Float32Array(W * H);
                const hair = new Float32Array(W * H);
                const clothes = new Float32Array(W * H);
                for (let y = 0; y < H; y++) {
                  for (let x = 0; x < W; x++) {
                    const idx = y * W + x;
                    const p = idx * 4;
                    const dx = (x - 60) / 24, dy = (y - 52) / 28;
                    let r, gr, b;
                    if (x < 4 && y < 4) {
                      // Pure black anchor corner
                      r = 0; gr = 0; b = 0; bg[idx] = 1;
                    } else if (dx*dx + dy*dy <= 1.0) {
                      // Skin oval with gentle shading gradient
                      const sh = 0.85 + 0.25 * (1 - Math.sqrt(dx*dx + dy*dy));
                      r = Math.min(255, Math.round(skinRGB[0] * sh));
                      gr = Math.min(255, Math.round(skinRGB[1] * sh));
                      b = Math.min(255, Math.round(skinRGB[2] * sh));
                      skin[idx] = 1;
                    } else if (y >= 82 && Math.abs(x - 60) < 34) {
                      const sh = 0.85 + 0.3 * ((x - 26) / 68);
                      r = Math.min(255, Math.round(hcRGB[0] * sh));
                      gr = Math.min(255, Math.round(hcRGB[1] * sh));
                      b = Math.min(255, Math.round(hcRGB[2] * sh));
                      clothes[idx] = 1;
                    } else {
                      const sh = 0.75 + 0.45 * (y / H);
                      r = Math.min(255, Math.round(bgRGB[0] * sh));
                      gr = Math.min(255, Math.round(bgRGB[1] * sh));
                      b = Math.min(255, Math.round(bgRGB[2] * sh));
                      bg[idx] = 1;
                    }
                    d[p] = r; d[p+1] = gr; d[p+2] = b; d[p+3] = 255;
                  }
                }
                g.putImageData(id, 0, 0);
                return { canvas: c, mc: { w: W, h: H, bg, skin, hair, clothes } };
              };

              // Source: neutral gray BG + natural warm skin
              const src = makeScene([118, 122, 128], [202, 162, 142], [68, 72, 86]);
              // Reference: vivid emerald-green BG + bright rosy-peach skin
              const ref = makeScene([24, 178, 124], [218, 168, 154], [48, 62, 128]);
              const srcStats = T.analyzeImageColorStats(src.canvas, {x:0.3,y:0.2,w:0.4,h:0.48}, null, src.mc);
              const refStats = T.analyzeImageColorStats(ref.canvas, {x:0.3,y:0.2,w:0.4,h:0.48}, null, ref.mc);

              const runWithSkinProt = (sp) => {
                const lut = T.buildColorMatchLut(srcStats, refStats, 80, 100, sp, 'emeraldRef', { fast: false });
                const outCv = document.createElement('canvas'); outCv.width = W; outCv.height = H;
                const ctx = outCv.getContext('2d', {willReadFrequently:true});
                ctx.drawImage(src.canvas, 0, 0);
                const zeroLayer = {exp:0,con:0,high:0,shad:0,white:0,black:0,temp:0,tint:0,vib:0,sat:0,clarity:0,sharp:0,nrCol:0,nrLum:0,vig:0};
                T.applyTonePassToCtx(ctx, W, H, zeroLayer, lut, 'none', 1.0, {
                  semantic: lut._semantic,
                  mc: src.mc,
                  regions: { on: true, bg: 100, skin: 100, clothes: 100, hair: 100 }
                });
                const d = ctx.getImageData(0, 0, W, H).data;
                const pxAt = (x, y) => { const i = (y * W + x) * 4; return [d[i], d[i+1], d[i+2]]; };
                return {
                  lutSize: lut.size,
                  hasSem: !!lut._semantic,
                  blackPx: pxAt(1, 1),
                  bgPx: pxAt(12, 60),
                  skinPx: pxAt(60, 52),
                  clothPx: pxAt(60, 100)
                };
              };

              const origCtx = src.canvas.getContext('2d', {willReadFrequently:true}).getImageData(0, 0, W, H).data;
              const origAt = (x, y) => { const i = (y * W + x) * 4; return [origCtx[i], origCtx[i+1], origCtx[i+2]]; };
              const origBg = origAt(12, 60);
              const origSkin = origAt(60, 52);

              const res0 = runWithSkinProt(0);
              const res100 = runWithSkinProt(100);

              const bgGreenGain = (res0.bgPx[1] - res0.bgPx[0]) - (origBg[1] - origBg[0]);
              const skinStillWarm = (res0.skinPx[0] - res0.skinPx[1]) >= 25;
              const skinZeroGreenBleed = (res0.skinPx[1] - res0.skinPx[0]) <= (origSkin[1] - origSkin[0]) + 4;
              const skinDist0 = Math.hypot(res0.skinPx[0]-origSkin[0], res0.skinPx[1]-origSkin[1], res0.skinPx[2]-origSkin[2]);
              const skinDist100 = Math.hypot(res100.skinPx[0]-origSkin[0], res100.skinPx[1]-origSkin[1], res100.skinPx[2]-origSkin[2]);
              const blkExact = res0.blackPx[0]===0 && res0.blackPx[1]===0 && res0.blackPx[2]===0;

              return {
                pass: res0.lutSize === 33 && res0.hasSem && blkExact && bgGreenGain >= 30 && skinStillWarm && skinZeroGreenBleed && skinDist100 < skinDist0,
                origBg,
                outBg: res0.bgPx,
                bgGreenGain,
                origSkin,
                outSkin0: res0.skinPx,
                outSkin100: res100.skinPx,
                skinDist0: +skinDist0.toFixed(2),
                skinDist100: +skinDist100.toFixed(2),
                blackPx: res0.blackPx
              };
            }""")
            rec("[6/8] Semantic Separation (BG->Emerald, Skin Zero Green Bleed, Black=0)", r6["pass"], json.dumps(r6))

            # [7/8] Live CM Slider Drag (17^3) -> Commit (33^3) in Real DOM
            r7 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              // Create lightweight ref stats & activate CM
              const c1 = document.createElement('canvas'); c1.width = 64; c1.height = 64;
              const g1 = c1.getContext('2d'); g1.fillStyle = '#305080'; g1.fillRect(0, 0, 64, 64);
              g1.fillStyle = '#d4a28a'; g1.fillRect(16, 16, 32, 32);
              const c2 = document.createElement('canvas'); c2.width = 64; c2.height = 64;
              const g2 = c2.getContext('2d'); g2.fillStyle = '#207060'; g2.fillRect(0, 0, 64, 64);
              g2.fillStyle = '#e2b098'; g2.fillRect(16, 16, 32, 32);
              const s1 = T.analyzeImageColorStats(c1);
              const s2 = T.analyzeImageColorStats(c2);
              T.CM.ref = { name: 'test_ref', thumb: '', stats: s2, regionStats: null, swatches: s2.swatches };
              T.CM.refs = [T.CM.ref]; T.CM.refIdx = 0;
              T.CM.srcStats = s1; T.CM.srcId = T.photo()?.id || null;
              T.CM.active = true;
              T.S.lut = T.buildColorMatchLut(s1, s2, T.CM.tone, T.CM.color, T.CM.skinProt, 'test_ref', { fast: false });
              const initialSize = T.S.lut?.size;
              // Open Color Match UI in full editor mode and simulate live drag on cmColorIn
              T.S.quickMode = false;
              T.S.tab = 'grade';
              T.S.gradeSub = 'tone';
              T.panelUI();
              await new Promise(r => setTimeout(r, 80));
              const sl = document.getElementById('cmColorIn');
              let dragSize = null, commitSize = null;
              if (sl) {
                sl.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, pointerId: 1 }));
                sl.value = '55';
                sl.dispatchEvent(new Event('input', { bubbles: true }));
                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                dragSize = T.S.lut?.size;
                sl.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, pointerId: 1 }));
                await new Promise(r => setTimeout(r, 80));
                commitSize = T.S.lut?.size;
              }
              // Verify CM defaults updated (no more over-damped 42)
              const defaultsOk = T.CM.tone >= 60 && T.CM.skinProt <= 65;
              return {
                pass: initialSize === 33 && dragSize === 17 && commitSize === 33 && defaultsOk,
                initialSize, dragSize, commitSize,
                cmTone: T.CM.tone, cmColor: T.CM.color, cmSkinProt: T.CM.skinProt
              };
            }""")
            rec("[7/8] Live CM Slider Drag (17^3 Preview) -> Commit (33^3 Full LUT)", r7["pass"], json.dumps(r7))

            ctx.close()

            # [8/8] Mobile 390x844 Boot + Color Engine Check + Zero Errors
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            mpage.on("pageerror", lambda e: js_err.append(f"mobile: {e}"))
            mpage.on("console", lambda m: con_err.append(f"mobile: {m.text}") if m.type == "error" else None)

            mpage.goto(url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_function("() => !!window.__AW_TEST__?.applyTonePassToCtx", timeout=20000)
            mpage.wait_for_timeout(350)
            r8 = mpage.evaluate("""() => {
              const AW = window.AWEngine;
              return {
                hasColorMatch: typeof AW?.ColorMatch?.buildColorMatchLutPack === 'function',
                hasTetra: typeof AW?.ColorMatch?.sampleCubeLutTetra === 'function',
                build: window.__AW_BUILD__,
                mismatch: window.__AW_TEST__._awHasScriptMismatch()
              };
            }""")
            mctx.close()
            browser.close()

            rec(
                "[8/8] Mobile 390x844 Engine Loaded & 0 JS/Console Errors",
                bool(r8["hasColorMatch"] and r8["hasTetra"] and not r8["mismatch"] and not js_err and not con_err),
                json.dumps({"mobile": r8, "jsErr": js_err, "conErr": con_err})
            )
    finally:
        srv.shutdown()

    print(f"\nSUMMARY: {passed} PASS / {failed} FAIL")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
