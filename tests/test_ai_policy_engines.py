#!/usr/bin/env python3
"""Comprehensive verification suite for Aperture World built-in ONNX AI engines.

Checks:
1. Contract & 1:1 Feature Parity:
   - Node parity test comparing engine/ai-policy-engine.js against aperture-style-lab reference
     extractors (68D aw_160x120_v1 and 36D aw_hd_diag_v1), max_err < 1e-6.
   - Bundled model SHA-256 verification against manifests + Python ONNXRuntime finite check.
2. Real Browser Worker ONNX Inference & Python Parity:
   - Loads index.html over local COOP/COEP HTTP server in Chrome.
   - Runs predictStylePortrait & predictHdPolicy via ai-worker.js WASM.
   - Checks source === 'onnx', shapes (40 / 15), parity vs Python ORT (< 1e-3), and cache hit.
3. HD Policy Integration & Safety Rails:
   - analyzePhotoForAiFusionAsync returns policySource === 'onnx' and all 15 params + glassesProtect=85.
   - applyAiFusionRec populates AI_NR, AI_HD, AI_HD.partDetail, and S.g.{sharp,clarity,nrCol,nrLum}.
   - Unit checks for P0-1, P0-6, oversharpen >= 45 attenuation, glassesProtect preservation.
4. Portrait Style ('인물 화사') End-to-End (Desktop + Mobile 390x844):
   - applyAiStylePreset('portrait') applies global + HSL + Curve and syncs DOM sliders.
   - #aiStyleStrIn sweep (0%, 50%, 100%) + 20-step rAF drag perf gate (<=16ms work, 0 LT, 0 allocs).
   - Undo/Redo preserves targetHsl & targetCurve and keeps slider scaling working.
   - Autosave & reload round-trip preserves portrait ONNX state & scaling.
   - Mobile 390x844: .aiStyleGrid 1-line horizontal swipe strip, .has-edit dots ON/OFF, 0 errors.
5. Missing Model / Manifest 404 Fallback:
   - Graceful heuristic fallback with 0 page errors for both HD policy and portrait style.
6. NaN / Infinity / Wrong-Shape / Timeout Defense:
   - All 4 fault modes fall back cleanly to heuristic with zero non-finite values in state.
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
GOLDEN_FIXTURE = REPO / "tests" / "fixtures" / "ai_policy_golden_vectors.json"
LAB_CONTRACTS = REPO.parent / "aperture-style-lab" / "contracts"
HD_DIR = REPO / "models" / "ai-engines" / "hd_policy"
STYLE_DIR = REPO / "models" / "ai-engines" / "style_portrait"


def find_chrome() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return shutil.which("google-chrome") or shutil.which("chromium")


class CoopCoepHandler(http.server.SimpleHTTPRequestHandler):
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
    handler = functools.partial(CoopCoepHandler, directory=str(directory))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, f"http://127.0.0.1:{port}/index.html"


def make_synthetic_portrait(path: Path, width: int = 960, height: int = 720):
    img = Image.new("RGB", (width, height), (36, 44, 62))
    draw = ImageDraw.Draw(img)
    for y in range(0, height, 12):
        c = 34 + int(50 * (y / height))
        draw.rectangle([0, y, width, y + 12], fill=(c, c + 8, c + 22))
    # Bright background swatches (red/blue/green for rich 68D features)
    draw.rectangle([40, 60, 220, 260], fill=(210, 58, 52))
    draw.rectangle([width - 220, 60, width - 40, 260], fill=(42, 108, 215))
    draw.rectangle([40, height - 220, 220, height - 40], fill=(55, 175, 88))
    # Portrait face oval + hair + eyes + lips
    cx, cy = width // 2, int(height * 0.48)
    rx, ry = int(width * 0.16), int(height * 0.25)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(216, 174, 150))
    draw.pieslice(
        [cx - int(rx * 1.08), cy - int(ry * 1.12), cx + int(rx * 1.08), cy],
        180,
        360,
        fill=(32, 24, 26),
    )
    for side in (-1, 1):
        ex = cx + side * int(rx * 0.38)
        ey = cy - int(ry * 0.14)
        er = max(8, int(rx * 0.14))
        draw.ellipse([ex - er, ey - er // 2, ex + er, ey + er // 2], fill=(244, 244, 246))
        draw.ellipse([ex - er // 2, ey - er // 2, ex + er // 2, ey + er // 2], fill=(44, 34, 30))
        draw.ellipse([ex - er // 6, ey - er // 3, ex + er // 6, ey], fill=(255, 255, 255))
    draw.ellipse(
        [cx - int(rx * 0.24), cy + int(ry * 0.35), cx + int(rx * 0.24), cy + int(ry * 0.50)],
        fill=(202, 62, 68),
    )
    draw.rectangle([cx - int(rx * 0.85), cy + int(ry * 0.85), cx + int(rx * 0.85), height - 1], fill=(184, 52, 60))
    draw.rectangle([cx - int(rx * 0.32), cy + int(ry * 0.85), cx + int(rx * 0.32), height - 1], fill=(48, 92, 182))
    # Subtle deterministic texture/noise for non-trivial HD diagnostics
    arr = np.asarray(img, dtype=np.int16)
    rng = np.random.default_rng(20261223)
    noise = rng.integers(-6, 7, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, "PNG")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_contract_and_model_checks():
    # Manifest SHA-256 + Python ORT sanity check
    hd_mf = json.loads((HD_DIR / "hd_policy_manifest.json").read_text(encoding="utf-8"))
    st_mf = json.loads((STYLE_DIR / "style_manifest.json").read_text(encoding="utf-8"))
    hd_onnx = HD_DIR / hd_mf["model"]["file"]
    st_onnx = STYLE_DIR / st_mf["model"]["file"]
    hd_sha = sha256_file(hd_onnx)
    st_sha = sha256_file(st_onnx)
    hd_sess = ort.InferenceSession(str(hd_onnx), providers=["CPUExecutionProvider"])
    st_sess = ort.InferenceSession(str(st_onnx), providers=["CPUExecutionProvider"])
    hd_out = hd_sess.run([hd_mf["output"]["name"]], {hd_mf["input"]["name"]: np.full((1, 36), 0.3, np.float32)})[0]
    st_out = st_sess.run([st_mf["output"]["name"]], {st_mf["input"]["name"]: np.full((1, 68), 0.3, np.float32)})[0]

    sha_ok = (
        hd_sha == hd_mf["model"]["sha256"]
        and st_sha == st_mf["model"]["sha256"]
        and hd_out.shape == (1, 15)
        and st_out.shape == (1, 40)
        and bool(np.all(np.isfinite(hd_out)))
        and bool(np.all(np.isfinite(st_out)))
    )

    # Feature extractor parity via Node against bundled golden vectors (+ optional external lab contracts)
    golden_node_script = """
const fs = require('fs');
const eng = require(process.argv[1]);
const fixture = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

function makeRgba(w, h, seed) {
  let s = seed;
  const rnd = () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
  const buf = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      buf[i] = Math.min(255, Math.max(0, Math.round(135 + 65 * Math.sin(x * 0.08) + (rnd() - 0.5) * 48)));
      buf[i+1] = Math.min(255, Math.max(0, Math.round(115 + 55 * Math.cos(y * 0.06) + (rnd() - 0.5) * 40)));
      buf[i+2] = Math.min(255, Math.max(0, Math.round(100 + 45 * Math.sin((x+y) * 0.05) + (rnd() - 0.5) * 35)));
      buf[i+3] = 255;
    }
  }
  return buf;
}

let maxStyleErr = 0;
let styleFeatures = [];
for (const c of fixture.style_contract.cases) {
  const fEng = eng.extractFeaturesFromRGBA(makeRgba(c.w, c.h, c.seed), c.w, c.h);
  if (fEng.length !== 68) throw new Error('style feature dim mismatch: ' + fEng.length);
  for (let i = 0; i < 68; i++) {
    if (!Number.isFinite(fEng[i])) throw new Error('non-finite style feature ' + i);
    maxStyleErr = Math.max(maxStyleErr, Math.abs(c.features68[i] - fEng[i]));
  }
  styleFeatures.push({ id: c.id, feat: Array.from(fEng) });
}

let maxHdErr = 0;
let hdFeatures = [];
for (const c of fixture.hd_contract.cases) {
  const hdEng = eng.extractHdFeaturesFromRGBA(makeRgba(c.w, c.h, c.seed), c.w, c.h, { iso: c.iso, faceBox: c.faceBox });
  if (hdEng.length !== 36) throw new Error('hd feature dim mismatch: ' + hdEng.length);
  for (let i = 0; i < 36; i++) {
    if (!Number.isFinite(hdEng[i])) throw new Error('non-finite hd feature ' + i);
    maxHdErr = Math.max(maxHdErr, Math.abs(c.features36[i] - hdEng[i]));
  }
  hdFeatures.push({ id: c.id, feat: Array.from(hdEng) });
}
console.log(JSON.stringify({ maxStyleErr, maxHdErr, styleCases: styleFeatures.length, hdCases: hdFeatures.length, styleFeatures, hdFeatures }));
"""
    lab_node_script = """
const refStyle = require(process.argv[1]);
const refHd = require(process.argv[2]);
const eng = require(process.argv[3]);

function makeRgba(w, h, seed) {
  let s = seed;
  const rnd = () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
  const buf = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      buf[i] = Math.min(255, Math.max(0, Math.round(135 + 65 * Math.sin(x * 0.08) + (rnd() - 0.5) * 48)));
      buf[i+1] = Math.min(255, Math.max(0, Math.round(115 + 55 * Math.cos(y * 0.06) + (rnd() - 0.5) * 40)));
      buf[i+2] = Math.min(255, Math.max(0, Math.round(100 + 45 * Math.sin((x+y) * 0.05) + (rnd() - 0.5) * 35)));
      buf[i+3] = 255;
    }
  }
  return buf;
}

const sBuf = makeRgba(160, 120, 101);
const fRef = refStyle.extractFeaturesFromRGBA(sBuf, 160, 120);
const fEng = eng.extractFeaturesFromRGBA(sBuf, 160, 120);
let maxStyleErr = 0;
for (let i = 0; i < 68; i++) maxStyleErr = Math.max(maxStyleErr, Math.abs(fRef[i] - fEng[i]));

let maxHdErr = 0;
for (const [w, h, fb, iso] of [
  [320, 240, null, 0],
  [800, 600, [200, 100, 420, 340], 3200],
  [1280, 960, null, 6400]
]) {
  const hBuf = makeRgba(w, h, w * 7 + h);
  const hdRef = refHd.extractHdFeaturesFromRGBA(hBuf, w, h, { iso, faceBox: fb });
  const hdEng = eng.extractHdFeaturesFromRGBA(hBuf, w, h, { iso, faceBox: fb });
  for (let i = 0; i < 36; i++) maxHdErr = Math.max(maxHdErr, Math.abs(hdRef[i] - hdEng[i]));
}
console.log(JSON.stringify({ labStyleErr: maxStyleErr, labHdErr: maxHdErr }));
"""
    parity_ok = False
    parity_detail = ""
    eng_js = REPO / "engine" / "ai-policy-engine.js"
    if GOLDEN_FIXTURE.is_file():
        fixture = json.loads(GOLDEN_FIXTURE.read_text(encoding="utf-8"))
        out = subprocess.check_output(
            ["node", "-e", golden_node_script, str(eng_js), str(GOLDEN_FIXTURE)],
            text=True,
        ).strip()
        data = json.loads(out)
        max_ort_style_err = 0.0
        for case, got in zip(fixture["style_contract"]["cases"], data["styleFeatures"]):
            py_o = st_sess.run(
                [st_mf["output"]["name"]],
                {st_mf["input"]["name"]: np.array([got["feat"]], dtype=np.float32)},
            )[0][0]
            max_ort_style_err = max(max_ort_style_err, float(np.max(np.abs(py_o - np.array(case["ortOutput40"], dtype=np.float32)))))
        max_ort_hd_err = 0.0
        for case, got in zip(fixture["hd_contract"]["cases"], data["hdFeatures"]):
            py_o = hd_sess.run(
                [hd_mf["output"]["name"]],
                {hd_mf["input"]["name"]: np.array([got["feat"]], dtype=np.float32)},
            )[0][0]
            max_ort_hd_err = max(max_ort_hd_err, float(np.max(np.abs(py_o - np.array(case["ortOutput15"], dtype=np.float32)))))

        summary = {
            "source": "golden_fixture",
            "styleCases": data["styleCases"],
            "hdCases": data["hdCases"],
            "maxStyleErr": data["maxStyleErr"],
            "maxHdErr": data["maxHdErr"],
            "maxOrtStyleErr": round(max_ort_style_err, 8),
            "maxOrtHdErr": round(max_ort_hd_err, 8),
        }
        parity_ok = (
            fixture["style_contract"]["feature_spec"] == st_mf["input"]["feature_spec"]
            and fixture["hd_contract"]["feature_spec"] == hd_mf["input"]["feature_spec"]
            and fixture["style_contract"]["model_sha256"] == st_sha
            and fixture["hd_contract"]["model_sha256"] == hd_sha
            and data["maxStyleErr"] < 1e-6
            and data["maxHdErr"] < 1e-6
            and max_ort_style_err < 1e-5
            and max_ort_hd_err < 1e-5
        )
        # Optional live cross-check if sibling aperture-style-lab is also present
        ref_style = LAB_CONTRACTS / "reference_feature_extractor.js"
        ref_hd = LAB_CONTRACTS / "reference_hd_feature_extractor.js"
        if ref_style.is_file() and ref_hd.is_file():
            lab_out = json.loads(
                subprocess.check_output(
                    ["node", "-e", lab_node_script, str(ref_style), str(ref_hd), str(eng_js)],
                    text=True,
                ).strip()
            )
            summary.update(lab_out)
            parity_ok = parity_ok and lab_out["labStyleErr"] < 1e-6 and lab_out["labHdErr"] < 1e-6
        parity_detail = json.dumps(summary)
    else:
        parity_detail = f"golden fixture not found at {GOLDEN_FIXTURE}"

    return parity_ok, parity_detail, sha_ok, f"hdSha={hd_sha[:12]} stSha={st_sha[:12]} hdShape={list(hd_out.shape)} stShape={list(st_out.shape)}", hd_sess, st_sess, hd_mf, st_mf


def main() -> int:
    passed = 0
    failed = 0

    def record(name: str, ok: bool, detail: str = ""):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""), flush=True)
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""), flush=True)

    # [1] Contract parity & SHA-256 + Python ORT
    p_ok, p_det, s_ok, s_det, hd_sess, st_sess, hd_mf, st_mf = run_contract_and_model_checks()
    record("[1a] JS vs bundled golden 68D & 36D feature & ORT parity (<1e-6)", p_ok, p_det)
    record("[1b] Bundled ONNX SHA-256 matches manifests & Python ORT finite", s_ok, s_det)

    chrome = find_chrome()
    with tempfile.TemporaryDirectory(prefix="aw_policy_test_") as td:
        tmp_img = Path(td) / "portrait_policy_test.png"
        make_synthetic_portrait(tmp_img, 960, 720)
        httpd, url = start_server(REPO)
        try:
            with sync_playwright() as pw:
                launch_kw = {"headless": True, "args": ["--enable-unsafe-webgpu", "--ignore-gpu-blocklist"]}
                if chrome:
                    launch_kw["executable_path"] = chrome
                browser = pw.chromium.launch(**launch_kw)

                # ================= DESKTOP (1440x900) =================
                ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                page = ctx.new_page()
                page_errors: list[str] = []
                console_errors: list[str] = []
                page.on("pageerror", lambda e: page_errors.append(str(e)))
                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

                page.goto(url, wait_until="load", timeout=30000)
                page.wait_for_function(
                    "() => !!(window.__AW_TEST__ && window.AWEngine?.AiPolicyEngine && window.AWEngine?.ColorTools && window.AWEngine?.Diagnostics)",
                    timeout=20000,
                )
                page.locator("#photos").set_input_files(str(tmp_img))
                page.wait_for_function(
                    "() => { const T = window.__AW_TEST__; return !T.busy && T.S.photos.length === 1 && !T.S.photos[0].sample && T.preview.width > 100; }",
                    timeout=20000,
                )
                page.wait_for_timeout(200)

                # [2] Real Browser Worker ONNX inference, parity vs Python ORT, and cache hit
                worker_res = page.evaluate("""async () => {
                    const T = window.__AW_TEST__;
                    const PE = window.AWEngine.AiPolicyEngine;
                    const p = T.photo();
                    const img = p.img || T.preview;
                    PE.clearCache();
                    const before = PE.getStatus().stats;
                    const s1 = await PE.predictStylePortrait(p, img);
                    const afterS1 = PE.getStatus().stats;
                    const s2 = await PE.predictStylePortrait(p, img);
                    const afterS2 = PE.getStatus().stats;

                    const h1 = await PE.predictHdPolicy(p, img, { iso: 800 });
                    const afterH1 = PE.getStatus().stats;
                    const h2 = await PE.predictHdPolicy(p, img, { iso: 800 });
                    const afterH2 = PE.getStatus().stats;
                    return {
                        sSource: s1.source,
                        sFallback: s1.fallbackReason,
                        sLen: s1.rawOutput ? s1.rawOutput.length : 0,
                        sFeat: s1.rawFeatures ? Array.from(s1.rawFeatures) : [],
                        sOut: s1.rawOutput ? Array.from(s1.rawOutput) : [],
                        sInferDelta: afterS1.styleInferCount - before.styleInferCount,
                        sInferDelta2: afterS2.styleInferCount - afterS1.styleInferCount,
                        sCacheHitDelta: afterS2.styleCacheHit - afterS1.styleCacheHit,
                        sCachedSource: s2.source,
                        hSource: h1.source,
                        hFallback: h1.fallbackReason,
                        hLen: h1.rawOutput ? h1.rawOutput.length : 0,
                        hFeat: h1.rawFeatures ? Array.from(h1.rawFeatures) : [],
                        hOut: h1.rawOutput ? Array.from(h1.rawOutput) : [],
                        hInferDelta: afterH1.hdInferCount - before.hdInferCount,
                        hInferDelta2: afterH2.hdInferCount - afterH1.hdInferCount,
                        hCacheHitDelta: afterH2.hdCacheHit - afterH1.hdCacheHit,
                        hCachedSource: h2.source,
                    };
                }""")
                st_max_err = 999.0
                hd_max_err = 999.0
                if worker_res["sLen"] == 40:
                    py_s = st_sess.run(
                        [st_mf["output"]["name"]],
                        {st_mf["input"]["name"]: np.array([worker_res["sFeat"]], dtype=np.float32)},
                    )[0][0]
                    st_max_err = float(np.max(np.abs(py_s - np.array(worker_res["sOut"], dtype=np.float32))))
                if worker_res["hLen"] == 15:
                    py_h = hd_sess.run(
                        [hd_mf["output"]["name"]],
                        {hd_mf["input"]["name"]: np.array([worker_res["hFeat"]], dtype=np.float32)},
                    )[0][0]
                    hd_max_err = float(np.max(np.abs(py_h - np.array(worker_res["hOut"], dtype=np.float32))))
                ok2 = (
                    worker_res["sSource"] == "onnx"
                    and worker_res["hSource"] == "onnx"
                    and worker_res["sLen"] == 40
                    and worker_res["hLen"] == 15
                    and st_max_err < 1e-3
                    and hd_max_err < 1e-3
                    and worker_res["sInferDelta"] == 1
                    and worker_res["sInferDelta2"] == 0
                    and worker_res["sCacheHitDelta"] >= 1
                    and worker_res["hInferDelta"] == 1
                    and worker_res["hInferDelta2"] == 0
                    and worker_res["hCacheHitDelta"] >= 1
                )
                record(
                    "[2] Browser Worker ONNX inference, Python ORT parity (<1e-3) & cache hit",
                    ok2,
                    f"style={worker_res['sSource']}({worker_res['sLen']},err={st_max_err:.6f},inf={worker_res['sInferDelta']}/{worker_res['sInferDelta2']},hit={worker_res['sCacheHitDelta']},fb={worker_res['sFallback']}) "
                    f"hd={worker_res['hSource']}({worker_res['hLen']},err={hd_max_err:.6f},inf={worker_res['hInferDelta']}/{worker_res['hInferDelta2']},hit={worker_res['hCacheHitDelta']},fb={worker_res['hFallback']})",
                )

                # [3] HD Policy integration & safety rails
                hd_res = page.evaluate("""async () => {
                    const T = window.__AW_TEST__;
                    const PE = window.AWEngine.AiPolicyEngine;
                    const D = window.AWEngine.Diagnostics;
                    const p = T.photo();
                    const img = p.img || T.preview;
                    const rec = await T.analyzePhotoForAiFusionAsync(img, p, { fbcnn: false, deblur: false, x4plus: false, scunet: false });
                    T.AI_FUSION.rec = rec;
                    T.applyAiFusionRec(false);

                    const pKeys = ['skinProt','skinHlf','eye','hair','eyebrow','lip','irisLift','bgCalm','glassesProtect'];
                    const dKeys = ['sharp','clarity','nrCol','nrLum'];
                    const appliedCheck = {
                        nr: T.AI_NR.strength === rec.nrStrength,
                        hd: T.AI_HD.strength === rec.hdStrength,
                        fg: T.AI_NR.fgRatio === rec.fgRatio,
                        glasses: T.AI_HD.partDetail.glassesProtect === 85,
                        pAllMatch: pKeys.every(k => T.AI_HD.partDetail[k] === rec.portraitParams[k]),
                        dAllMatch: dKeys.every(k => T.S.g[k] === rec.detailParams[k]),
                    };

                    // Safety rail unit checks
                    const mfDummy = {
                        output: {
                            keys: ['nrStrength','fgRatio','hdStrength','skinProt','skinHlf','eye','hair','sharp','clarity','eyebrow','lip','irisLift','bgCalm','nrCol','nrLum'],
                            ranges: { clarity: [-100, 100] },
                            safety_guards: { glassesProtect: 85 }
                        }
                    };
                    const p01 = PE.applyHdPolicyWithSafetyRails(
                        { runNr: true, hdStrength: 0 },
                        { axes: { noise: 60, noiseLum: 60, noiseChroma: 55, oversharpen: 0, defocus: 20, motionBlur: 0, jpegBlock: 0, resolution: 10, skinTextureLoss: 20, lowLight: 30 }, metrics: { maxDim: 1200, iso: 6400, sigL: 3, sigC: 3 } },
                        { nrStrength: 80, fgRatio: 70, hdStrength: 90, skinProt: 60, skinHlf: 75, eye: 70, hair: 70, sharp: 20, clarity: 5, eyebrow: 55, lip: 30, irisLift: 50, bgCalm: 60, nrCol: 40, nrLum: 35 },
                        mfDummy
                    );
                    const p06 = D.planRestorationRoute(
                        { axes: { noise: 10, noiseLum: 10, noiseChroma: 10, oversharpen: 0, defocus: 75, motionBlur: 15, jpegBlock: 0, resolution: 10, skinTextureLoss: 10, lowLight: 10 }, metrics: { maxDim: 1200 } },
                        { scaleMode: 'auto', hasDeblurModel: true, hasFbcnnModel: false, hasSpan2xModel: true }
                    );
                    const over = PE.applyHdPolicyWithSafetyRails(
                        { runNr: false, hdStrength: 30 },
                        { axes: { noise: 10, noiseLum: 10, noiseChroma: 10, oversharpen: 60, defocus: 30, motionBlur: 0, jpegBlock: 0, resolution: 10, skinTextureLoss: 10, lowLight: 10 }, metrics: { maxDim: 1200, iso: 100, sigL: 0.5, sigC: 0.5 } },
                        { nrStrength: 0, fgRatio: 50, hdStrength: 85, skinProt: 60, skinHlf: 75, eye: 90, hair: 90, sharp: 50, clarity: 40, eyebrow: 80, lip: 50, irisLift: 50, bgCalm: 50, nrCol: 20, nrLum: 15 },
                        mfDummy
                    );
                    return {
                        policySource: rec.policySource,
                        has15: Object.keys(rec.portraitParams || {}).length === 9 && Object.keys(rec.detailParams || {}).length === 4,
                        appliedCheck,
                        p01Hd: p01.hdStrength,
                        p01Glass: p01.portraitParams.glassesProtect,
                        p06RunDeblur: p06.runDeblur,
                        overClarity: over.detailParams.clarity,
                        overSharp: over.detailParams.sharp,
                        overEye: over.portraitParams.eye,
                        overHair: over.portraitParams.hair,
                        overGlass: over.portraitParams.glassesProtect,
                    };
                }""")
                ok3 = (
                    hd_res["policySource"] == "onnx"
                    and hd_res["has15"] is True
                    and all(hd_res["appliedCheck"].values())
                    and hd_res["p01Hd"] == 0
                    and hd_res["p01Glass"] == 85
                    and hd_res["p06RunDeblur"] is False
                    and hd_res["overClarity"] <= 0
                    and hd_res["overSharp"] <= 10
                    and hd_res["overEye"] < 90
                    and hd_res["overHair"] < 90
                    and hd_res["overGlass"] == 85
                )
                record("[3] HD policy integration (15 params) & safety rails (P0-1/P0-6/oversharpen/glasses)", ok3, json.dumps(hd_res))

                # [4a] Portrait style ('인물 화사') Desktop apply + DOM sync + intensity sweep + drag perf gate
                st_apply = page.evaluate("""async () => {
                    const T = window.__AW_TEST__;
                    T.clearAiStylePreset(true);
                    await T.applyAiStylePreset('portrait');
                    const st = T.AI_STYLE;
                    const g = T.ensureColorToolsState();
                    const CT = window.AWEngine.ColorTools;
                    const hasHsl = CT.hasHsl(g.hsl);
                    const hasCurve = CT.hasCurve(g.curve);
                    const globalNonZero = ['exp','con','high','shad','white','black','temp','tint','vib','sat','clarity','sharp','vig'].some(k => Math.abs(g[k] || 0) > 0);
                    const domCheck = {
                        expDom: Number(document.querySelector('input[data-bind="g.exp"]')?.value),
                        expVal: g.exp,
                        hslHDom: Number(document.getElementById('hslHueIn')?.value),
                        hslHVal: g.hsl.h[0],
                        curveHlDom: Number(document.getElementById('curveHlIn')?.value),
                        curveHlVal: g.curve.hl,
                    };
                    // Sweep 0%, 50%, 100%
                    const slider = document.getElementById('aiStyleStrIn');
                    const beforeInfer = window.AWEngine.AiPolicyEngine.getStatus().stats.styleInferCount;
                    const sweep = {};
                    for (const pct of [0, 50, 100]) {
                        slider.value = String(pct);
                        slider.dispatchEvent(new Event('input', { bubbles: true }));
                        sweep[pct] = {
                            con: g.con,
                            hslSRed: g.hsl.s[0],
                            curveHl: g.curve.hl,
                            domCurveHl: Number(document.getElementById('curveHlIn')?.value),
                            domExp: Number(document.querySelector('input[data-bind="g.exp"]')?.value),
                        };
                    }
                    // Restore to 80% for drag perf test
                    slider.value = '80';
                    slider.dispatchEvent(new Event('input', { bubbles: true }));
                    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));

                    // 20-step rAF drag perf gate
                    const longTasksRaw = [];
                    let po = null;
                    if (typeof PerformanceObserver === 'function') {
                        po = new PerformanceObserver(list => {
                            for (const e of list.getEntries()) {
                                if (e.duration > 50) longTasksRaw.push({ d: e.duration, s: e.startTime });
                            }
                        });
                        try { po.observe({ type: 'longtask', buffered: false }); } catch {}
                    }
                    // Detect software-rendered WebGL (SwiftShader / llvmpipe / unavailable)
                    let gpuRenderer = '';
                    let isSoftwareGpu = true;
                    try {
                        const tc = document.createElement('canvas');
                        const gl = tc.getContext('webgl2') || tc.getContext('webgl');
                        if (gl) {
                            const dbg = gl.getExtension('WEBGL_debug_renderer_info');
                            gpuRenderer = String(dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) || '');
                            isSoftwareGpu = /swiftshader|llvmpipe|software|mesa offscreen/i.test(gpuRenderer);
                        }
                        tc.width = tc.height = 1;
                    } catch {}

                    slider.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, cancelable: true }));
                    slider.value = '50';
                    slider.dispatchEvent(new Event('input', { bubbles: true }));
                    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                    await new Promise(r => setTimeout(r, 60));
                    longTasksRaw.length = 0;
                    const tStart = performance.now();
                    window.AWEngine.BufferPool.beginDragTracking();
                    const inputTimes = [];
                    const workTimes = [];
                    for (let i = 0; i < 20; i++) {
                        const v = Math.round((i / 19) * 100);
                        window.__AW_LAST_DRAG_MS = 0;
                        const t0 = performance.now();
                        slider.value = String(v);
                        slider.dispatchEvent(new Event('input', { bubbles: true }));
                        const inpMs = performance.now() - t0;
                        await new Promise(r => requestAnimationFrame(r));
                        inputTimes.push(inpMs);
                        workTimes.push(inpMs + (window.__AW_LAST_DRAG_MS || 0));
                    }
                    const tEnd = performance.now();
                    const bp = window.AWEngine.BufferPool.endDragTracking();
                    await new Promise(r => setTimeout(r, 40));
                    const longTasks = longTasksRaw.filter(x => x.s >= tStart - 2 && x.s <= tEnd + 2);
                    window.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, cancelable: true }));
                    await new Promise(r => requestAnimationFrame(r));
                    if (po) po.disconnect();
                    const afterInfer = window.AWEngine.AiPolicyEngine.getStatus().stats.styleInferCount;
                    const avgInput = inputTimes.reduce((a, b) => a + b, 0) / inputTimes.length;
                    const avgWork = workTimes.reduce((a, b) => a + b, 0) / workTimes.length;
                    return {
                        active: st.active,
                        engineSource: st.engineSource,
                        hasHsl,
                        hasCurve,
                        globalNonZero,
                        domCheck,
                        sweep,
                        inferDeltaDuringDrag: afterInfer - beforeInfer,
                        avgInputMs: Math.round(avgInput * 100) / 100,
                        avgWorkMs: Math.round(avgWork * 100) / 100,
                        longTasks: longTasks.length,
                        dragCanvasAllocs: bp.dragCanvasAllocs,
                        dragTypedAllocs: bp.dragTypedAllocs,
                        isSoftwareGpu,
                        gpuRenderer,
                    };
                }""")
                dom_synced = (
                    st_apply["domCheck"]["expDom"] == st_apply["domCheck"]["expVal"]
                    and st_apply["domCheck"]["hslHDom"] == st_apply["domCheck"]["hslHVal"]
                    and st_apply["domCheck"]["curveHlDom"] == st_apply["domCheck"]["curveHlVal"]
                )
                sweep_ok = (
                    st_apply["sweep"]["0"]["con"] == 0
                    and st_apply["sweep"]["0"]["hslSRed"] == 0
                    and st_apply["sweep"]["0"]["curveHl"] == 0
                    and st_apply["sweep"]["100"]["domCurveHl"] == st_apply["sweep"]["100"]["curveHl"]
                    and (
                        abs(st_apply["sweep"]["50"]["curveHl"] - st_apply["sweep"]["100"]["curveHl"] * 0.5) <= 1.0
                        or abs(st_apply["sweep"]["50"]["con"] - st_apply["sweep"]["100"]["con"] * 0.5) <= 1.0
                    )
                )
                max_work = 45.0 if st_apply["isSoftwareGpu"] else 16.0
                ok4a = (
                    st_apply["active"] == "portrait"
                    and st_apply["engineSource"] == "onnx"
                    and st_apply["hasHsl"] is True
                    and st_apply["hasCurve"] is True
                    and st_apply["globalNonZero"] is True
                    and dom_synced
                    and sweep_ok
                    and st_apply["inferDeltaDuringDrag"] == 0
                    and st_apply["avgInputMs"] <= 4.0
                    and st_apply["avgWorkMs"] <= max_work
                    and (st_apply["isSoftwareGpu"] or st_apply["longTasks"] == 0)
                    and st_apply["dragCanvasAllocs"] == 0
                    and st_apply["dragTypedAllocs"] == 0
                )
                record("[4a] Portrait ONNX preset apply, DOM sync, 0/50/100% sweep & drag gate", ok4a, json.dumps(st_apply))

                # [4b] Undo / Redo round-trip (note: drag checkpoint may exist, so undo until cleared or test clean click->undo->redo)
                ur_res = page.evaluate("""async () => {
                    const T = window.__AW_TEST__;
                    T.clearAiStylePreset(true);
                    await new Promise(r => setTimeout(r, 800));
                    await T.applyAiStylePreset('portrait');
                    const onState = {
                        active: T.AI_STYLE.active,
                        src: T.AI_STYLE.engineSource,
                        hasTargetHsl: !!T.AI_STYLE.targetHsl,
                        hasTargetCurve: !!T.AI_STYLE.targetCurve,
                        curveHl: T.S.g.curve.hl,
                        hslS0: T.S.g.hsl.s[0],
                    };
                    // 1 Undo must revert the single applyAiStylePreset('portrait') click
                    document.querySelector('[data-act="undo"]').click();
                    const afterUndo = {
                        active: T.AI_STYLE.active,
                        hasHsl: window.AWEngine.ColorTools.hasHsl(T.S.g.hsl),
                        hasCurve: window.AWEngine.ColorTools.hasCurve(T.S.g.curve),
                        exp: T.S.g.exp,
                        con: T.S.g.con,
                    };
                    // 1 Redo must restore portrait ONNX + targetHsl + targetCurve
                    document.querySelector('[data-act="redo"]').click();
                    const afterRedo = {
                        active: T.AI_STYLE.active,
                        src: T.AI_STYLE.engineSource,
                        hasTargetHsl: !!T.AI_STYLE.targetHsl,
                        hasTargetCurve: !!T.AI_STYLE.targetCurve,
                        curveHl: T.S.g.curve.hl,
                        hslS0: T.S.g.hsl.s[0],
                    };
                    const sl = document.getElementById('aiStyleStrIn');
                    sl.value = '0'; sl.dispatchEvent(new Event('input', { bubbles: true }));
                    const zeroAfterRedo = { curveHl: T.S.g.curve.hl, hslS0: T.S.g.hsl.s[0] };
                    sl.value = '100'; sl.dispatchEvent(new Event('input', { bubbles: true }));
                    const fullAfterRedo = { curveHl: T.S.g.curve.hl, hslS0: T.S.g.hsl.s[0] };
                    return { onState, afterUndo, afterRedo, zeroAfterRedo, fullAfterRedo };
                }""")
                ok4b = (
                    ur_res["onState"]["active"] == "portrait"
                    and ur_res["onState"]["src"] == "onnx"
                    and ur_res["afterUndo"]["active"] == ""
                    and ur_res["afterUndo"]["hasHsl"] is False
                    and ur_res["afterUndo"]["hasCurve"] is False
                    and ur_res["afterRedo"]["active"] == "portrait"
                    and ur_res["afterRedo"]["hasTargetHsl"] is True
                    and ur_res["afterRedo"]["hasTargetCurve"] is True
                    and ur_res["afterRedo"]["curveHl"] == ur_res["onState"]["curveHl"]
                    and ur_res["zeroAfterRedo"]["curveHl"] == 0
                    and ur_res["zeroAfterRedo"]["hslS0"] == 0
                    and (ur_res["fullAfterRedo"]["curveHl"] != 0 or ur_res["fullAfterRedo"]["hslS0"] != 0)
                )
                record("[4b] Portrait ONNX single-step Undo/Redo preserves targetHsl/targetCurve & scaling", ok4b, json.dumps(ur_res))

                # [4c] Autosave & reload round-trip
                pre_save = page.evaluate("""async () => {
                    const T = window.__AW_TEST__;
                    await T.saveSessionSnapshot(false);
                    T.saveSessionMetaSync();
                    return {
                        active: T.AI_STYLE.active,
                        src: T.AI_STYLE.engineSource,
                        hasHsl: !!T.AI_STYLE.targetHsl,
                        hasCurve: !!T.AI_STYLE.targetCurve,
                        curveHl: T.S.g.curve.hl,
                        hslS0: T.S.g.hsl.s[0],
                    };
                }""")
                page.reload(wait_until="load", timeout=30000)
                page.wait_for_selector("#sessRestoreGo", timeout=15000)
                page.locator("#sessRestoreGo").click()
                page.wait_for_function(
                    "() => { const T = window.__AW_TEST__; return !T.busy && T.S.photos.length === 1 && !T.S.photos[0].sample && T.AI_STYLE.active === 'portrait'; }",
                    timeout=20000,
                )
                page.wait_for_timeout(300)
                post_save = page.evaluate("""() => {
                    const T = window.__AW_TEST__;
                    const sl = document.getElementById('aiStyleStrIn');
                    const init = {
                        active: T.AI_STYLE.active,
                        src: T.AI_STYLE.engineSource,
                        hasHsl: !!T.AI_STYLE.targetHsl,
                        hasCurve: !!T.AI_STYLE.targetCurve,
                        curveHl: T.S.g.curve.hl,
                        hslS0: T.S.g.hsl.s[0],
                    };
                    sl.value = '0'; sl.dispatchEvent(new Event('input', { bubbles: true }));
                    const zero = { curveHl: T.S.g.curve.hl, hslS0: T.S.g.hsl.s[0] };
                    sl.value = '100'; sl.dispatchEvent(new Event('input', { bubbles: true }));
                    const full = { curveHl: T.S.g.curve.hl, hslS0: T.S.g.hsl.s[0] };
                    return { init, zero, full };
                }""")
                ok4c = (
                    post_save["init"]["active"] == "portrait"
                    and post_save["init"]["src"] == "onnx"
                    and post_save["init"]["hasHsl"] is True
                    and post_save["init"]["hasCurve"] is True
                    and post_save["init"]["curveHl"] == pre_save["curveHl"]
                    and post_save["zero"]["curveHl"] == 0
                    and post_save["zero"]["hslS0"] == 0
                    and (post_save["full"]["curveHl"] != 0 or post_save["full"]["hslS0"] != 0)
                )
                record("[4c] Autosave & reload round-trip preserves portrait ONNX targets & scaling", ok4c, f"pre={pre_save} post={post_save}")

                # [5] Missing model / manifest 404 fallback
                fb_err_start = len(console_errors)
                fb_res = page.evaluate("""async () => {
                    const T = window.__AW_TEST__;
                    const PE = window.AWEngine.AiPolicyEngine;
                    T.clearAiStylePreset(true);
                    PE.configure({
                        hdPolicyManifestUrl: './models/ai-engines/missing_hd.json',
                        stylePortraitManifestUrl: './models/ai-engines/missing_style.json',
                    });
                    const p = T.photo();
                    const img = p.img || T.preview;
                    const rec = await T.analyzePhotoForAiFusionAsync(img, p, { fbcnn: false, deblur: false, x4plus: false, scunet: false });
                    await T.applyAiStylePreset('portrait');
                    const styleState = {
                        active: T.AI_STYLE.active,
                        src: T.AI_STYLE.engineSource,
                        fallbackReason: T.AI_STYLE.fallbackReason,
                        exp: T.S.g.exp,
                        hasHsl: window.AWEngine.ColorTools.hasHsl(T.S.g.hsl),
                        hasCurve: window.AWEngine.ColorTools.hasCurve(T.S.g.curve),
                    };
                    // Reset back to defaults
                    PE.configure({
                        hdPolicyManifestUrl: './models/ai-engines/hd_policy/hd_policy_manifest.json',
                        stylePortraitManifestUrl: './models/ai-engines/style_portrait/style_manifest.json',
                    });
                    return {
                        hdPolicySource: rec.policySource,
                        hdRouteOk: !!(rec.route && rec.route.routeSummary),
                        styleState,
                    };
                }""")
                ok5 = (
                    fb_res["hdPolicySource"] == "heuristic"
                    and fb_res["hdRouteOk"] is True
                    and fb_res["styleState"]["active"] == "portrait"
                    and fb_res["styleState"]["src"] == "heuristic"
                    and fb_res["styleState"]["hasHsl"] is False
                    and fb_res["styleState"]["hasCurve"] is False
                )
                record("[5] Missing manifest 404 safely falls back to heuristics (0 page errors)", ok5, json.dumps(fb_res))

                # [6] NaN / Infinity / Wrong-Shape / Timeout defense
                fault_res = page.evaluate("""async () => {
                    const T = window.__AW_TEST__;
                    const PE = window.AWEngine.AiPolicyEngine;
                    const p = T.photo();
                    const img = p.img || T.preview;
                    const cases = [
                        { name: 'nan', fn: ({ manifest }) => new Float32Array(manifest.output.keys.length).fill(NaN) },
                        { name: 'inf', fn: ({ manifest }) => new Float32Array(manifest.output.keys.length).fill(Infinity) },
                        { name: 'shape', fn: () => new Float32Array([1, 2, 3]) },
                        { name: 'timeout', fn: ({ manifest }) => new Promise(r => setTimeout(() => r(new Float32Array(manifest.output.keys.length).fill(10)), 250)) },
                    ];
                    const out = {};
                    for (const c of cases) {
                        PE.configure({ inferFn: c.fn, timeoutMs: 80 });
                        const s = await PE.predictStylePortrait(p, img);
                        const h = await PE.predictHdPolicy(p, img, { iso: 800 });
                        out[c.name] = {
                            sSource: s.source, sReason: s.fallbackReason,
                            hSource: h.source, hReason: h.fallbackReason,
                        };
                    }
                    PE.configure({ inferFn: null, timeoutMs: 4000 });
                    const finiteOk = ['exp','con','high','shad','white','black','temp','tint','vib','sat','clarity','sharp','vig']
                        .every(k => Number.isFinite(T.S.g[k]))
                        && Number.isFinite(T.AI_NR.strength)
                        && Number.isFinite(T.AI_HD.strength);
                    return { out, finiteOk };
                }""")
                ok6 = fault_res["finiteOk"] is True and all(
                    v["sSource"] == "heuristic" and v["hSource"] == "heuristic"
                    for v in fault_res["out"].values()
                )
                record("[6] NaN / Infinity / wrong-shape / timeout defense falls back cleanly", ok6, json.dumps(fault_res))

                # Ignore expected 404 console logs generated during [5] missing-manifest test
                unexpected_console = [
                    e for e in (console_errors[:fb_err_start] + [x for x in console_errors[fb_err_start:] if "404" not in x and "missing_" not in x])
                    if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e
                ]
                record("[7a] Desktop zero page errors & zero unexpected console errors", len(page_errors) == 0 and len(unexpected_console) == 0, f"pageErr={page_errors[:3]} conErr={unexpected_console[:3]}")
                ctx.close()

                # ================= MOBILE (390x844) =================
                mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
                mpage = mctx.new_page()
                m_page_err: list[str] = []
                m_con_err: list[str] = []
                mpage.on("pageerror", lambda e: m_page_err.append(str(e)))
                mpage.on("console", lambda m: m_con_err.append(m.text) if m.type == "error" else None)

                mpage.goto(url, wait_until="load", timeout=30000)
                mpage.wait_for_selector("#mobToolDock", timeout=15000)
                if mpage.locator("#onboardToast [data-ob]").count():
                    try:
                        mpage.locator('#onboardToast [data-ob="skip"]').click(timeout=1000)
                    except Exception:
                        pass
                mpage.locator("#photos").set_input_files(str(tmp_img))
                mpage.wait_for_function(
                    "() => { const T = window.__AW_TEST__; return !T.busy && T.S.photos.length === 1 && !T.S.photos[0].sample && T.preview.width > 100; }",
                    timeout=20000,
                )
                mpage.wait_for_timeout(400)
                mpage.locator('[data-mob-card="qk-color"]').click()
                mpage.wait_for_selector(".aiStyleGrid", state="visible", timeout=5000)

                grid_style = mpage.evaluate("""() => {
                    const grid = document.querySelector('.aiStyleGrid');
                    const cs = grid ? getComputedStyle(grid) : null;
                    return { flexWrap: cs?.flexWrap || '', overflowX: cs?.overflowX || '' };
                }""")
                mpage.locator('.aiStyleCard[data-v="portrait"]').click()
                mpage.wait_for_function(
                    "() => window.__AW_TEST__?.AI_STYLE?.active === 'portrait' && window.__AW_TEST__?.AI_STYLE?.engineSource === 'onnx'",
                    timeout=10000,
                )
                mob_dots = mpage.evaluate("""() => {
                    const T = window.__AW_TEST__;
                    const cardColor = document.querySelector('[data-mob-card="qk-color"]');
                    const cardTone = document.querySelector('[data-mob-card="qk-tone"]');
                    const onDots = {
                        color: !!cardColor?.classList.contains('has-edit'),
                        tone: !!cardTone?.classList.contains('has-edit'),
                        src: T.AI_STYLE.engineSource,
                    };
                    T.clearAiStylePreset(true);
                    const offDots = {
                        color: !!document.querySelector('[data-mob-card="qk-color"]')?.classList.contains('has-edit'),
                        tone: !!document.querySelector('[data-mob-card="qk-tone"]')?.classList.contains('has-edit'),
                    };
                    return { onDots, offDots };
                }""")
                mob_info = { **grid_style, **mob_dots }
                m_unexpected = [e for e in m_con_err if "127.0.0.1:8799" not in e and "ERR_CONNECTION_REFUSED" not in e]
                ok_mob = (
                    mob_info["flexWrap"] == "nowrap"
                    and mob_info["overflowX"] in ("auto", "scroll")
                    and mob_info["onDots"]["src"] == "onnx"
                    and mob_info["onDots"]["color"] is True
                    and mob_info["onDots"]["tone"] is True
                    and mob_info["offDots"]["color"] is False
                    and mob_info["offDots"]["tone"] is False
                    and len(m_page_err) == 0
                    and len(m_unexpected) == 0
                )
                record("[7b] Mobile 390x844 1-line swipe strip, .has-edit green dots ON/OFF & 0 errors", ok_mob, f"{json.dumps(mob_info)} pageErr={m_page_err[:2]} conErr={m_unexpected[:2]}")
                mctx.close()
                browser.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    print(f"\nAI Policy Engines Suite: {passed}/{passed + failed} PASS")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
