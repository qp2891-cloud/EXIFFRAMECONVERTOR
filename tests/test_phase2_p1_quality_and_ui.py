"""Phase 2 verification suite: P1 quality/ROI/fallback/layout + P2 cleanup.

Checks:
[1/8] 19-part SegFormer mid-range ROI padding (~2.4-2.6x) & auto 6-class fallback (anti-reversal) + cache stability.
[2/8] Low-light gamma lift (+gamma) & full-frame horizontal mirror (fullFlip) face detection assist.
[3/8] P1-05 face shadow blackAnchor (pure black stays 0, dark skin lifts) & Stage 1 order (StageLight -> FaceShadow).
[4/8] P1-01 GPU<->CPU AI fusion parity across portrait/ultra/natural & P1-02 >2050px resolution-proportional stride parity.
[5/8] P1-03/P1-04/P1-14 Stage 1 analysis source, clearAiStylePreset manual HSL/Curve preservation, batchSyncAll strips strokes.
[6/8] P1-11 Desktop header 3-col/flex zero overflow & zero overlap (1440/1280/1100/900/840 x single/cull/gif) & .cols .btn wrap.
[7/8] P1-12 Mobile 390x844 #mobTopBar zero overflow, #mobRawBadge vs #mobTrayCtxPill non-overlap, #awUpdateBar vs #toast non-overlap.
[8/8] P2-05 AW_VERSION sync (2.0.8 / 20261224b) & zero JS/console errors across Desktop & Mobile.
"""

import http.server
import json
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def main():
    passed = 0
    failed = 0

    def record(name, ok, detail=""):
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(APP_DIR), **kwargs)

        def end_headers(self):
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            super().end_headers()

        def do_POST(self):
            self.send_response(204)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/index.html"

    idx_src = (APP_DIR / "index.html").read_text(encoding="utf-8")
    vj = json.loads((APP_DIR / "version.json").read_text(encoding="utf-8"))
    js_err, con_err = [], []
    m_js_err, m_con_err = [], []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)

            # ===== DESKTOP =====
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda e: js_err.append(str(e)))
            page.on(
                "console",
                lambda m: con_err.append(m.text)
                if m.type == "error" and "favicon" not in m.text.lower()
                else None,
            )
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_function("() => !!window.__AW_TEST__ && !!window.AWEngine", timeout=20000)
            page.wait_for_timeout(300)

            # [1/8] 19-part SegFormer mid-range ROI + auto 6-class fallback + cache stability
            r1 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const W = 1200, H = 800;
              const img = document.createElement('canvas'); img.width = W; img.height = H;
              const g = img.getContext('2d');
              g.fillStyle = '#334455'; g.fillRect(0, 0, W, H);
              g.fillStyle = '#d4a38a'; g.beginPath(); g.ellipse(600, 320, 48, 60, 0, 0, Math.PI * 2); g.fill();

              const fb = { x: 0.46, y: 0.32, w: 0.08, h: 0.15 };
              const roi = T._computePortraitRoiRect(fb, W, H, false);

              // Mock 19-part SegFormer returning EMPTY skin (0 hits)
              T.AI_PARSE.enabled = true;
              T.AI_PARSE.fallback = false;
              T.AI_PARSE.session = {
                inputNames: ['pixel_values'],
                outputNames: ['logits'],
                async run() {
                  const ow = 64, oh = 64, olen = ow * oh;
                  const logits = new Float32Array(19 * olen);
                  for (let i = 0; i < olen; i++) logits[i] = 5; // all class 0 (bg)
                  return { logits: { dims: [1, 19, oh, ow], data: logits } };
                }
              };

              // Mock 6-class MediaPipe segmenter returning real skin mask
              const mkMask = (mw, mh, fn) => ({
                width: mw, height: mh,
                getAsFloat32Array() {
                  const a = new Float32Array(mw * mh);
                  for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) a[y * mw + x] = fn(x, y, mw, mh);
                  return a;
                },
                close() {}
              });
              T.setMcSegmenter({
                segment(src) {
                  const mw = 64, mh = 64;
                  const isSkin = (x, y) => Math.hypot((x - 32) / 10, (y - 26) / 12) <= 1 ? 0.92 : 0;
                  return {
                    confidenceMasks: [
                      mkMask(mw, mh, (x, y) => isSkin(x, y) > 0 ? 0.05 : 0.95), // bg
                      mkMask(mw, mh, () => 0),                                   // hair
                      mkMask(mw, mh, () => 0),                                   // bodySkin
                      mkMask(mw, mh, isSkin),                                    // faceSkin
                      mkMask(mw, mh, () => 0),                                   // clothes
                      mkMask(mw, mh, () => 0),                                   // others
                    ],
                    close() {}
                  };
                }
              });

              const mc = await T.computeMulticlassMasks(img, { faceBox: fb });
              let skinCnt = 0;
              for (let i = 0; i < mc.skin.length; i++) if (mc.skin[i] > 0.2) skinCnt++;
              const fallbackFlag = T.AI_PARSE.fallback;

              // Check ensureSharedMulticlassMasks preserves proFallback without re-running
              const pObj = { id: 88101, w: W, h: H, crop: { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100 }, cmMc: mc };
              const mcAgain = await T.ensureSharedMulticlassMasks(pObj, img, null);
              const cachedSame = (mcAgain === mc);

              // Sub-case B: hand/arm-only skin (skin>2000, eyes=0, brows=2, lips=0, nose=0, no face box) -> must fallback with segformer_no_face_parts
              T.AI_PARSE.fallback = false;
              T.AI_PARSE.session = {
                inputNames: ['pixel_values'],
                outputNames: ['logits'],
                async run() {
                  const ow = 128, oh = 128, olen = ow * oh;
                  const logits = new Float32Array(19 * olen);
                  for (let i = 0; i < olen; i++) logits[i] = 5;
                  for (let i = 0; i < 4000; i++) { logits[i] = -2; logits[1 * olen + i] = 8; }
                  for (let i = 0; i < 2; i++) { logits[i] = -2; logits[6 * olen + i] = 8; }
                  return { logits: { dims: [1, 19, oh, ow], data: logits } };
                }
              };
              const mcHandOnly = await T.computeMulticlassMasks(img, null);

              // Sub-case C: skin strictly OUTSIDE detected face box -> must fallback with segformer_skin_outside_face
              T.AI_PARSE.fallback = false;
              T.AI_PARSE.session = {
                inputNames: ['pixel_values'],
                outputNames: ['logits'],
                async run() {
                  const ow = 128, oh = 128, olen = ow * oh;
                  const logits = new Float32Array(19 * olen);
                  for (let i = 0; i < olen; i++) logits[i] = 5;
                  for (let y = 96; y < 126; y++) for (let x = 2; x < 34; x++) {
                    const idx = y * ow + x;
                    logits[idx] = -2; logits[1 * olen + idx] = 8;
                  }
                  return { logits: { dims: [1, 19, oh, ow], data: logits } };
                }
              };
              const mcOutside = await T.computeMulticlassMasks(img, { faceBox: fb });

              T.AI_PARSE.session = null;
              T.AI_PARSE.enabled = false;
              T.AI_PARSE.fallback = false;
              img.width = img.height = 1;
              return {
                roiW: roi?.sw || 0, roiH: roi?.sh || 0,
                roiRatioW: roi ? +(roi.sw / (fb.w * W)).toFixed(2) : 0,
                pro: mc?.pro, proFallback: !!mc?.proFallback, reason: mc?.fallbackReason || '',
                skinCnt, fallbackFlag, cachedSame,
                handFallback: !!(mcHandOnly && !mcHandOnly.pro && mcHandOnly.proFallback),
                handReason: mcHandOnly?.fallbackReason || '',
                outsideFallback: !!(mcOutside && !mcOutside.pro && mcOutside.proFallback),
                outsideReason: mcOutside?.fallbackReason || '',
              };
            }""")
            worker_src = (APP_DIR / "engine" / "ai-worker.js").read_text(encoding="utf-8")
            static_seg_wasm = (
                "const segProvider = forceProvider || 'wasm';" in worker_src
                and "const order=['wasm'];" in idx_src
            )
            r1_ok = (
                2.0 <= r1["roiRatioW"] <= 3.2
                and r1["pro"] is False
                and r1["proFallback"] is True
                and r1["reason"] == "segformer_low_skin"
                and r1["skinCnt"] > 50
                and r1["fallbackFlag"] is True
                and r1["cachedSame"] is True
                and r1["handFallback"] is True
                and r1["handReason"] == "segformer_no_face_parts"
                and r1["outsideFallback"] is True
                and r1["outsideReason"] == "segformer_skin_outside_face"
                and static_seg_wasm
            )
            record("[1/8] 19-part mid-range ROI & auto 6-class fallback", r1_ok, f"{r1}, staticSegWasm={static_seg_wasm}")

            # [2/8] Low-light gamma lift (+gamma) & fullFlip horizontal mirror face detection
            r2 = page.evaluate("""async () => {
              const T = window.__AW_TEST__;
              const W = 900, H = 600;
              const dark = document.createElement('canvas'); dark.width = W; dark.height = H;
              const dg = dark.getContext('2d');
              dg.fillStyle = '#08080c'; dg.fillRect(0, 0, W, H);
              // Very dim warm face (~rgb(36, 26, 20)) that gamma=0.52 lifts above 90!
              dg.fillStyle = '#241a14'; dg.beginPath(); dg.ellipse(450, 260, 75, 95, 0, 0, Math.PI * 2); dg.fill();

              const mkFace = (nx, ny, nw, nh) => {
                const pts = Array.from({ length: 478 }, (_, k) => {
                  const a = (k / 478) * Math.PI * 2;
                  return { x: nx + nw * (0.5 + 0.45 * Math.cos(a)), y: ny + nh * (0.5 + 0.45 * Math.sin(a)), z: 0 };
                });
                pts[10] = { x: nx + nw * 0.5, y: ny + nh * 0.06, z: 0 };
                pts[152] = { x: nx + nw * 0.5, y: ny + nh * 0.94, z: 0 };
                pts[33] = { x: nx + nw * 0.28, y: ny + nh * 0.40, z: 0 };
                pts[133] = { x: nx + nw * 0.40, y: ny + nh * 0.40, z: 0 };
                pts[362] = { x: nx + nw * 0.60, y: ny + nh * 0.40, z: 0 };
                pts[263] = { x: nx + nw * 0.72, y: ny + nh * 0.40, z: 0 };
                pts[4] = { x: nx + nw * 0.50, y: ny + nh * 0.58, z: 0 };
                pts[1] = { x: nx + nw * 0.50, y: ny + nh * 0.60, z: 0 };
                pts[0] = { x: nx + nw * 0.50, y: ny + nh * 0.74, z: 0 };
                pts[17] = { x: nx + nw * 0.50, y: ny + nh * 0.80, z: 0 };
                pts[61] = { x: nx + nw * 0.36, y: ny + nh * 0.76, z: 0 };
                pts[291] = { x: nx + nw * 0.64, y: ny + nh * 0.76, z: 0 };
                return pts;
              };

              // Case A: gamma lift detector (only fires when face luma boosted >= 75, past brightness(1.35) ~48!)
              T.setFaceLandmarker({
                detect(cvEl) {
                  const d = cvEl.getContext('2d').getImageData(Math.floor(cvEl.width / 2), Math.floor(cvEl.height * 0.43), 1, 1).data;
                  const lum = 0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2];
                  if (lum < 75) return { faceLandmarks: [] };
                  return { faceLandmarks: [mkFace(0.41, 0.27, 0.18, 0.32)] };
                }
              });
              const gammaLm = await T.detectFaceLandmarksSafe(dark, false);
              const gammaDiag = window.__AW_LAST_FACE_DETECT__;

              // Case B: fullFlip horizontal mirror (face is at x=0.18 in normal image -> x=0.82 when mirrored!)
              const off = document.createElement('canvas'); off.width = W; off.height = H;
              const og = off.getContext('2d');
              og.fillStyle = '#404854'; og.fillRect(0, 0, W, H);
              og.fillStyle = '#d4a38a'; og.beginPath(); og.ellipse(W * 0.18, H * 0.42, 65, 85, 0, 0, Math.PI * 2); og.fill();
              T.setFaceLandmarker({
                detect(cvEl) {
                  // Only succeed when face center is on the RIGHT side (x ~ 0.82), i.e., after fullFlip mirror!
                  const r = cvEl.getContext('2d').getImageData(Math.floor(cvEl.width * 0.82), Math.floor(cvEl.height * 0.42), 1, 1).data;
                  if (r[0] < 160) return { faceLandmarks: [] };
                  return { faceLandmarks: [mkFace(0.74, 0.28, 0.16, 0.28)] };
                }
              });
              const flipLm = await T.detectFaceLandmarksSafe(off, false);
              const flipDiag = window.__AW_LAST_FACE_DETECT__;
              const flipCx = flipLm ? (flipLm[4].x) : -1;
              const flipErrCx = flipCx >= 0 ? Math.abs(flipCx - 0.18) : 999;

              // Case C: 1:1 pixel-square zoom grid (sqTile*) detects 6% central face when landscape tiles fail, while rejecting left car grille
              const sqCanvas = document.createElement('canvas'); sqCanvas.width = 2000; sqCanvas.height = 1334;
              const sqg = sqCanvas.getContext('2d');
              sqg.fillStyle = '#c4c4c2'; sqg.fillRect(0, 0, 2000, 1334);
              sqg.fillStyle = '#2c2c2e'; sqg.fillRect(100, 560, 480, 420); // left gray car grille
              const gtCx = 0.53, gtCy = 0.52, gtW = 0.06, gtH = 0.11;
              sqg.fillStyle = '#d49e84';
              sqg.beginPath(); sqg.ellipse(gtCx * 2000, gtCy * 1334, (gtW * 2000) / 2, (gtH * 1334) / 2, 0, 0, Math.PI * 2); sqg.fill();
              const sqRes = T._detectFacesMultiScale({
                detect(cvEl) {
                  // Only succeed on 1:1 square zoom canvas (512x512)
                  if (cvEl.width !== cvEl.height) return { faceLandmarks: [] };
                  const w = cvEl.width, h = cvEl.height;
                  const d = cvEl.getContext('2d').getImageData(0, 0, w, h).data;
                  let x0 = w, y0 = h, x1 = -1, y1 = -1, cnt = 0;
                  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
                    const i = (y * w + x) * 4;
                    if (d[i] > 160 && d[i] > d[i+1] + 20 && d[i+1] > d[i+2] + 10) {
                      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; cnt++;
                    }
                  }
                  const faces = [];
                  // Emit fake car-grille face ONLY when the dark gray grille is visible in the upper-left area of the tile
                  const gpx = d[(Math.floor(h * 0.52) * w + Math.floor(w * 0.20)) * 4];
                  const gpy = d[(Math.floor(h * 0.52) * w + Math.floor(w * 0.20)) * 4 + 1];
                  const gpz = d[(Math.floor(h * 0.52) * w + Math.floor(w * 0.20)) * 4 + 2];
                  if (gpx < 80 && Math.abs(gpx - gpy) < 8 && Math.abs(gpy - gpz) < 8) {
                    faces.push(mkFace(0.08, 0.35, 0.24, 0.34));
                  }
                  if (cnt > 40 && x0 > 6 && x1 < w - 7 && y0 > 6 && y1 < h - 7) {
                    faces.push(mkFace(x0 / w, y0 / h, (x1 - x0 + 1) / w, (y1 - y0 + 1) / h));
                  }
                  return { faceLandmarks: faces };
                }
              }, sqCanvas, { allFaces: true });
              const sqBox = sqRes.boxes[0] || null;
              const sqErrCx = sqBox ? Math.abs((sqBox.x + sqBox.w * 0.5) - gtCx) : 999;
              const sqErrCy = sqBox ? Math.abs((sqBox.y + sqBox.h * 0.5) - gtCy) : 999;
              sqCanvas.width = sqCanvas.height = 1;

              dark.width = dark.height = 1; off.width = off.height = 1;
              return {
                gammaUsed: !!gammaDiag?.gammaUsed,
                gammaHit: gammaDiag?.hitPass || '',
                gammaFound: !!gammaLm,
                flipHit: flipDiag?.hitPass || '',
                flipCx: +flipCx.toFixed(4),
                flipErrCx: +flipErrCx.toFixed(4),
                sqCount: sqRes.boxes.length,
                sqHit: sqRes.diag?.hitPass || '',
                sqErrCx: +sqErrCx.toFixed(4),
                sqErrCy: +sqErrCy.toFixed(4),
                sqRejected: sqRes.diag?.rejected || 0,
              };
            }""")
            r2_ok = (
                r2["gammaUsed"] is True
                and r2["gammaHit"].endswith("+gamma")
                and r2["gammaFound"] is True
                and r2["flipHit"].startswith("fullFlip")
                and r2["flipErrCx"] < 0.02
                and r2["sqCount"] == 1
                and r2["sqHit"].startswith("sqTile")
                and r2["sqErrCx"] < 0.01
                and r2["sqErrCy"] < 0.01
                and r2["sqRejected"] >= 1
            )
            record("[2/8] Low-light +gamma & fullFlip mirror face assist", r2_ok, str(r2))

            # [3/8] P1-05 face shadow blackAnchor & Stage 1 order (StageLight -> FaceShadow)
            r3 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              const W = 200, H = 200;
              const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
              const g = cv.getContext('2d', { willReadFrequently: true });
              g.fillStyle = '#372a24'; g.fillRect(0, 0, W, H); // dark shaded skin
              g.fillStyle = '#000000'; g.fillRect(40, 40, 40, 40); // pure black anchor region
              g.fillStyle = '#e0b89e'; g.fillRect(120, 40, 50, 50); // lit cheek reference
              const m = document.createElement('canvas'); m.width = W; m.height = H;
              const mg = m.getContext('2d'); mg.fillStyle = '#fff'; mg.fillRect(0, 0, W, H);

              const blkBefore = Array.from(g.getImageData(60, 60, 1, 1).data).slice(0, 3);
              const skinBefore = Array.from(g.getImageData(20, 150, 1, 1).data).slice(0, 3);
              T.applyFaceShadowLift(g, W, H, m, 90, 20, 20);
              const blkAfter = Array.from(g.getImageData(60, 60, 1, 1).data).slice(0, 3);
              const skinAfter = Array.from(g.getImageData(20, 150, 1, 1).data).slice(0, 3);
              const luma = rgb => 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
              const skinLift = +(luma(skinAfter) - luma(skinBefore)).toFixed(1);
              cv.width = cv.height = 1; m.width = m.height = 1;
              return { blkBefore, blkAfter, skinBefore, skinAfter, skinLift };
            }""")
            s1_sync_idx = idx_src.find("function _renderStage1Into(")
            s1_sync_slice = idx_src[s1_sync_idx:s1_sync_idx + 2200]
            s1_order_sync = s1_sync_slice.find("applyStageLightRemoval(") < s1_sync_slice.find("applyFaceShadowLift(")
            s1_async_idx = idx_src.find("async function getGradedImageAsync(")
            s1_async_slice = idx_src[s1_async_idx:s1_async_idx + 5000]
            pos_sl_a = s1_async_slice.find("applyStageLightRemovalAsync(")
            pos_fl_a = s1_async_slice.find("applyFaceShadowLiftAsync(")
            s1_order_async = 0 <= pos_sl_a < pos_fl_a
            r3_ok = (
                r3["blkAfter"] == [0, 0, 0]
                and r3["skinLift"] >= 15.0
                and s1_order_sync
                and s1_order_async
            )
            record("[3/8] P1-05 blackAnchor & Stage 1 order (StageLight->FaceShadow)", r3_ok, f"{r3}, orderSync={s1_order_sync}, orderAsync={s1_order_async}")

            # [4/8] P1-01 GPU<->CPU fusion parity & P1-02 >2050px stride parity
            r4 = page.evaluate("""async () => {
              const GC = window.AWEngine.GpuCompositor;
              const PD = window.AWEngine.PortraitDetail;
              const PM = window.AWEngine.PortraitMasks;
              const T = window.__AW_TEST__;
              const W = 256, H = 256;
              const orig = document.createElement('canvas'); orig.width = W; orig.height = H;
              const og = orig.getContext('2d');
              og.fillStyle = '#405060'; og.fillRect(0, 0, W, H);
              og.fillStyle = '#c89882'; og.fillRect(60, 60, 120, 120);
              const nr = document.createElement('canvas'); nr.width = W; nr.height = H;
              const ng = nr.getContext('2d');
              ng.fillStyle = '#4a5a6e'; ng.fillRect(0, 0, W, H);
              ng.fillStyle = '#d4a892'; ng.fillRect(60, 60, 120, 120);
              const hd = document.createElement('canvas'); hd.width = W; hd.height = H;
              const hg = hd.getContext('2d');
              hg.fillStyle = '#526276'; hg.fillRect(0, 0, W, H);
              hg.fillStyle = '#e2b6a0'; hg.fillRect(60, 60, 120, 120);

              const mc = {
                w: 32, h: 32,
                skin: new Float32Array(1024).fill(0.8),
                hair: new Float32Array(1024).fill(0.1),
                bg: new Float32Array(1024).fill(0.1),
                clothes: new Float32Array(1024).fill(0),
                others: new Float32Array(1024).fill(0),
              };
              const pack = PM.buildRegionTextureRGBA(W, H, mc, null, null);
              const gpuAvail = GC.isAvailable();
              const modeDiffs = {};
              if (gpuAvail) {
                for (const mode of ['portrait', 'ultra', 'natural']) {
                  const gcCv = document.createElement('canvas'); gcCv.width = W; gcCv.height = H;
                  const gg = gcCv.getContext('2d'); gg.drawImage(orig, 0, 0);
                  GC.runFuse(gg, orig, nr, hd, W, H, pack, { nrStrength: 80, hdStrength: 75, fgRatio: 50, glassesProtect: 85, mode });

                  const cpCv = document.createElement('canvas'); cpCv.width = W; cpCv.height = H;
                  const cg = cpCv.getContext('2d'); cg.drawImage(orig, 0, 0);
                  const id = cg.getImageData(0, 0, W, H);
                  const nd = nr.getContext('2d').getImageData(0, 0, W, H).data;
                  const hdd = hd.getContext('2d').getImageData(0, 0, W, H).data;
                  PD.fuseYCrCb(id.data, nd, hdd, W, H, { nrStrength: 80, hdStrength: 75, fgRatio: 50, glassesProtect: 85, mode, mc, nrW: W, edgeAdaptiveDenoise: true });
                  cg.putImageData(id, 0, 0);

                  const a = gg.getImageData(120, 120, 1, 1).data;
                  const b = cg.getImageData(120, 120, 1, 1).data;
                  modeDiffs[mode] = Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2]));
                  gcCv.width = gcCv.height = 1; cpCv.width = cpCv.height = 1;
                }
              }

              // P1-02: >2050px sync vs async detail denoise stride parity (2400x1600 -> stride 1..2)
              const DW = 2400, DH = 1600;
              const dA = document.createElement('canvas'); dA.width = DW; dA.height = DH;
              const gA = dA.getContext('2d'); gA.fillStyle = '#556677'; gA.fillRect(0, 0, DW, DH);
              gA.fillStyle = '#ccaa88'; gA.fillRect(800, 400, 600, 600);
              const dB = document.createElement('canvas'); dB.width = DW; dB.height = DH;
              dB.getContext('2d').drawImage(dA, 0, 0);
              const gDet = { nrCol: 15, nrLum: 30, sharp: 35, clarity: 15, vig: 0 };
              T.applyDetailDenoise(gA, DW, DH, gDet);
              await T.applyDetailDenoiseAsync(dB.getContext('2d'), DW, DH, gDet);
              let detDiff = 0;
              for (const [x, y] of [[200, 200], [800, 400], [1100, 700], [2000, 1200]]) {
                const pA = gA.getImageData(x, y, 1, 1).data;
                const pB = dB.getContext('2d').getImageData(x, y, 1, 1).data;
                for (let c = 0; c < 3; c++) detDiff = Math.max(detDiff, Math.abs(pA[c] - pB[c]));
              }
              orig.width = orig.height = 1; nr.width = nr.height = 1; hd.width = hd.height = 1;
              dA.width = dA.height = 1; dB.width = dB.height = 1;
              return { gpuAvail, modeDiffs, detDiff };
            }""")
            diffs_ok = (not r4["gpuAvail"]) or all(v <= 4 for v in r4["modeDiffs"].values())
            r4_ok = diffs_ok and r4["detDiff"] <= 1
            record("[4/8] P1-01 GPU<->CPU parity & P1-02 >2050px stride parity", r4_ok, str(r4))

            # [5/8] P1-03 / P1-04 / P1-14
            r5 = page.evaluate("""() => {
              const T = window.__AW_TEST__;
              // P1-04: manual HSL & Curve preserved after applyAiStylePreset('warm') -> clearAiStylePreset()
              const ct = T.ensureColorToolsState();
              ct.hsl.h[0] = 25;
              ct.curve.hl = 18;
              const pMock = {
                id: 88201, name: 'p1.jpg', w: 300, h: 200,
                crop: { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100 },
                m: {}, original: {}, sources: {}, sample: true,
                stageLight: { on: true, castHue: 350, castRgb: [230, 50, 70], strength: 80, rimAmt: 0, blackDepth: 0, skinProt: 70, strokes: [{ id: 1, opacity: 80, pts: [{ x: 0.5, y: 0.5 }] }] },
              };
              const pMock2 = { id: 88202, name: 'p2.jpg', w: 300, h: 200, crop: { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100 }, m: {}, original: {}, sources: {}, sample: true };
              const raw = document.createElement('canvas'); raw.width = 300; raw.height = 200;
              const rg = raw.getContext('2d'); rg.fillStyle = '#cc2244'; rg.fillRect(0, 0, 300, 200);
              const s1 = T._getStage1AnalysisSource(pMock, raw, 240);
              const s1Changed = !!s1.owned;
              if (s1.owned && s1.img) s1.img.width = s1.img.height = 1;
              raw.width = raw.height = 1;

              // Test AI style preset clear preserves manual HSL & Curve
              const prevPhotos = T.S.photos.slice();
              const prevI = T.S.i;
              T.S.photos = [pMock, pMock2]; T.S.i = 0;
              T.AI_STYLE.active = ''; T.AI_STYLE.targetHsl = null; T.AI_STYLE.targetCurve = null;
              T.applyAiStylePreset('warm');
              const hslDuring = T.S.g.hsl.h[0];
              const curveDuring = T.S.g.curve.hl;
              T.clearAiStylePreset(true);
              const hslAfter = T.S.g.hsl.h[0];
              const curveAfter = T.S.g.curve.hl;

              // Restore photos
              T.S.photos = prevPhotos; T.S.i = prevI;
              T.S.g.hsl.h[0] = 0; T.S.g.curve.hl = 0;
              return { s1Changed, hslDuring, curveDuring, hslAfter, curveAfter };
            }""")
            batch_ok = "slCopy.strokes=[]" in idx_src and "case 'batchSyncAll'" in idx_src
            r5_ok = (
                r5["s1Changed"] is True
                and r5["hslDuring"] == 25 and r5["curveDuring"] == 18
                and r5["hslAfter"] == 25 and r5["curveAfter"] == 18
                and batch_ok
            )
            record("[5/8] P1-03/P1-04/P1-14 Stage1 src, manual HSL/Curve keep, batchSyncAll strokes=[]", r5_ok, f"{r5}, batchOk={batch_ok}")

            # [6/8] P1-11 Desktop header zero overflow & zero overlap across 1440/1280/1100/900/840 x modes + .cols .btn wrap
            hdr_res = {}
            for vw in (1440, 1280, 1100, 900, 840):
                page.set_viewport_size({"width": vw, "height": 860})
                page.wait_for_timeout(80)
                for mode_act in ("single", "cull", "gif"):
                    page.evaluate(f"() => document.querySelector('#modes [data-act=\"{mode_act}\"]')?.click()")
                    page.wait_for_timeout(60)
                    st = page.evaluate("""() => {
                      const h = document.querySelector('header');
                      const b = h.querySelector('.brand');
                      const m = h.querySelector('#modes');
                      const t = h.querySelector('.tools');
                      const hr = h.getBoundingClientRect(), br = b.getBoundingClientRect(), mr = m.getBoundingClientRect(), tr = t.getBoundingClientRect();
                      const noOverlapBM = br.right <= mr.left + 1;
                      const noOverlapMT = mr.right <= tr.left + 1;
                      const noOverflow = h.scrollWidth <= h.clientWidth + 2 && tr.right <= hr.right + 2;
                      return { noOverlapBM, noOverlapMT, noOverflow, hdrH: Math.round(hr.height), sw: h.scrollWidth, cw: h.clientWidth };
                    }""")
                    hdr_res[f"{vw}_{mode_act}"] = st
            page.evaluate("() => document.querySelector('#modes [data-act=\"single\"]')?.click()")
            page.set_viewport_size({"width": 1440, "height": 900})
            page.wait_for_timeout(100)
            cols_ws = page.evaluate("""() => {
              const btn = document.querySelector('.cols .btn');
              if (!btn) return 'none';
              return getComputedStyle(btn).whiteSpace;
            }""")
            bad_hdr = {k: v for k, v in hdr_res.items() if not (v["noOverlapBM"] and v["noOverlapMT"] and v["noOverflow"])}
            r6_ok = len(bad_hdr) == 0 and (cols_ws in ("normal", "none"))
            record("[6/8] P1-11 Desktop header 1440..840 x 3 modes & .cols .btn wrap", r6_ok, f"bad={bad_hdr}, colsWS={cols_ws}")

            ctx.close()

            # ===== MOBILE 390x844 =====
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            mpage = mctx.new_page()
            mpage.on("pageerror", lambda e: m_js_err.append(str(e)))
            mpage.on(
                "console",
                lambda m: m_con_err.append(m.text)
                if m.type == "error" and "favicon" not in m.text.lower()
                else None,
            )
            mpage.goto(url, wait_until="domcontentloaded", timeout=30000)
            mpage.wait_for_function("() => !!window.__AW_TEST__ && !!window.AWEngine", timeout=20000)
            mpage.wait_for_timeout(300)

            mob_res = mpage.evaluate("""() => {
              const checkTop = () => {
                const bar = document.getElementById('mobTopBar');
                const br = bar.getBoundingClientRect();
                const items = [...bar.children].filter(el => getComputedStyle(el).display !== 'none' && el.getBoundingClientRect().width > 0);
                const maxR = Math.max(...items.map(el => el.getBoundingClientRect().right));
                return { sw: bar.scrollWidth, cw: bar.clientWidth, maxR: Math.round(maxR), brR: Math.round(br.right), ok: bar.scrollWidth <= bar.clientWidth + 2 && maxR <= 391 };
              };
              const quick = checkTop();
              document.querySelector('[data-mob-mode="single"]')?.click();
              const single = checkTop();

              // Check #mobRawBadge vs #mobTrayCtxPill non-overlap
              const raw = document.getElementById('mobRawBadge');
              const pill = document.getElementById('mobTrayCtxPill');
              document.body.classList.add('mob-tray-open');
              raw.hidden = false; raw.textContent = 'RAW 미리보기';
              pill.hidden = false; pill.classList.add('has-ctx'); pill.textContent = '인물 전체 (1)';
              const rr = raw.getBoundingClientRect(), pr = pill.getBoundingClientRect();
              const badgePillOverlap = !(rr.right <= pr.left || pr.right <= rr.left || rr.bottom <= pr.top || pr.bottom <= rr.top);

              // Check #awUpdateBar vs #toast non-overlap
              window.__AW_TEST__.showUpdateBanner({ version: '2.0.9', build: '20261224z', note: '테스트 업데이트', force: true });
              window.__AW_TEST__.say('테스트 토스트 알림', 5000);
              const ub = document.getElementById('awUpdateBar').getBoundingClientRect();
              const tt = document.getElementById('toast').getBoundingClientRect();
              const updateToastOverlap = !(ub.right <= tt.left || tt.right <= ub.left || ub.bottom <= tt.top || tt.bottom <= ub.top);

              raw.hidden = true; pill.hidden = true; document.body.classList.remove('mob-tray-open');
              window.__AW_TEST__.hideUpdateBanner();
              return { quick, single, badgePillOverlap, updateToastOverlap, rawTop: Math.round(rr.top), pillBot: Math.round(pr.bottom), ubBot: Math.round(ub.bottom), toastTop: Math.round(tt.top) };
            }""")
            r7_ok = (
                mob_res["quick"]["ok"]
                and mob_res["single"]["ok"]
                and (not mob_res["badgePillOverlap"])
                and (not mob_res["updateToastOverlap"])
            )
            record("[7/8] P1-12 Mobile 390x844 #mobTopBar, badges & toast clearance", r7_ok, str(mob_res))

            # [8/8] P2-05 AW_VERSION sync & zero JS/console errors
            ver_res = mpage.evaluate("""() => ({
              awVer: window.__AW_TEST__.AW_VERSION,
              awBuild: window.__AW_TEST__.AW_BUILD,
              winVer: window.__AW_VERSION__,
              winBuild: window.__AW_BUILD__,
            })""")
            r8_ok = (
                ver_res["awVer"] == vj["version"]
                and ver_res["winVer"] == vj["version"]
                and ver_res["awBuild"] == vj["build"]
                and ver_res["winBuild"] == vj["build"]
                and len(js_err) == 0 and len(con_err) == 0
                and len(m_js_err) == 0 and len(m_con_err) == 0
            )
            record("[8/8] P2-05 AW_VERSION sync & 0 JS/console errors (PC+Mob)", r8_ok, f"{ver_res}, js={js_err}, con={con_err}, m_js={m_js_err}, m_con={m_con_err}")

            # [9/9] 14-person synthetic group photo: cap=24, sqTile* full sweep, grouped 19-part ROI, PC & Mobile dropdown/badge UI
            grp_static = (
                "numFaces:AW_MAX_FACES" in idx_src
                and "const AW_MAX_FACES=24;" in idx_src
                and "lms.slice(0,AW_MAX_FACES)" in idx_src
                and "lms.slice(0,4)" not in idx_src
            )
            grp_mob = mpage.evaluate("""() => {
              const T = window.__AW_TEST__;
              const W = 2400, H = 1600;
              const c = document.createElement('canvas'); c.width = W; c.height = H;
              const g = c.getContext('2d');
              g.fillStyle = '#334155'; g.fillRect(0, 0, W, H);
              // Side gray object false-positive bait (placed at visible mid-left band)
              g.fillStyle = '#404042'; g.fillRect(18, 920, 180, 180);

              // 14 faces arranged in 2 rows x 7 columns
              const gtFaces = [];
              for (let r = 0; r < 2; r++) {
                for (let col = 0; col < 7; col++) {
                  const cx = 0.10 + col * 0.132;
                  const cy = r === 0 ? 0.28 : 0.45;
                  const fw = 0.044, fh = 0.082;
                  gtFaces.push({ cx, cy, x: cx - fw/2, y: cy - fh/2, w: fw, h: fh });
                  g.fillStyle = '#d8a68a';
                  g.beginPath(); g.ellipse(cx * W, cy * H, (fw * W) / 2, (fh * H) / 2, 0, 0, Math.PI * 2); g.fill();
                }
              }

              const mkAnat = (nx, ny, nw, nh) => {
                const pts = Array.from({ length: 478 }, (_, k) => {
                  const a = (k / 478) * Math.PI * 2;
                  return { x: nx + nw * (0.5 + 0.45 * Math.cos(a)), y: ny + nh * (0.5 + 0.45 * Math.sin(a)), z: 0 };
                });
                pts[10] = { x: nx + nw * 0.5, y: ny + nh * 0.06, z: 0 };
                pts[152] = { x: nx + nw * 0.5, y: ny + nh * 0.94, z: 0 };
                pts[33] = { x: nx + nw * 0.28, y: ny + nh * 0.40, z: 0 };
                pts[133] = { x: nx + nw * 0.40, y: ny + nh * 0.40, z: 0 };
                pts[362] = { x: nx + nw * 0.60, y: ny + nh * 0.40, z: 0 };
                pts[263] = { x: nx + nw * 0.72, y: ny + nh * 0.40, z: 0 };
                pts[4] = { x: nx + nw * 0.50, y: ny + nh * 0.58, z: 0 };
                pts[1] = { x: nx + nw * 0.50, y: ny + nh * 0.60, z: 0 };
                pts[0] = { x: nx + nw * 0.50, y: ny + nh * 0.74, z: 0 };
                pts[17] = { x: nx + nw * 0.50, y: ny + nh * 0.80, z: 0 };
                pts[61] = { x: nx + nw * 0.36, y: ny + nh * 0.76, z: 0 };
                pts[291] = { x: nx + nw * 0.64, y: ny + nh * 0.76, z: 0 };
                return pts;
              };

              // Mock FaceLandmarker:
              // - On 768/1440/landscape tiles: returns ONLY 2 front-row faces (simulates early-exit bug!)
              // - On 1:1 square tiles (sqTile*/sqDense*): returns every visible GT face inside the tile + 1 gray bait FP
              const mockFl = {
                detect(cvEl) {
                  const cw = cvEl.width, ch = cvEl.height;
                  const out = [];
                  if (cw !== ch) {
                    return { faceLandmarks: [mkAnat(gtFaces[9].x, gtFaces[9].y, gtFaces[9].w, gtFaces[9].h), mkAnat(gtFaces[10].x, gtFaces[10].y, gtFaces[10].w, gtFaces[10].h)] };
                  }
                  const d = cvEl.getContext('2d').getImageData(0, 0, cw, ch).data;
                  // Scan for distinct peach skin blobs inside the 1:1 square canvas
                  const step = 4;
                  const gw = Math.ceil(cw / step), gh = Math.ceil(ch / step);
                  const mask = new Uint8Array(gw * gh);
                  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
                    const i = (Math.min(ch - 1, y * step) * cw + Math.min(cw - 1, x * step)) * 4;
                    if (d[i] > 180 && d[i] > d[i+1] + 20 && d[i+1] > d[i+2] + 15) mask[y * gw + x] = 1;
                  }
                  const vis = new Uint8Array(gw * gh);
                  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
                    const idx = y * gw + x;
                    if (vis[idx] || !mask[idx]) continue;
                    const q = [idx]; vis[idx] = 1;
                    let x0 = x, x1 = x, y0 = y, y1 = y, cnt = 0;
                    while (q.length) {
                      const cur = q.pop();
                      const cy = Math.floor(cur / gw), cx = cur - cy * gw; cnt++;
                      if (cx < x0) x0 = cx; if (cx > x1) x1 = cx; if (cy < y0) y0 = cy; if (cy > y1) y1 = cy;
                      for (const [dx, dy] of [[-1,0],[1,0],[0,-1],[0,1]]) {
                        const nx = cx + dx, ny = cy + dy;
                        if (nx >= 0 && nx < gw && ny >= 0 && ny < gh) {
                          const ni = ny * gw + nx;
                          if (!vis[ni] && mask[ni]) { vis[ni] = 1; q.push(ni); }
                        }
                      }
                    }
                    const px0 = x0 * step, px1 = Math.min(cw, (x1 + 1) * step);
                    const py0 = y0 * step, py1 = Math.min(ch, (y1 + 1) * step);
                    if (cnt >= 16 && px0 > 2 && px1 < cw - 2 && py0 > 2 && py1 < ch - 2) {
                      out.push(mkAnat(px0 / cw, py0 / ch, (px1 - px0) / cw, (py1 - py0) / ch));
                    }
                  }
                  // Always inject a gray object FP bait when dark gray (#404042) appears in the lower-left tile band
                  for (let by = Math.floor(ch * 0.55); by < Math.floor(ch * 0.85); by += 16) {
                    const gi = (by * cw + Math.floor(cw * 0.10)) * 4;
                    if (Math.abs(d[gi] - 64) < 12 && Math.abs(d[gi+1] - 64) < 12 && Math.abs(d[gi+2] - 66) < 12) {
                      out.push(mkAnat(0.03, Math.max(0.1, by / ch - 0.06), 0.10, 0.14));
                      break;
                    }
                  }
                  return { faceLandmarks: out };
                }
              };

              const det = T._detectFacesMultiScale(mockFl, c, { allFaces: true });
              let maxErr = 0;
              let matched = 0;
              for (const gt of gtFaces) {
                let best = 999;
                for (const b of det.boxes) {
                  const err = Math.hypot((b.x + b.w * 0.5) - gt.cx, (b.y + b.h * 0.5) - gt.cy);
                  if (err < best) best = err;
                }
                if (best < 0.01) { matched++; if (best > maxErr) maxErr = best; }
              }

              // Test grouped 19-part ROI clustering for 14 faces
              const groupRects = T._buildSegFormerRoiRects(det.boxes, 2050, 1454, false, { maxPatches: 5 });
              let covered = 0;
              for (const gt of gtFaces) {
                const hit = groupRects.some(r => gt.cx >= r.nx0 && gt.cx <= r.nx1 && gt.cy >= r.ny0 && gt.cy <= r.ny1);
                if (hit) covered++;
              }
              const maxAspect = groupRects.reduce((mx, r) => Math.max(mx, Math.max(r.sw / r.sh, r.sh / r.sw)), 0);
              const singleRect = T._buildSegFormerRoiRects([det.boxes[9]], 2050, 1454, false);

              // Test Mobile 390x844 dropdown UI & 2-digit yellow badges (14 faces)
              const pObj = { id: 99140, w: W, h: H, crop: { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100, cw: 100, ch: 100 }, cmLms: det.faces, cmLm: det.faces[0], selectedFaceIdx: -1 };
              const html = T.faceSelectorBarHtml(pObj);
              const tmp = document.createElement('div');
              tmp.style.cssText = 'position:fixed;left:8px;top:8px;width:360px;z-index:9999;';
              tmp.innerHTML = html;
              document.body.appendChild(tmp);
              const bar = tmp.querySelector('.faceSelBar');
              const sel = tmp.querySelector('.faceSelDrop');
              const mobBarOk = !!(bar && sel && sel.options.length === 15 && bar.scrollWidth <= bar.clientWidth + 1 && bar.getBoundingClientRect().height <= 44);
              const mobOpt0 = sel?.options?.[0]?.textContent || '';
              const mobOpt14 = sel?.options?.[14]?.textContent || '';
              tmp.remove();

              // Verify drawFaceBoxesOverlay renders all 14 yellow badges including 2-digit '10'..'14'
              const ov = document.createElement('canvas'); ov.width = 1200; ov.height = 800;
              const ovg = ov.getContext('2d', { willReadFrequently: true });
              T.drawFaceBoxesOverlay(ovg, 1200, 800, pObj, { x: 0, y: 0, w: 1200, h: 800, width: 1200, height: 800 });
              const od = ovg.getImageData(0, 0, 1200, 800).data;
              let yellowPx = 0;
              for (let i = 0; i < od.length; i += 4) if (od[i] > 210 && od[i+1] > 180 && od[i+2] < 60) yellowPx++;
              ov.width = ov.height = 1; c.width = c.height = 1;

              return {
                maxFaces: T.AW_MAX_FACES,
                detCount: det.boxes.length,
                matched,
                maxErr: +maxErr.toFixed(5),
                rejected: det.diag?.rejected || 0,
                patchCount: groupRects.length,
                covered,
                maxAspect: +maxAspect.toFixed(2),
                singlePatchCount: singleRect.length,
                mobBarOk, mobOpt0, mobOpt14, yellowPx
              };
            }""")
            # Also verify PC 1440x900 dropdown live change event updates selectedFaceIdx
            mpage.set_viewport_size({"width": 1440, "height": 900})
            mpage.wait_for_timeout(120)
            grp_pc_ok = mpage.evaluate("""() => {
              const T = window.__AW_TEST__;
              const p = T.photo();
              if (!p) return { ok: true, skipped: true };
              const faces14 = Array.from({ length: 14 }, (_, i) => {
                const cx = 0.08 + (i % 7) * 0.14, cy = i < 7 ? 0.30 : 0.55;
                return Array.from({ length: 478 }, (_, k) => {
                  const a = (k / 478) * Math.PI * 2;
                  return { x: cx + Math.cos(a) * 0.022, y: cy + Math.sin(a) * 0.036, z: 0 };
                });
              });
              T._setPhotoFaceLandmarks(p, faces14, { forceReplace: true });
              const tmp = document.createElement('div');
              tmp.style.cssText = 'position:fixed;left:8px;top:8px;width:300px;z-index:9999;';
              tmp.innerHTML = T.faceSelectorBarHtml(p);
              document.body.appendChild(tmp);
              const sel = tmp.querySelector('.faceSelDrop');
              const bar = tmp.querySelector('.faceSelBar');
              sel.value = '11';
              sel.dispatchEvent(new Event('change', { bubbles: true }));
              const ok = !!(sel.options.length === 15 && p.selectedFaceIdx === 11 && bar.scrollWidth <= bar.clientWidth + 1 && bar.getBoundingClientRect().height <= 44);
              tmp.remove();
              return { ok, opts: sel.options.length, selectedFaceIdx: p.selectedFaceIdx, barH: Math.round(bar.getBoundingClientRect().height) };
            }""")
            r9_ok = (
                grp_static
                and grp_mob["maxFaces"] >= 24
                and grp_mob["detCount"] == 14
                and grp_mob["matched"] == 14
                and grp_mob["maxErr"] < 0.01
                and grp_mob["rejected"] >= 1
                and 1 <= grp_mob["patchCount"] <= 5
                and grp_mob["covered"] == 14
                and grp_mob["maxAspect"] <= 2.05
                and grp_mob["singlePatchCount"] == 1
                and grp_mob["mobBarOk"] is True
                and grp_mob["mobOpt0"] == "전체 인물 (14)"
                and grp_mob["mobOpt14"] == "인물 14"
                and grp_mob["yellowPx"] > 500
                and grp_pc_ok["ok"] is True
            )
            record("[9/9] 14-person group photo: cap=24, sqTile sweep, grouped ROI & dropdown/badge UI", r9_ok, f"static={grp_static}, mob={grp_mob}, pc={grp_pc_ok}")

            mctx.close()
            browser.close()
    finally:
        srv.shutdown()

    print(f"\nPhase 2 P1/P2 Summary: {passed}/{passed + failed} PASSED")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
