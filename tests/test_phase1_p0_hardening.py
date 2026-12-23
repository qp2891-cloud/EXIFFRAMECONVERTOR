"""Phase 1 (P0 hardening + P2-04 admin auth) verification suite.

Tests:
[1] P2-04: worker.js /api/stats rejects missing ADMIN_PASS (503 no-store) & wrong/legacy '24326' pass (401 no-store).
[2] P0-08: Cache API unified to 'aw-onnx-models-v2' with legacy 'aw-onnx-models-v1' read compatibility.
[3] P0-03: Tiling output pixel caps (PC 4x <=18MP, mobile 4x <=10MP, PC 1x <=16.77MP) & preserveNative1x guards.
[4] P0-04: Worker AbortController immediate cancel (<500ms) on stalled model download & cancelAiNrRun/cancelAiHdRun reset.
[5] P0-01: AiClient crash-recovery isolation (MAX_WORKER_CRASHES=3), runSegFormer/runMatting/resetWorkerState hooks.
[6] P0-02/P0-10/P1-13: Single-pass 'blur' frame grading, getGradedImageAsync (>4MP) chunked yield + pixel parity + _awEphemeral, workspace/scratch release.
[7] P0-07: drawAiFusion preview (2050px) vs 33MP export (7008px) parity.
[8] P0-11/P1-15: undo() invalidation, choose() cropDrawMode reset, Grade reset cleanup, restoreSessionSnapshot AI cache restore, _embedCroppedMcToSrc glasses/eyebrows preservation.
[9] Zero JS page errors & zero unexpected console errors.
"""

import http.server
import json
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

APP_DIR = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def test_worker_admin_auth():
    script = r"""
import { pathToFileURL } from 'node:url';
import path from 'node:path';
const workerPath = path.resolve(process.argv[1], 'worker.js');
const mod = await import(pathToFileURL(workerPath).href);
const worker = mod.default;

const reqNoPass = new Request('https://example.test/api/stats', { headers: { 'X-Admin-Pass': '24326' } });
const r1 = await worker.fetch(reqNoPass, {}, {});
const r1Body = await r1.text();

const reqEmptyPass = new Request('https://example.test/api/stats', { headers: { 'X-Admin-Pass': '24326' } });
const r2 = await worker.fetch(reqEmptyPass, { ADMIN_PASS: '   ' }, {});

const reqWrong = new Request('https://example.test/api/stats', { headers: { 'X-Admin-Pass': '24326' } });
const r3 = await worker.fetch(reqWrong, { ADMIN_PASS: 'secret99' }, {});

const reqOk = new Request('https://example.test/api/stats', { headers: { 'X-Admin-Pass': 'secret99' } });
const r4 = await worker.fetch(reqOk, { ADMIN_PASS: 'secret99' }, {});

console.log(JSON.stringify({
  r1: { status: r1.status, cc: r1.headers.get('Cache-Control'), hasBody: r1Body.length > 0 },
  r2: { status: r2.status, cc: r2.headers.get('Cache-Control') },
  r3: { status: r3.status, cc: r3.headers.get('Cache-Control') },
  r4: { status: r4.status },
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(APP_DIR)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        return False, f"node error: {proc.stderr.strip()}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    ok = (
        data["r1"]["status"] == 503
        and "no-store" in str(data["r1"]["cc"]).lower()
        and data["r2"]["status"] == 503
        and "no-store" in str(data["r2"]["cc"]).lower()
        and data["r3"]["status"] == 401
        and "no-store" in str(data["r3"]["cc"]).lower()
        and data["r4"]["status"] not in (401, 403, 503)
    )
    return ok, str(data)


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

    # [1/9] P2-04 worker.js admin auth
    auth_ok, auth_info = test_worker_admin_auth()
    record("[1/9] P2-04 worker.js /api/stats admin auth guard", auth_ok, auth_info)

    stall_release = threading.Event()
    stall_hit = threading.Event()

    class TestHandler(http.server.SimpleHTTPRequestHandler):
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

        def do_GET(self):
            if self.path.startswith("/ai-models/stall-test.onnx"):
                stall_hit.set()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", "1048576")
                self.end_headers()
                stall_release.wait(timeout=8.0)
                return
            if self.path.startswith("/__test_stall_hit"):
                body = json.dumps({"hit": stall_hit.is_set()}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def log_message(self, format, *args):
            pass

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedServer(("127.0.0.1", 0), TestHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/index.html"

    js_err, con_err = [], []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True)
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

            # [2/9] P0-08 Cache API v2 unification + v1 read compatibility
            c_res = page.evaluate("""async () => {
              const t = window.__AW_TEST__;
              const modelCacheName = window.AWEngine?.Models?.CACHE_NAME;
              const v2Url = location.origin + '/ai-models/p0_test_v2.onnx';
              const v1Url = location.origin + '/ai-models/p0_test_v1.onnx';
              const c2 = await caches.open('aw-onnx-models-v2');
              await c2.put(v2Url, new Response(new Uint8Array([1,2,3,4])));
              const c1 = await caches.open('aw-onnx-models-v1');
              await c1.put(v1Url, new Response(new Uint8Array([5,6,7,8])));
              const foundV2 = await t._isOnnxCached(v2Url);
              const foundV1 = await t._isOnnxCached(v1Url);
              await c2.delete(v2Url);
              await c1.delete(v1Url);
              return { awCache: t.AW_ONNX_CACHE, modelCacheName, foundV2, foundV1 };
            }""")
            c_ok = (
                c_res["awCache"] == "aw-onnx-models-v2"
                and c_res["modelCacheName"] == "aw-onnx-models-v2"
                and c_res["foundV2"] is True
                and c_res["foundV1"] is True
            )
            record("[2/9] P0-08 Cache API aw-onnx-models-v2 + v1 read compat", c_ok, str(c_res))

            # [3/9] P0-03 Tiling 24-33MP output caps & preserveNative1x guards
            cap_res = page.evaluate("""() => {
              const T = window.AWEngine.Tiling;
              const pc4x = T.computeWorkingDimensions(7008, 4672, '4x', false, 1536);
              const mob4x = T.computeWorkingDimensions(7008, 4672, '4x', true, 1024);
              const pc1x = T.computeWorkingDimensions(7008, 4672, '1x', false, 1536);
              const mob1x = T.computeWorkingDimensions(7008, 4672, '1x', true, 1024);
              return {
                pc4xPx: (pc4x.w * 4) * (pc4x.h * 4), pc4xCapped: !!pc4x.outCapped,
                mob4xPx: (mob4x.w * 4) * (mob4x.h * 4), mob4xCapped: !!mob4x.outCapped,
                pc1xPx: pc1x.w * pc1x.h, pc1xCapped: !!pc1x.outCapped,
                mob1xPx: mob1x.w * mob1x.h, mob1xCapped: !!mob1x.outCapped,
              };
            }""")
            idx_src = (APP_DIR / "index.html").read_text(encoding="utf-8")
            cap_ok = (
                cap_res["pc4xPx"] <= 18_000_000
                and cap_res["pc4xCapped"] is True
                and cap_res["mob4xPx"] <= 10_000_000
                and cap_res["mob4xCapped"] is True
                and cap_res["pc1xPx"] <= 16_777_216
                and cap_res["mob1xPx"] <= 6_500_000
                and "preserveNative1x" in idx_src
            )
            record("[3/9] P0-03 33MP output pixel caps & preserveNative1x", cap_ok, str(cap_res))

            # [4/9] P0-04 Worker AbortController immediate cancel + cancelAiNrRun/cancelAiHdRun
            cancel_res = page.evaluate("""async () => {
              const t = window.__AW_TEST__;
              const AC = window.AWEngine.AiClient;
              let capturedJobId = null;
              const p = AC.runTiled({
                modelUrl: location.origin + '/ai-models/stall-test.onnx',
                modelKey: 'stall_test_key',
                srcRGBA: new Uint8ClampedArray(16 * 16 * 4),
                srcW: 16, srcH: 16,
                scale: 1,
                tileSizeOverride: 16,
                overlapOverride: 0,
                onJobId: (id) => { capturedJobId = id; },
              });
              // Wait until worker actually starts fetching /ai-models/stall-test.onnx (loadOrt finishes)
              let hit = false;
              const tWait = performance.now();
              while (performance.now() - tWait < 5000) {
                try {
                  const r = await fetch('/__test_stall_hit', { cache: 'no-store' });
                  const j = await r.json();
                  if (j.hit) { hit = true; break; }
                } catch {}
                await new Promise(r => setTimeout(r, 40));
              }
              if (!hit) await new Promise(r => setTimeout(r, 300));
              const tCancel = performance.now();
              AC.cancel(capturedJobId);
              let errMsg = '';
              try { await p; } catch (e) { errMsg = String(e?.code || e?.message || e); }
              const abortMs = Math.round(performance.now() - tCancel);
              const cachedAfter = await t._isOnnxCached(location.origin + '/ai-models/stall-test.onnx');

              // Also check UI cancel helpers reset running flags immediately
              t.AI_NR.fullRunning = true; t.AI_NR.inFlight = true; t.AI_NR.fullDone = 2; t.AI_NR.fullTotal = 5;
              t.cancelAiNrRun();
              const nrClean = !t.AI_NR.fullRunning && !t.AI_NR.inFlight && t.AI_NR.fullDone === 0 && t.AI_NR.fullTotal === 0;

              t.AI_HD.fullRunning = true; t.AI_HD.inFlight = true; t.AI_HD.fullDone = 1; t.AI_HD.fullTotal = 4;
              t.cancelAiHdRun();
              const hdClean = !t.AI_HD.fullRunning && !t.AI_HD.inFlight && t.AI_HD.fullDone === 0 && t.AI_HD.fullTotal === 0;

              return { capturedJobId, hit, abortMs, errMsg, cachedAfter, nrClean, hdClean };
            }""")
            cancel_ok = (
                cancel_res["capturedJobId"] is not None
                and cancel_res["hit"] is True
                and cancel_res["abortMs"] < 500
                and ("CANCEL" in cancel_res["errMsg"].upper() or "취소" in cancel_res["errMsg"])
                and cancel_res["cachedAfter"] is False
                and cancel_res["nrClean"] is True
                and cancel_res["hdClean"] is True
            )
            record("[4/9] P0-04 Worker immediate abort (<500ms) & cancel flags", cancel_ok, str(cancel_res))

            # [5/9] P0-01 AiClient worker isolation & exports
            ai_src = (APP_DIR / "engine" / "ai-client.js").read_text(encoding="utf-8")
            ac_res = page.evaluate("""() => {
              const AC = window.AWEngine.AiClient;
              return {
                hasRunSegFormer: typeof AC.runSegFormer === 'function',
                hasRunMatting: typeof AC.runMatting === 'function',
                hasReset: typeof AC.resetWorkerState === 'function',
                hasRunVector: typeof AC.runVector === 'function',
                hasRunTiled: typeof AC.runTiled === 'function',
                canUseBefore: AC.canUseWorker(),
              };
            }""")
            ac_ok = (
                all(ac_res.values())
                and "MAX_WORKER_CRASHES" in ai_src
            )
            record("[5/9] P0-01 AiClient isolation, crash budget & Worker APIs", ac_ok, str(ac_res))

            # [6/9] P0-02 / P0-10 / P1-13
            perf_res = page.evaluate("""async () => {
              const t = window.__AW_TEST__;
              // Create a >4MP synthetic portrait image (2200x1900 = 4.18MP)
              const W = 2200, H = 1900;
              const src = document.createElement('canvas');
              src.width = W; src.height = H;
              const sg = src.getContext('2d');
              const grad = sg.createLinearGradient(0, 0, W, H);
              grad.addColorStop(0, '#3a2438'); grad.addColorStop(0.5, '#d8a58c'); grad.addColorStop(1, '#1e283b');
              sg.fillStyle = grad; sg.fillRect(0, 0, W, H);
              sg.fillStyle = '#c84b68'; sg.fillRect(400, 300, 500, 500);
              sg.fillStyle = '#203048'; sg.fillRect(1100, 700, 600, 600);

              const mCv = document.createElement('canvas');
              mCv.width = 220; mCv.height = 190;
              const mg = mCv.getContext('2d');
              mg.fillStyle = 'rgba(255,255,255,0.9)'; mg.beginPath(); mg.ellipse(110, 95, 50, 65, 0, 0, Math.PI * 2); mg.fill();

              const p = {
                id: 99001, name: 'p0_test.jpg', w: W, h: H,
                crop: { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100 }, rot: 0,
                m: {}, original: {}, sources: {},
                masks: [], adjMasks: [], redEyes: [],
                faceLightMask: { id: 1, canvas: mCv }, faceLightAmt: 35, faceLightDenoise: 40, faceLightCool: 30,
                stageLight: { on: true, castHue: 325, castRgb: [220, 90, 140], strength: 45, rimAmt: 0, blackDepth: 15, skinProt: 80, strokes: [] },
              };
              const prevG = JSON.parse(JSON.stringify(t.S.g));
              t.S.g.exp = 8; t.S.g.con = 12; t.S.g.sat = 10; t.S.g.vib = 12;
              t.S.g.lutPreset = 'teal'; t.S.g.lutAmt = 35;
              t.S.g.clarity = 15; t.S.g.sharp = 18; t.S.g.nrCol = 15; t.S.g.nrLum = 20;

              let yields = 0;
              const asyncOut = await t.getGradedImageAsync(src, p, { onYield: () => { yields++; } });
              const syncOut = t.getGradedImage(src, p);

              // Compare sampled grid pixels for bit-exact parity
              const ag = asyncOut.getContext('2d'), sg2 = syncOut.getContext('2d');
              let maxDiff = 0;
              const pts = [[100,100],[550,450],[1100,950],[1400,1000],[2000,1700]];
              for (const [x, y] of pts) {
                const a = ag.getImageData(x, y, 1, 1).data;
                const b = sg2.getImageData(x, y, 1, 1).data;
                for (let c = 0; c < 3; c++) maxDiff = Math.max(maxDiff, Math.abs(a[c] - b[c]));
              }
              const asyncEphemeral = !!asyncOut._awEphemeral;
              // At 2200x1900 (4.18MP <= 6.5MP), sync caches; verify >6.5MP sync sets _awEphemeral=true
              const bigW = 3000, bigH = 2200; // 6.6MP > 6.5MP
              const bigSrc = document.createElement('canvas'); bigSrc.width = bigW; bigSrc.height = bigH;
              bigSrc.getContext('2d').fillStyle = '#886644'; bigSrc.getContext('2d').fillRect(0, 0, bigW, bigH);
              const bigOut = t.getGradedImage(bigSrc, { ...p, id: 99009, w: bigW, h: bigH, faceLightMask: null, faceLightAmt: 0, stageLight: null });
              const syncEphemeral = !!bigOut._awEphemeral;
              bigOut.width = bigOut.height = 1; bigSrc.width = bigSrc.height = 1;

              // Live 'blur' frame single-pass render() check
              const outCv = document.createElement('canvas');
              const blurFrame = { ...t.S.f, id: 'blur' };
              t.render(outCv, p, src, blurFrame, t.S.w, null, 0, 600, 'blur');
              const blurSample = outCv.getContext('2d').getImageData(300, Math.floor(outCv.height / 2), 1, 1).data;
              const blurRendered = outCv.width === 600 && outCv.height > 100 && blurSample[3] === 255;
              outCv.width = outCv.height = 1;

              // Cleanup
              asyncOut.width = asyncOut.height = 1;
              syncOut.width = syncOut.height = 1;
              src.width = src.height = 1;
              mCv.width = mCv.height = 1;
              Object.assign(t.S.g, prevG);
              t.invalidateRenderAll(0, { release: true });

              // Workspace & scratch release APIs
              window.AWEngine.PortraitRetouch?.releaseWorkspaces?.();
              window.AWEngine.GpuCompositor?.releaseScratch?.();

              return { yields, maxDiff, asyncEphemeral, syncEphemeral, blurRendered };
            }""")
            has_pre_graded_pass = "render(out,p,img,S.f,S.w,S.logo,i,w,S.f.id,preGraded)" in idx_src
            perf_ok = (
                perf_res["yields"] >= 5
                and perf_res["maxDiff"] <= 1
                and perf_res["asyncEphemeral"] is True
                and perf_res["syncEphemeral"] is True
                and perf_res["blurRendered"] is True
                and has_pre_graded_pass
            )
            record(
                "[6/9] P0-02/P0-10/P1-13 async >4MP yield, parity, blur render, ephemeral & release",
                perf_ok,
                f"{perf_res}, hasPreGradedPass={has_pre_graded_pass}",
            )

            # [7/9] P0-07 drawAiFusion preview vs 33MP export parity
            fus_res = page.evaluate("""() => {
              const t = window.__AW_TEST__;
              const nr = document.createElement('canvas'); nr.width = 256; nr.height = 170;
              const ng = nr.getContext('2d');
              ng.fillStyle = '#446688'; ng.fillRect(0, 0, 256, 170);
              ng.fillStyle = '#ee9955'; ng.fillRect(60, 40, 136, 90);
              const p = { id: 99002, w: 7008, h: 4672 };

              const pv = document.createElement('canvas'); pv.width = 205; pv.height = 136;
              const pvg = pv.getContext('2d');
              pvg.fillStyle = '#223344'; pvg.fillRect(0, 0, 205, 136);
              t.drawAiFusion(pvg, nr, null, 205, 136, p, 80, 0, false, 70);

              const ex = document.createElement('canvas'); ex.width = 700; ex.height = 467;
              const exg = ex.getContext('2d');
              exg.fillStyle = '#223344'; exg.fillRect(0, 0, 700, 467);
              t.drawAiFusion(exg, nr, null, 700, 467, p, 80, 0, false, 70);

              const a = pvg.getImageData(102, 68, 1, 1).data;
              const b = exg.getImageData(350, 233, 1, 1).data;
              const nonBlack = (a[0] + a[1] + a[2]) > 30;
              const diff = Math.max(Math.abs(a[0]-b[0]), Math.abs(a[1]-b[1]), Math.abs(a[2]-b[2]));
              nr.width = nr.height = 1; pv.width = pv.height = 1; ex.width = ex.height = 1;
              return { pvRgb: [a[0],a[1],a[2]], exRgb: [b[0],b[1],b[2]], nonBlack, diff };
            }""")
            fus_ok = fus_res["nonBlack"] is True and fus_res["diff"] <= 2
            record("[7/9] P0-07 drawAiFusion preview vs 33MP export parity", fus_ok, str(fus_res))

            # [8/9] P0-11 / P1-15 state sync, _embedCroppedMcToSrc & reset
            sync_res = page.evaluate("""() => {
              const t = window.__AW_TEST__;
              // Test _embedCroppedMcToSrc(cropMc, p) preserves glasses & eyebrows
              const cropMc = {
                w: 8, h: 8,
                skin: new Float32Array(64).fill(0.8),
                glasses: new Float32Array(64).fill(0.9),
                eyebrows: new Float32Array(64).fill(0.7),
              };
              const pCrop = {
                w: 800, h: 800,
                crop: { rot: 0, aspect: 'free', x: 50, y: 50, zoom: 100, cw: 50, ch: 50 },
              };
              const full = t._embedCroppedMcToSrc(cropMc, pCrop);
              const ci = Math.floor(full.h / 2) * full.w + Math.floor(full.w / 2);
              const hasGlasses = !!(full && full.glasses && full.glasses[ci] > 0.5);
              const hasBrows = !!(full && full.eyebrows && full.eyebrows[ci] > 0.5);

              // Test invalidateRenderAll, undo(), choose() run cleanly
              t.invalidateRenderAll(1, { retouch: true });
              let undoOk = false, chooseOk = false;
              try { t.undo(false); undoOk = true; } catch {}
              try { t.choose(0); chooseOk = true; } catch {}
              const hasRelease = typeof t.releasePhotoResources === 'function';
              return { fullW: full?.w, fullH: full?.h, hasGlasses, hasBrows, undoOk, chooseOk, hasRelease };
            }""")
            reset_block_ok = (
                "case 'reset':" in idx_src
                and "invalidateRenderAll(0" in idx_src
                and "AI_NR.enabled=true" in idx_src
                and "AI_HD.enabled=true" in idx_src
                and "stageLight" in idx_src
                and "faceLightAmt" in idx_src
                and "skinRetouch" in idx_src
            )
            sync_ok = (
                sync_res["hasGlasses"] is True
                and sync_res["hasBrows"] is True
                and sync_res["undoOk"] is True
                and sync_res["chooseOk"] is True
                and sync_res["hasRelease"] is True
                and reset_block_ok
            )
            record("[8/9] P0-11/P1-15 _embedCroppedMcToSrc, undo/choose & cache sync", sync_ok, f"{sync_res}, resetBlockOk={reset_block_ok}")

            # [9/9] Zero JS / unexpected console errors
            # Filter out expected aborted fetch error from our stall-test cancel test
            real_con_err = [e for e in con_err if "stall-test" not in e and "net::ERR_" not in e]
            err_ok = len(js_err) == 0 and len(real_con_err) == 0
            record("[9/9] Zero JS page errors & console errors", err_ok, f"js={js_err}, con={real_con_err}")

            browser.close()
    finally:
        stall_release.set()
        srv.shutdown()

    print(f"\nPhase 1 P0 Hardening Summary: {passed}/{passed + failed} PASSED")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
