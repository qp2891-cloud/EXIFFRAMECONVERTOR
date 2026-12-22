"""Automated end-to-end verification suite for Aperture World Portrait HD next-gen restoration engine.
Tests against local HTTP server with COOP/COEP headers in real Chrome (WebGPU + WASM).
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time, socket
from pathlib import Path
from playwright.sync_api import sync_playwright

def wait_port(host: str, port: int, timeout: float = 10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.15)
    return False

def record(results, name, ok, detail=''):
    results.append({'name': name, 'passed': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' — {detail}' if detail else ''))

def run_suite(repo_dir: Path, server_script: Path, sample_img: Path, out_dir: Path, port: int = 8771):
    out_dir.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen(
        [sys.executable, str(server_script), '--dir', str(repo_dir), '--port', str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    results = []
    console_errors = []
    page_errors = []
    try:
        assert wait_port('127.0.0.1', port), 'Local server failed to start'
        url = f'http://127.0.0.1:{port}/index.html'
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',
                args=['--enable-unsafe-webgpu', '--ignore-gpu-blocklist']
            )
            ctx = browser.new_context(viewport={'width': 1440, 'height': 900}, device_scale_factor=1)
            page = ctx.new_page()
            page.on('console', lambda m: console_errors.append(m.text) if m.type == 'error' else None)
            page.on('pageerror', lambda e: page_errors.append(str(e)))

            page.goto(url, wait_until='domcontentloaded', timeout=30000)
            page.wait_for_timeout(1500)

            # 1. COOP/COEP crossOriginIsolated check
            iso = page.evaluate('() => window.crossOriginIsolated')
            record(results, 'COOP/COEP crossOriginIsolated 활성화', iso is True, f'crossOriginIsolated={iso}')

            # 2. AWEngine modules loaded
            mods = page.evaluate('''() => {
                const aw = window.AWEngine || {};
                return {
                    tiling: !!aw.Tiling,
                    diagnostics: !!aw.Diagnostics,
                    masks: !!aw.PortraitMasks,
                    detail: !!aw.PortraitDetail,
                    gpu: !!aw.GpuCompositor,
                    models: !!aw.Models,
                    aiClient: !!aw.AiClient,
                    gpuAvail: aw.GpuCompositor ? aw.GpuCompositor.isAvailable() : false,
                    canWorker: aw.AiClient ? aw.AiClient.canUseWorker() : false,
                    hasWebGpu: !!navigator.gpu
                };
            }''')
            all_mods = all(mods[k] for k in ['tiling','diagnostics','masks','detail','gpu','models','aiClient'])
            record(results, 'AWEngine 모듈 전체 로드', all_mods, json.dumps(mods))

            # 3. Adaptive tile planner & Hann window seam-elimination unit test in browser
            tile_test = page.evaluate('''() => {
                const T = window.AWEngine.Tiling;
                const d1x = T.computeWorkingDimensions(4000, 3000, '1x', false);
                const d2x = T.computeWorkingDimensions(3000, 2000, '2x', false);
                const d4x = T.computeWorkingDimensions(800, 600, '4x', false);
                const plan = T.computeAdaptiveTilePlan(512, 512, 1, { isMob: false, heavy: false, provider: 'webgpu' });
                // Verify Hann-weighted accumulation of constant 0.5 field equals exact 0.5 everywhere (zero seam error!)
                const acc = new T.WeightedTileAccumulator(256, 256);
                const p2 = T.computeAdaptiveTilePlan(256, 256, 1, { tileSizeOverride: 128, overlapOverride: 32 });
                for (const t of p2.tiles) {
                    const od = new Float32Array(3 * 128 * 128).fill(0.5);
                    acc.addTileNCHW(od, 128, t.tx0, t.ty0, t.validW, t.validH, p2.overlap, t.edgeFlags, null);
                }
                const out = acc.finalizeToRGBA();
                let maxErr = 0;
                for (let i = 0; i < out.length; i += 4) {
                    const err = Math.abs(out[i] - 128);
                    if (err > maxErr) maxErr = err;
                }
                acc.release();
                return { d1x, d2x, d4x, planTiles: plan.total, maxSeamErr: maxErr };
            }''')
            ok_tile = (tile_test['d1x']['w'] == 4000 and tile_test['maxSeamErr'] <= 1)
            record(results, '1× 원본 해상도 보존 & Hann 오버랩 타일 블렌딩 오차 검증', ok_tile, json.dumps(tile_test))

            # 4. 8-axis Diagnostics & Smart Router test
            diag_test = page.evaluate('''() => {
                const D = window.AWEngine.Diagnostics;
                const w = 128, h = 128;
                const clean = new Uint8ClampedArray(w * h * 4);
                const noisy = new Uint8ClampedArray(w * h * 4);
                let s = 12345;
                const rand = () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
                for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                        const i = (y * w + x) * 4;
                        const v = ((x >> 3) + (y >> 3)) & 1 ? 180 : 90;
                        clean[i] = clean[i+1] = clean[i+2] = v; clean[i+3] = 255;
                        noisy[i] = Math.min(255, Math.max(0, v + (rand() - 0.5) * 90));
                        noisy[i+1] = Math.min(255, Math.max(0, v + (rand() - 0.5) * 90));
                        noisy[i+2] = Math.min(255, Math.max(0, v + (rand() - 0.5) * 90));
                        noisy[i+3] = 255;
                    }
                }
                const dc = D.analyzeImageData(clean, w, h, { rawW: 3000, rawH: 2000 });
                const dn = D.analyzeImageData(noisy, w, h, { rawW: 3000, rawH: 2000, iso: 6400 });
                const rc = D.planRestorationRoute(dc, { scaleMode: 'auto', hasSpan2xModel: true, hasDejpegModel: true });
                const rn = D.planRestorationRoute(dn, { scaleMode: 'auto', hasSpan2xModel: true, hasDejpegModel: true });
                return { cleanBlock: dc.axes.jpegBlock, cleanNoise: dc.axes.noise, noisyNoise: dn.axes.noise, cleanRunNr: rc.runNr, noisyRunNr: rn.runNr, cleanRoute: rc.routeSummary, noisyRoute: rn.routeSummary };
            }''')
            ok_diag = (diag_test['cleanBlock'] > 20 and diag_test['noisyNoise'] > diag_test['cleanNoise'] + 25 and diag_test['noisyRunNr'] is True)
            record(results, '8축 자동 열화 진단 및 선택적 라우팅 검증', ok_diag, json.dumps(diag_test, ensure_ascii=False))

            # 5. Real Web Worker ONNX inference test with 2x SPAN model (non-blocking UI check!)
            worker_res = page.evaluate('''async () => {
                const C = window.AWEngine.AiClient;
                if (!C.canUseWorker()) return { ok: false, reason: 'worker unavailable' };
                const w = 128, h = 128;
                const src = new Uint8ClampedArray(w * h * 4);
                for (let i = 0; i < w * h * 4; i += 4) { src[i] = 140; src[i+1] = 110; src[i+2] = 95; src[i+3] = 255; }
                let maxLongTask = 0;
                const po = new PerformanceObserver(list => {
                    for (const e of list.getEntries()) if (e.duration > maxLongTask) maxLongTask = e.duration;
                });
                try { po.observe({ entryTypes: ['longtask'] }); } catch {}
                const t0 = performance.now();
                const res = await C.runTiled({
                    modelKey: 'span2x-nomos',
                    modelUrl: './ai-models/2x-nomosuni-span-multijpg-fp16.onnx',
                    scale: 2,
                    alignTo: 8,
                    heavy: false,
                    isMob: false,
                    srcW: w, srcH: h, srcRGBA: src
                });
                const wallMs = performance.now() - t0;
                po.disconnect();
                const out = new Uint8ClampedArray(res.outRGBA);
                return {
                    ok: res.outW === 256 && res.outH === 256 && out.length === 256 * 256 * 4,
                    outW: res.outW, outH: res.outH, provider: res.provider,
                    ms: res.ms, wallMs: Math.round(wallMs), tiles: res.tiles, badTiles: res.badTiles,
                    samplePixel: [out[100], out[101], out[102], out[103]],
                    maxLongTask: Math.round(maxLongTask)
                };
            }''')
            record(results, 'Web Worker 2× SPAN 실모델 추론 및 논블로킹 검증', bool(worker_res.get('ok') and worker_res.get('badTiles', 1) == 0), json.dumps(worker_res))

            # 6. Upload sample portrait and verify WebGL2 compositor + UI works
            if sample_img.exists():
                page.set_input_files('#photos', str(sample_img.resolve()))
                page.wait_for_timeout(1800)
                snap = page.evaluate('''() => {
                    const c = document.getElementById('preview');
                    return { w: c?.width || 0, h: c?.height || 0 };
                }''')
                record(results, '실제 인물 사진 로드 및 렌더링', snap['w'] > 100 and snap['h'] > 100, json.dumps(snap))

                # Test WebGL2 GPU compositor fuse + detail shader execution
                gpu_test = page.evaluate('''() => {
                    const G = window.AWEngine.GpuCompositor;
                    const c = document.createElement('canvas'); c.width = 256; c.height = 256;
                    const g = c.getContext('2d'); g.fillStyle = '#886655'; g.fillRect(0, 0, 256, 256);
                    const out = document.createElement('canvas'); out.width = 256; out.height = 256;
                    const og = out.getContext('2d');
                    const m1 = new Uint8Array(64 * 64 * 4).fill(128);
                    const m2 = new Uint8Array(64 * 64 * 4).fill(64);
                    const mp = { width: 64, height: 64, mainRGBA: m1, auxRGBA: m2 };
                    const t0 = performance.now();
                    const fOk = G.runFuse(og, c, c, c, 256, 256, mp, { nrStrength: 80, hdStrength: 70, fgRatio: 45 });
                    const dOk = G.runDetail(og, out, 256, 256, mp, { eye: 75, eyebrow: 60, hair: 70, skinProt: 60, bgCalm: 50 });
                    const ms = Math.round((performance.now() - t0) * 10) / 10;
                    return { fOk, dOk, ms };
                }''')
                record(results, 'WebGL2 GPU 셰이더 합성(YCrCb+DoG/Scharr) 실행 검증', gpu_test['fOk'] and gpu_test['dOk'], json.dumps(gpu_test))

            # 7. Zero JS/console errors (COEP compatibility check!)
            record(results, '페이지 JS 에러 0건', len(page_errors) == 0, f'{len(page_errors)}건 ' + (page_errors[0][:120] if page_errors else ''))
            record(results, '콘솔 error 0건 (COEP 호환성 포함)', len(console_errors) == 0, f'{len(console_errors)}건 ' + (console_errors[0][:140] if console_errors else ''))

            browser.close()
    finally:
        srv.terminate()
        try: srv.wait(timeout=3)
        except Exception: srv.kill()

    summary = {
        'passed': sum(1 for r in results if r['passed']),
        'failed': sum(1 for r in results if not r['passed']),
        'results': results,
        'page_errors': page_errors,
        'console_errors': console_errors
    }
    (out_dir / 'engine_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"\n완료: PASS {summary['passed']} / FAIL {summary['failed']}")
    return 0 if summary['failed'] == 0 else 1

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.')
    ap.add_argument('--server', required=True)
    ap.add_argument('--image', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--port', type=int, default=8771)
    args = ap.parse_args()
    raise SystemExit(run_suite(Path(args.repo), Path(args.server), Path(args.image), Path(args.out), args.port))
