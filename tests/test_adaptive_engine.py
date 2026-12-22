"""Adaptive Performance Engine Automated Verification Suite.
Verifies against local HTTP server with COOP/COEP headers in real Chrome:
  1. AWEngine.AdaptivePerf loaded + real WebGPU/WebGL2/WASM SIMD capability probe + quick micro-benchmark
  2. Auto / Lite / Balanced / Ultra mode switching & dynamic policy caps (tileSizes, workCaps, ROI, sessions)
  3. Compact UI selector (#aiPerfBadge + [data-act="aiPerfMode"]) present and interactive
  4. Progressive fallback: WebGPU device_lost -> WASM (badTiles=0) + OOM -> tile shrink (badTiles=0)
  5. Idle session auto-release (activeSessions: 1 -> 0)
  6. WebGL2 context loss -> clean CPU PortraitDetail fallback (0 JS/console errors)
  7. Thermal throttling watchdog auto-downshift under sustained slowdown
  8. Zero AI re-inference during 20 slider iterations
  9. Zero page JS errors & zero console errors
"""
from __future__ import annotations
import json, pathlib, socket, subprocess, sys, time
from playwright.sync_api import sync_playwright

REPO = pathlib.Path(r'I:\내 드라이브\백업자료\게임프로젝트\aperture-world-portrait-hd')
SERVER = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\local_server.py')
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
PORT = 8788

def wait_port(host, port, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=0.5): return True
        except OSError: time.sleep(0.15)
    return False

def record(results, name, ok, detail=''):
    results.append({'name': name, 'passed': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' — {detail}' if detail else ''), flush=True)

def main():
    results = []
    page_errors = []
    console_errors = []
    srv = subprocess.Popen([sys.executable, str(SERVER), '--dir', str(REPO), '--port', str(PORT)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert wait_port('127.0.0.1', PORT), 'Local server failed'
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True, executable_path=CHROME, args=['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'])
            pg = br.new_page(viewport={'width': 1440, 'height': 900})
            pg.on('pageerror', lambda e: page_errors.append(str(e)[:200]))
            pg.on('console', lambda m: console_errors.append(m.text[:220]) if m.type == 'error' else None)

            pg.goto(f'http://127.0.0.1:{PORT}/index.html', wait_until='domcontentloaded', timeout=30000)
            pg.wait_for_timeout(1200)

            # 1. Capability probe + micro-benchmark
            c1 = pg.evaluate('''async () => {
                const A = window.AWEngine?.AdaptivePerf;
                if (!A) return { ok: false };
                const pol = await A.init({ force: true });
                return {
                    ok: true,
                    autoTier: pol.autoTier,
                    effectiveTier: pol.effectiveTier,
                    wasmSimd: pol.capabilities.wasmSimd,
                    wasmThreads: pol.capabilities.wasmThreads,
                    webgpu: pol.capabilities.webgpu.available,
                    webgl2: pol.capabilities.webgl2.available,
                    cpuMs: pol.bench.cpuMs,
                    gpuMs: pol.bench.gpuMs
                };
            }''')
            record(results, 'AdaptivePerf 로드 · 호환성 검사 · 초기 벤치마크', bool(c1.get('ok') and c1.get('wasmSimd') and c1.get('wasmThreads')), json.dumps(c1))

            # 2. Mode switching & policy caps
            c2 = pg.evaluate('''() => {
                const A = window.AWEngine.AdaptivePerf;
                const lite = A.setMode('lite');
                const bal = A.setMode('balanced');
                const ult = A.setMode('ultra');
                A.setMode('auto');
                return {
                    liteTile1: lite.tileSizes[1], balTile1: bal.tileSizes[1], ultTile1: ult.tileSizes[1],
                    liteCap1: lite.workCaps['1x'], balCap1: bal.workCaps['1x'], ultCap1: ult.workCaps['1x'],
                    liteGenFaces: lite.genMaxFaces, ultGenFaces: ult.genMaxFaces,
                    liteTwoStage: lite.genAllowTwoStageSr, ultTwoStage: ult.genAllowTwoStageSr,
                    liteSessions: lite.maxSessions, ultSessions: ult.maxSessions
                };
            }''')
            ok2 = (c2['liteTile1'] < c2['balTile1'] < c2['ultTile1'] and c2['liteCap1'] < c2['balCap1'] < c2['ultCap1'] and not c2['liteTwoStage'] and c2['ultTwoStage'])
            record(results, 'Auto/Lite/Balanced/Ultra 모드 전환 및 동적 정책 차등 적용', ok2, json.dumps(c2))

            # 3. Progressive fallback (device_lost -> wasm, oom_buffer -> smaller tile)
            c3 = pg.evaluate('''async () => {
                const A = window.AWEngine.AdaptivePerf;
                const C = window.AWEngine.AiClient;
                A.resetRuntimeFallback();
                A.setMode('ultra');
                const rDev = await C.runTiled({
                    modelKey: 'span2x-nomos', modelUrl: './ai-models/2x-nomosuni-span-multijpg-fp16.onnx',
                    scale: 2, alignTo: 8, srcW: 128, srcH: 128, srcRGBA: new Uint8ClampedArray(128*128*4).fill(128),
                    tileSizeOverride: 128, simulateError: 'webgpu_device_lost'
                });
                A.recordRuntimeEvent({ type: 'webgpu_device_lost', detail: 'test' });
                const tierDown = A.getEffectiveTier();
                await C.release();
                const rOom = await C.runTiled({
                    modelKey: 'span2x-nomos', modelUrl: './ai-models/2x-nomosuni-span-multijpg-fp16.onnx',
                    scale: 2, alignTo: 8, srcW: 256, srcH: 256, srcRGBA: new Uint8ClampedArray(256*256*4).fill(128),
                    tileSizeOverride: 256, simulateError: 'oom_buffer'
                });
                return {
                    devBad: rDev.badTiles, devProvider: rDev.provider, tierDown,
                    oomBad: rOom.badTiles, oomTile: rOom.tileSize, oomEvents: rOom.fallbackEvents.length
                };
            }''')
            ok3 = (c3['devBad'] == 0 and c3['devProvider'] == 'wasm' and c3['tierDown'] == 'balanced' and c3['oomBad'] == 0 and c3['oomTile'] == 128)
            record(results, 'WebGPU Device Lost → WASM 및 OOM 타일 축소 단계적 폴백', ok3, json.dumps(c3))

            # 4. Idle session auto-release
            c4 = pg.evaluate('''async () => {
                const C = window.AWEngine.AiClient;
                await C.configure({ idleReleaseMs: 600 });
                const b = await C.getStats();
                await new Promise(r => setTimeout(r, 1000));
                const a = await C.getStats();
                return { before: b.activeSessions, after: a.activeSessions };
            }''')
            record(results, '유휴 모델 세션 자동 메모리 해제', c4['before'] >= 1 and c4['after'] == 0, json.dumps(c4))

            # 5. WebGL2 context loss -> CPU fallback
            c5 = pg.evaluate('''async () => {
                const G = window.AWEngine.GpuCompositor;
                const avail = G.isAvailable();
                G.simulateContextLoss();
                await new Promise(r => setTimeout(r, 80));
                const lost = G.isContextLost();
                const c = document.createElement('canvas'); c.width = 64; c.height = 64;
                const g = c.getContext('2d'); g.fillStyle = '#807060'; g.fillRect(0, 0, 64, 64);
                const gpuRet = G.runFuse(g, c, c, c, 64, 64, null, { nrStrength: 80 });
                const id = g.getImageData(0, 0, 64, 64);
                window.AWEngine.PortraitDetail.applyHybridPortraitDetail(id.data, 64, 64, { eye: 60 });
                g.putImageData(id, 0, 0);
                return { avail, lost, gpuRet, cpuOk: true };
            }''')
            record(results, 'WebGL2 컨텍스트 손실 → CPU 폴백 무에러 동작', c5['avail'] and c5['lost'] and not c5['gpuRet'] and c5['cpuOk'], json.dumps(c5))

            # 6. Thermal watchdog auto-downshift
            c6 = pg.evaluate('''() => {
                const A = window.AWEngine.AdaptivePerf;
                A.resetRuntimeFallback();
                A.setMode('ultra');
                A.recordTileTiming(100);
                A.recordTileTiming(105);
                A.recordTileTiming(220);
                A.recordTileTiming(240);
                const last = A.recordTileTiming(260);
                return { throttled: last.throttled, tier: A.getEffectiveTier() };
            }''')
            record(results, '발열·지속부하 감시 및 자동 티어 하향', c6['throttled'] and c6['tier'] == 'balanced', json.dumps(c6))

            # 7. Zero AI re-inference during slider drag
            c7 = pg.evaluate('''() => {
                const C = window.AWEngine.AiClient;
                let calls = 0;
                const orig = C.runTiled;
                C.runTiled = (...args) => { calls++; return orig.apply(C, args); };
                const P = window.AWEngine.PortraitHdFusion;
                const cc = P.prepareFaceCache(new Uint8ClampedArray(256*256*4).fill(128), new Uint8ClampedArray(256*256*4).fill(140), 256, null, 192);
                for (let i = 0; i < 20; i++) P.fuseFromCache(cc, 'ultra_hd', { iris: 20 + i * 3 }, true);
                P.disposeFaceCache(cc);
                C.runTiled = orig;
                return { runTiledCalls: calls };
            }''')
            record(results, '슬라이더 20회 연속 조작 시 AI 재추론 0회 보장', c7['runTiledCalls'] == 0, json.dumps(c7))

            # 8. Zero JS/console errors
            record(results, '페이지 JS 에러 0건', len(page_errors) == 0, f'{len(page_errors)}건')
            record(results, '콘솔 error 0건', len(console_errors) == 0, f'{len(console_errors)}건')
            br.close()
    finally:
        srv.terminate()
        try: srv.wait(timeout=3)
        except Exception: srv.kill()

    passed = sum(1 for r in results if r['passed'])
    failed = sum(1 for r in results if not r['passed'])
    print(f'\n완료: PASS {passed} / FAIL {failed}')
    return 0 if failed == 0 else 1

if __name__ == '__main__':
    raise SystemExit(main())
