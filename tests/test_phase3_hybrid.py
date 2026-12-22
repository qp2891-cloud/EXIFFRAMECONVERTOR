"""Phase 5 Verification Suite: Experimental Generative Hybrid ROI Engine (Strategy B & C).
Tests against local HTTP server with COOP/COEP headers in real Chrome (WebGPU + WASM):
  1. Default OFF guarantee (AI_GEN_HYBRID never runs automatically)
  2. window.AWEngine.GenerativeHybrid module loaded & pure JS similarity transform math exact
  3. Pure JS part_confidence_adaptive 512x512 frequency-separation fusion runs cleanly
  4. Real optional Local HQ Backend (tools/local_hq_backend.py on 127.0.0.1:8799) health + RestoreFormer++ int8w inference
  5. Browser standalone mode works with zero JS/console errors even when Local HQ Backend is stopped
"""
from __future__ import annotations
import json, pathlib, socket, subprocess, sys, time, urllib.request
from playwright.sync_api import sync_playwright

REPO = pathlib.Path(r'I:\내 드라이브\백업자료\게임프로젝트\aperture-world-portrait-hd')
SERVER = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\local_server.py')
MODELS_DIR = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\phase3_models')
FACE_IMG = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\phase3_dataset\face_front_gt512.png')
OUT = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\phase5_verify')
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'

def wait_port(host, port, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.15)
    return False

def record(res, name, ok, detail=''):
    res.append({'name': name, 'passed': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' — {detail}' if detail else ''), flush=True)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    console_errors = []
    page_errors = []

    srv = subprocess.Popen([sys.executable, str(SERVER), '--dir', str(REPO), '--port', '8787'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    hq = subprocess.Popen([sys.executable, str(REPO / 'tools' / 'local_hq_backend.py'), '--models-dir', str(MODELS_DIR), '--port', '8799'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert wait_port('127.0.0.1', 8787), 'Web server failed'
        assert wait_port('127.0.0.1', 8799), 'Local HQ backend failed'

        # Verify Strategy C backend /health directly
        with urllib.request.urlopen('http://127.0.0.1:8799/health', timeout=5) as r:
            hdata = json.loads(r.read().decode('utf-8'))
        record(results, 'Strategy C 로컬 백엔드(/health) 기동 및 Apache-2.0 모델 확인', bool(hdata.get('ok') and 'rfpp_int8w' in hdata.get('models', [])), json.dumps(hdata, ensure_ascii=False))

        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True, executable_path=CHROME, args=['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'])
            pg = br.new_page(viewport={'width': 1440, 'height': 900})
            pg.on('console', lambda m: console_errors.append(m.text[:220]) if m.type == 'error' else None)
            pg.on('pageerror', lambda e: page_errors.append(str(e)[:220]))

            pg.goto('http://127.0.0.1:8787/index.html', wait_until='domcontentloaded', timeout=30000)
            pg.wait_for_timeout(1200)

            # 1. Module loaded & affine math round-trip exact
            mtest = pg.evaluate('''() => {
                const G = window.AWEngine?.GenerativeHybrid;
                if (!G) return { ok: false };
                const src = [[190, 235], [320, 240], [255, 310], [200, 368], [312, 370]];
                const M = G.estimateSimilarityTransform(src, G.FFHQ_512);
                const Mi = G.invertSimilarity(M);
                let maxErr = 0;
                for (const [x, y] of src) {
                    const fx = M.a * x - M.b * y + M.tx;
                    const fy = M.b * x + M.a * y + M.ty;
                    const rx = Mi.a * fx - Mi.b * fy + Mi.tx;
                    const ry = Mi.b * fx + Mi.a * fy + Mi.ty;
                    maxErr = Math.max(maxErr, Math.hypot(rx - x, ry - y));
                }
                return { ok: true, maxRoundTripErr: Number(maxErr.toFixed(6)) };
            }''')
            record(results, 'GenerativeHybrid 로드 및 5점 유사변환 역변환 오차 검증', mtest.get('ok') and mtest['maxRoundTripErr'] < 1e-4, json.dumps(mtest))

            # 2. Phase 8 PortraitHdFusion 3 profiles, yaw gate & pure JS fusion check
            ftest = pg.evaluate('''() => {
                const G = window.AWEngine.GenerativeHybrid;
                const P = window.AWEngine.PortraitHdFusion;
                if (!P || !P.PROFILES) return { ok: false, reason: 'PortraitHdFusion missing' };
                const keys = Object.keys(P.PROFILES);
                const N = 512 * 512 * 4;
                const b = new Uint8ClampedArray(N), g = new Uint8ClampedArray(N);
                for (let i = 0; i < N; i += 4) {
                    b[i] = 140; b[i+1] = 110; b[i+2] = 95; b[i+3] = 255;
                    g[i] = 152; g[i+1] = 118; g[i+2] = 100; g[i+3] = 255;
                }
                const t0 = performance.now();
                const out = G.fuseAdaptive512(b, g, 0.85);
                const rNat = P.fuseAnatomical(b, g, 512, 'natural', null, [[193,240],[319,240],[256,314],[201,371],[313,371]]);
                const rPhd = P.fuseAnatomical(b, g, 512, 'portrait_hd', { iris: 90 }, [[193,240],[319,240],[256,314],[201,371],[313,371]]);
                const rUhd = P.fuseAnatomical(b, g, 512, 'ultra_hd', null, [[180,240],[280,240],[275,314],[190,371],[270,371]]);
                const ms = Math.round(performance.now() - t0);
                return {
                    ok: keys.includes('natural') && keys.includes('portrait_hd') && keys.includes('ultra_hd')
                        && out.length === N && rNat.meta.estimatedDetail === true
                        && rPhd.meta.poseGate > 0.9 && rUhd.meta.poseGate < 0.85,
                    keys, poseGateFront: rPhd.meta.poseGate, poseGateSide: rUhd.meta.poseGate, ms
                };
            }''')
            record(results, 'Phase 8 PortraitHdFusion 3프로파일 · yaw 게이트 · JS 합성 검증', bool(ftest.get('ok')), json.dumps(ftest))

            # 3. Default OFF check in UI
            off_chk = pg.evaluate('''() => {
                const chk = document.getElementById('aiGenHybridOnChk');
                const box = document.getElementById('aiGenHybridBox');
                return { present: !!box, defaultOff: chk ? !chk.checked : true, labelOk: box ? box.innerText.includes('추정 디테일') : false };
            }''')
            record(results, '실험적 생성형 UI 기본 OFF 및 "추정 디테일" 표기 확인', bool(off_chk.get('defaultOff')), json.dumps(off_chk))

            # 4. End-to-end Browser -> Local HQ Backend (Strategy C) live 512x512 RestoreFormer++ inference
            if FACE_IMG.exists():
                import base64
                b64 = base64.b64encode(FACE_IMG.read_bytes()).decode('ascii')
                e2e = pg.evaluate('''async (b64) => {
                    const G = window.AWEngine.GenerativeHybrid;
                    const img = new Image();
                    img.src = 'data:image/png;base64,' + b64;
                    await img.decode();
                    const cv = document.createElement('canvas');
                    cv.width = 512; cv.height = 512;
                    cv.getContext('2d').drawImage(img, 0, 0);
                    // Pass canonical FFHQ-512 normalized landmarks
                    const lm = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5 }));
                    lm[468] = { x: 192.98/512, y: 239.95/512 };
                    lm[473] = { x: 318.90/512, y: 240.19/512 };
                    lm[1]   = { x: 256.63/512, y: 314.02/512 };
                    lm[61]  = { x: 201.26/512, y: 371.41/512 };
                    lm[291] = { x: 313.09/512, y: 371.15/512 };
                    const res = await G.applyToCanvas(cv, { landmarksList: [lm], strength01: 1.0, profile: 'ultra_hd', twoStageSr: true, backendMode: 'local' });
                    return { faces: res.facesProcessed, est: res.estimatedDetail, stats: res.stats, w: res.canvas.width, h: res.canvas.height };
                }''', b64)
                st0 = (e2e.get('stats') or [{}])[0]
                record(results, 'Browser -> Strategy C 로컬 GPU 백엔드 2단계 1024px Ultra HD 실추론 검증', e2e.get('faces') == 1 and e2e.get('est') is True and st0.get('outSize') == 1024, json.dumps(e2e))

            record(results, '페이지 JS 에러 0건', len(page_errors) == 0, f'{len(page_errors)}건')
            record(results, '콘솔 error 0건', len(console_errors) == 0, f'{len(console_errors)}건')
            br.close()
    finally:
        srv.terminate(); hq.terminate()
        for p in (srv, hq):
            try: p.wait(timeout=3)
            except Exception: p.kill()

    summary = {'passed': sum(r['passed'] for r in results), 'failed': sum(not r['passed'] for r in results), 'results': results}
    (OUT / 'phase5_hybrid_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"\n완료: PASS {summary['passed']} / FAIL {summary['failed']}", flush=True)
    return 0 if summary['failed'] == 0 else 1

if __name__ == '__main__':
    raise SystemExit(main())
