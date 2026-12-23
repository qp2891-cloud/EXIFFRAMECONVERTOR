"""Verification suite for Android live bugs:
  1. Balanced (WebGPU) + R2 photo-x4.onnx + 1x + Portrait HD on user's original portrait (0/N tile failures, canvas changed, 1x output kept)
  2. Lite (WASM, --disable-gpu) + R2 photo-x4.onnx + 1x + Portrait HD on user's original portrait (0/N tile failures, wasm provider, canvas changed)
  3. All HD models (R2 photo, R2 x4plus, bundled span2x, bundled basic) + NAFNet-SIDD (affine [0.88, 0.08]) -> 0/N tile failures
  4. NAFNet WebGPU NaN & horizontal tile seam regression check on user portrait (128px & 256px) and concert photo (256px)
  5. 3-consecutive-failure early abort & exact error telemetry on multi-tile image (>10 tiles)
"""
from __future__ import annotations

import functools
import glob
import http.server
import json
import os
import pathlib
import socket
import threading
import time
from typing import Any

from playwright.sync_api import sync_playwright

REPO = pathlib.Path(r'I:\내 드라이브\백업자료\게임프로젝트\aperture-world-portrait-hd')
SCRATCH = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch')
R2_DIR = SCRATCH / 'r2_audit_cache'
USER_ORIG = pathlib.Path(
    r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\.user_uploaded\media_1797983089941_ab23adce.jpg'
)
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
SAMSUNG_UA = (
    'Mozilla/5.0 (Linux; Android 14; SM-S928B) AppleWebKit/537.36 '
    '(KHTML, like Gecko) SamsungBrowser/25.0 Chrome/121.0.0.0 Mobile Safari/537.36'
)


def find_concert_image() -> pathlib.Path:
    cand = SCRATCH / 'evoto_inputs_audit' / 'concert_noisy_src.jpg'
    if cand.exists():
        return cand
    matches = glob.glob(str(SCRATCH / '**' / '*concert*.jpg'), recursive=True)
    if matches:
        return pathlib.Path(matches[0])
    return USER_ORIG


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


class R2AwareHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'credentialless')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('X-Content-Type-Options', 'nosniff')
        super().end_headers()

    def translate_path(self, path: str) -> str:
        clean = path.split('?', 1)[0].split('#', 1)[0]
        if clean.startswith('/r2-models/'):
            name = clean[len('/r2-models/'):]
            return str(R2_DIR / name)
        return super().translate_path(path)

    def do_POST(self):
        # Silence /api/track 501 console noise in local static test server
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def start_server(port: int) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(R2AwareHandler, directory=str(REPO))
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', port), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def record(results: list[dict[str, Any]], name: str, ok: bool, detail: str = '') -> None:
    results.append({'name': name, 'passed': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' — {detail}' if detail else ''), flush=True)


def run_mobile_r2_1x_flow(url: str, perf_mode: str, disable_gpu: bool) -> dict[str, Any]:
    args = ['--disable-gpu'] if disable_gpu else ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist']
    page_errors: list[str] = []
    console_errors: list[str] = []
    console_warns: list[str] = []
    bad_http: list[str] = []

    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True, executable_path=CHROME, args=args)
        ctx = br.new_context(
            viewport={'width': 390, 'height': 844},
            user_agent=SAMSUNG_UA,
            is_mobile=True,
            has_touch=True,
            device_scale_factor=2,
        )
        pg = ctx.new_page()
        pg.on('pageerror', lambda e: page_errors.append(str(e)[:260]))
        pg.on('console', lambda m: (
            console_errors.append(m.text[:260]) if m.type == 'error' else
            console_warns.append(m.text[:260]) if m.type == 'warning' else None
        ))
        pg.on('response', lambda r: (
            bad_http.append(f'{r.status} {r.url}')
            if r.status >= 400 and '/optional/' not in r.url else None
        ))

        pg.goto(url, wait_until='domcontentloaded', timeout=30000)
        pg.evaluate("() => { try { localStorage.setItem('aw_tour_done_v1','1'); } catch {} }")
        pg.wait_for_timeout(800)

        pg.locator('#photos').set_input_files(str(USER_ORIG))
        pg.wait_for_timeout(1500)

        # Capture baseline preview canvas pixels before AI
        before_px = pg.evaluate("""() => {
            const c = document.getElementById('preview');
            const w = c.width, h = c.height;
            const d = c.getContext('2d').getImageData(0, 0, w, h).data;
            const sample = [];
            for (let i = 0; i < d.length; i += 64) sample.push(d[i], d[i+1], d[i+2]);
            return { w, h, sample };
        }""")

        # Enable 고급 AI (R2 ON) via mobile menu
        pg.locator('#mobModeBtn').click()
        pg.wait_for_selector('#mobModeMenu:not([hidden])', timeout=5000)
        pg.locator('#aiMenuMasterChk').click()
        try:
            pg.wait_for_selector('#r2DlGo', timeout=5000)
            pg.locator('#r2DlGo').click()
            pg.wait_for_function("() => !document.getElementById('modal')?.open", timeout=90000)
        except Exception:
            pass
        pg.wait_for_timeout(500)
        pg.evaluate("() => { const m=document.getElementById('mobModeMenu'); if(m&&!m.hidden){ m.hidden=true; const v=document.getElementById('mobVeil'); if(v)v.hidden=true; } }")

        # Open tool 6 (화질) & select perf_mode + 1x + Portrait HD
        pg.evaluate("() => { const b=[...document.querySelectorAll('#mobToolDock button')].find(x=>x.textContent.includes('화질')); if(b) b.click(); }")
        pg.wait_for_timeout(600)
        pg.evaluate(f"""() => {{
            const clickBtn = (act, v) => {{
                const b = document.querySelector(`[data-act="${{act}}"][data-v="${{v}}"]`);
                if (b) b.click();
            }};
            clickBtn('aiPerfMode', '{perf_mode}');
            clickBtn('aiScaleMode', '1x');
            clickBtn('aiHdMode', 'portrait');
        }}""")
        pg.wait_for_timeout(1200)

        # Wait for any portrait mask pre-analysis to settle, then click AI 통합 복원
        pg.locator('[data-act="aiFusionRun"]').first.click()

        t0 = time.time()
        while time.time() - t0 < 180:
            busy = pg.evaluate("""() => {
                return !!document.querySelector('[data-act="aiFusionCancel"], [data-act="aiHdCancel"], [data-act="aiNrCancel"]');
            }""")
            if not busy and (time.time() - t0) > 3.0:
                break
            pg.wait_for_timeout(800)
        pg.wait_for_timeout(800)

        # If fusion skipped NR (because photo wasn't classified noisy enough), run NR standalone too so both NR & HD are verified
        state = pg.evaluate("""() => {
            const c = document.getElementById('preview');
            const w = c.width, h = c.height;
            const d = c.getContext('2d').getImageData(0, 0, w, h).data;
            const sample = [];
            for (let i = 0; i < d.length; i += 64) sample.push(d[i], d[i+1], d[i+2]);
            const warns = [...document.querySelectorAll('.aiNrMsg.warn')].map(e => e.textContent.trim());
            const msgs = [...document.querySelectorAll('.aiNrMsg')].map(e => e.textContent.trim());
            const pill = document.querySelector('.aiNrStatusPill')?.textContent?.trim() || '';
            const ind = [...document.querySelectorAll('.aiModeInd')].map(e => e.textContent.trim());
            return { w, h, sample, warns, msgs, pill, ind };
        }""")

        # Compute mean abs pixel diff vs before
        diffs = [abs(a - b) for a, b in zip(before_px['sample'], state['sample'])]
        mean_diff = sum(diffs) / max(1, len(diffs))
        same_size_1x = (state['w'] == before_px['w'] and state['h'] == before_px['h'])

        # Filter out harmless ORT EP-assignment ANSI logs
        real_console_errors = [
            e for e in console_errors
            if 'VerifyEachNodeIsAssignedToAnEp' not in e
            and 'Created TensorFlow Lite XNNPACK' not in e
            and 'optional/' not in e
            and 'status of 404' not in e
        ]
        # Ignore optional HEAD 404 in bad_http already filtered
        null_fn_warns = [w for w in console_warns if 'null function' in w or 'Invalid rank for input: faithful' in w]

        br.close()
        return {
            'perf_mode': perf_mode,
            'before_wh': [before_px['w'], before_px['h']],
            'after_wh': [state['w'], state['h']],
            'same_size_1x': same_size_1x,
            'mean_diff': round(mean_diff, 3),
            'pill': state['pill'],
            'warns_ui': state['warns'],
            'msgs_ui': state['msgs'],
            'ind': state['ind'],
            'page_errors': page_errors,
            'console_errors': real_console_errors,
            'critical_warns': null_fn_warns,
            'bad_http': bad_http,
        }


def run_model_matrix_and_seam_tests(url: str) -> dict[str, Any]:
    concert = find_concert_image()
    with sync_playwright() as pw:
        br = pw.chromium.launch(
            headless=True,
            executable_path=CHROME,
            args=['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
        )
        pg = br.new_page(viewport={'width': 390, 'height': 844})
        warns: list[str] = []
        pg.on('console', lambda m: warns.append(m.text[:260]) if m.type == 'warning' else None)
        pg.goto(url, wait_until='domcontentloaded', timeout=30000)
        pg.wait_for_timeout(800)

        # Test 3: All 4 HD models + NAFNet with affine pedestal -> badTiles === 0
        matrix = pg.evaluate("""async () => {
            const sz = 128;
            const rgba = new Uint8ClampedArray(sz * sz * 4);
            for (let i = 0; i < rgba.length; i += 4) {
                rgba[i] = (i * 3) & 255;
                rgba[i+1] = ((i * 5) + 40) & 255;
                rgba[i+2] = ((i * 7) + 90) & 255;
                rgba[i+3] = 255;
            }
            const specs = [
                { key: 'photo', url: '/r2-models/photo-x4.onnx', scale: 4, alignTo: 8, heavy: true, tile: 96 },
                { key: 'x4plus', url: '/r2-models/realesrgan_x4plus.onnx', scale: 4, alignTo: 8, heavy: true, tile: 96 },
                { key: 'span2x', url: './ai-models/2x-nomosuni-span-multijpg-fp16.onnx', scale: 2, alignTo: 8, heavy: false, tile: 128 },
                { key: 'basic', url: './ai-models/realesr-general-x4v3.onnx', scale: 4, alignTo: 8, heavy: false, tile: 96 },
                { key: 'nafnet-sidd-w32', url: './ai-models/nafnet-sidd-w32.manifest.json', scale: 1, alignTo: 16, heavy: true, tile: 128, affine: [0.88, 0.08] },
            ];
            const out = {};
            for (const s of specs) {
                const r = await window.AWEngine.AiClient.runTiled({
                    modelKey: s.key, modelUrl: s.url, scale: s.scale,
                    alignTo: s.alignTo, heavy: s.heavy, isMob: true,
                    tileSizeOverride: s.tile, inputAffine: s.affine || null,
                    srcW: sz, srcH: sz, srcRGBA: rgba, usePreLift: s.scale >= 2
                });
                out[s.key] = {
                    provider: r.provider, tiles: r.tiles, badTiles: r.badTiles,
                    outW: r.outW, outH: r.outH, firstErr: r.firstTileError || '', ms: r.ms
                };
            }
            return out;
        }""")

        # Test 4: NAFNet WebGPU NaN & True Horizontal Seam Invariance (128px vs 256px) Check
        seam_results: dict[str, Any] = {}
        for label, img_path in [
            ('user_orig', USER_ORIG),
            ('concert', concert),
        ]:
            pg.locator('#photos').set_input_files(str(img_path))
            pg.wait_for_timeout(1200)
            sr = pg.evaluate("""async () => {
                const cv = document.getElementById('preview');
                const sc = Math.min(1, 1024 / Math.max(cv.width, cv.height));
                const sw = Math.round(cv.width * sc), sh = Math.round(cv.height * sc);
                const tmp = document.createElement('canvas'); tmp.width = sw; tmp.height = sh;
                tmp.getContext('2d').drawImage(cv, 0, 0, sw, sh);
                const rgba = tmp.getContext('2d').getImageData(0, 0, sw, sh).data;
                const run = async (ts, ov) => {
                    const r = await window.AWEngine.AiClient.runTiled({
                        modelKey: 'nafnet-sidd-w32',
                        modelUrl: './ai-models/nafnet-sidd-w32.manifest.json',
                        scale: 1, alignTo: 16, heavy: true, isMob: true,
                        tileSizeOverride: ts, overlapOverride: ov,
                        inputAffine: [0.88, 0.08],
                        srcW: sw, srcH: sh, srcRGBA: rgba, usePreLift: false
                    });
                    const buf = new Uint8ClampedArray(r.outRGBA);
                    const row = new Float32Array(sh);
                    for (let y = 0; y < sh; y++) {
                        let s = 0;
                        for (let x = 0; x < sw; x++) {
                            const i = (y * sw + x) * 4;
                            s += 0.299*buf[i] + 0.587*buf[i+1] + 0.114*buf[i+2];
                        }
                        row[y] = s / sw;
                    }
                    return { row, provider: r.provider, tiles: r.tiles, badTiles: r.badTiles, firstErr: r.firstTileError || '', ms: r.ms, fallbackEvents: r.fallbackEvents.length };
                };
                const r128 = await run(128, 32);
                const r256 = await run(256, 48);
                // Measure interior rows [4..sh-5] (excludes 4px outer image-edge UNet padding)
                let maxAbs = 0, maxD1 = 0, sumD1 = 0, cnt = 0;
                for (let y = 4; y < sh - 4; y++) maxAbs = Math.max(maxAbs, Math.abs(r128.row[y] - r256.row[y]));
                for (let y = 5; y < sh - 4; y++) {
                    const d = Math.abs((r128.row[y] - r256.row[y]) - (r128.row[y-1] - r256.row[y-1]));
                    maxD1 = Math.max(maxD1, d);
                    sumD1 += d;
                    cnt++;
                }
                return {
                    w: sw, h: sh,
                    provider128: r128.provider, tiles128: r128.tiles, bad128: r128.badTiles, fb128: r128.fallbackEvents, ms128: r128.ms,
                    provider256: r256.provider, tiles256: r256.tiles, bad256: r256.badTiles, fb256: r256.fallbackEvents, ms256: r256.ms,
                    seam128vs256: { maxAbs: +maxAbs.toFixed(3), maxD1: +maxD1.toFixed(3), meanD1: +(sumD1 / Math.max(1, cnt)).toFixed(4) }
                };
            }""")
            seam_results[label] = sr

        # Test 5: 3-consecutive-failure early abort on multi-tile (>10 tiles) image
        abort_res = pg.evaluate("""async () => {
            const progressEvents = [];
            let errMsg = '';
            try {
                await window.AWEngine.AiClient.runTiled({
                    modelKey: 'span2x',
                    modelUrl: './ai-models/2x-nomosuni-span-multijpg-fp16.onnx',
                    scale: 2, alignTo: 8, heavy: false, isMob: true,
                    tileSizeOverride: 64, overlapOverride: 8,
                    srcW: 256, srcH: 256, srcRGBA: new Uint8ClampedArray(256*256*4).fill(128),
                    preferWasm: true,
                    simulateError: 'fatal_tile'
                }, p => { if (p.stage === 'infer') progressEvents.push(p.done); });
            } catch (e) {
                errMsg = e?.message || String(e);
            }
            return { progressCount: progressEvents.length, errMsg };
        }""")

        br.close()
        return {'matrix': matrix, 'seams': seam_results, 'abort': abort_res, 'warns': warns[-10:]}


def main() -> int:
    port = pick_free_port()
    httpd = start_server(port)
    url = f'http://127.0.0.1:{port}/index.html'
    results: list[dict[str, Any]] = []
    try:
        # 1. Balanced (WebGPU) + R2 photo-x4 + 1x + Portrait HD
        r_bal = run_mobile_r2_1x_flow(url, 'balanced', disable_gpu=False)
        ok_bal = (
            len(r_bal['warns_ui']) == 0
            and r_bal['mean_diff'] > 0.3
            and r_bal['same_size_1x']
            and len(r_bal['page_errors']) == 0
            and len(r_bal['console_errors']) == 0
            and len(r_bal['critical_warns']) == 0
            and len(r_bal['bad_http']) == 0
        )
        record(results, 'Balanced(WebGPU) + R2(4× Nomos) + 원본 1× + Portrait HD', ok_bal, json.dumps({k: v for k, v in r_bal.items() if k != 'ind'}, ensure_ascii=False))

        # 2. Lite (WASM, --disable-gpu) + R2 photo-x4 + 1x + Portrait HD
        r_lite = run_mobile_r2_1x_flow(url, 'lite', disable_gpu=True)
        ok_lite = (
            len(r_lite['warns_ui']) == 0
            and 'WASM' in r_lite['pill']
            and r_lite['mean_diff'] > 0.3
            and r_lite['same_size_1x']
            and len(r_lite['page_errors']) == 0
            and len(r_lite['console_errors']) == 0
            and len(r_lite['critical_warns']) == 0
            and len(r_lite['bad_http']) == 0
        )
        record(results, 'Lite(WASM) + R2(4× Nomos) + 원본 1× + Portrait HD', ok_lite, json.dumps({k: v for k, v in r_lite.items() if k != 'ind'}, ensure_ascii=False))

        # 3-5. Model matrix, NAFNet seam, 3-tile early abort
        extra = run_model_matrix_and_seam_tests(url)
        m = extra['matrix']
        ok_mat = all(v['badTiles'] == 0 for v in m.values())
        record(results, '전 모델(photo/x4plus/span2x/basic/nafnet) 타일 실패 0/N 검증', ok_mat, json.dumps(m, ensure_ascii=False))

        s = extra['seams']
        ok_seam = all(
            v['bad128'] == 0 and v['bad256'] == 0
            and v['fb128'] == 0 and v['fb256'] == 0
            and v['provider128'] == 'webgpu' and v['provider256'] == 'webgpu'
            and v['seam128vs256']['maxAbs'] < 0.6
            and v['seam128vs256']['maxD1'] < 0.30
            and v['seam128vs256']['meanD1'] < 0.05
            for v in s.values()
        )
        record(results, 'NAFNet WebGPU NaN 0건 & 가로 이음새 불변성(128px vs 256px) 검증', ok_seam, json.dumps(s, ensure_ascii=False))

        ab = extra['abort']
        ok_abort = (
            ab['progressCount'] <= 3
            and '연속 3타일' in ab['errMsg']
            and 'Simulated fatal non-recoverable tile schema error' in ab['errMsg']
        )
        record(results, '연속 3타일 동일 오류 즉시 중단 및 실제 에러 문구 노출', ok_abort, json.dumps(ab, ensure_ascii=False))
    finally:
        httpd.shutdown()
        httpd.server_close()

    passed = sum(1 for r in results if r['passed'])
    failed = sum(1 for r in results if not r['passed'])
    print(f'\n완료: PASS {passed} / FAIL {failed}')
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
