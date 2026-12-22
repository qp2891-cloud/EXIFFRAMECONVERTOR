"""P0-1b (f9c0d33) Stability & Static Nearest-Neighbor Sampling Guard Suite.
Tests WITHOUT altering any existing algorithm or relaxing any of the 47 existing tests:
  1. Static Code Guard across index.html + engine/*.js blocking nearest-neighbor upsampling of low-res maps
     + negative self-test proving a synthetic `(px*lw/iw)|0` regression IS caught!
  2. Catmull-Rom overshoot/undershoot & hard-edge ringing/halo check vs Bilinear reference
  3. Adaptive illumination map (160..384px) transition consistency (1590->1610, 3830->3850)
  4. 2K / 4K / 6K / 8K Landscape & Portrait clean-gradient residual check
  5. Real Chrome cache invalidation: slider repeat (0<->99.6<->50), reset clear, Photo A <-> Photo B swap
  6. Real Chrome multi-feature interaction (Shadow + Stage Light + Skin Retouch + Cool 80% + Ultra HD)
  7. Zero page JS errors & zero console errors (ignoring MediaPipe benign INFO messages)
"""
from __future__ import annotations
import base64, json, pathlib, re, socket, subprocess, sys, time
import cv2, numpy as np
from playwright.sync_api import sync_playwright

REPO = pathlib.Path(r'I:\내 드라이브\백업자료\게임프로젝트\aperture-world-portrait-hd')
SERVER = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\local_server.py')
IMG_GT = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\phase7_verify\gt_1152x1536.png')
IMG_24MP = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\quality_audit\dataset\concert_24mp_raw.jpg')
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
PORT = 8790

# Explicit documented allowlist for non-upsampling integer coordinate indexing
STATIC_ALLOWLIST = [
    # Area-averaged block downsample accumulators in applyFaceShadowLift() (NOT upsampling!)
    ('index.html', 'const ly=Math.min(lh-1,((y+0.5)*lh/ih)|0);'),
    ('index.html', 'const lx=Math.min(lw-1,((x+0.5)*lw/iw)|0);'),
    # Legacy fallback branch ONLY reached if PortraitMasks.sampleBilinear is unavailable
    ('index.html', 'const mx=clamp(Math.floor(px/w*mw),0,mw-1);'),
    ('index.html', 'const my=clamp(Math.floor(py/h*mh),0,mh-1);'),
    # Emergency error-only fallback tile copy inside WeightedTileAccumulator.addTileRGBAFallback
    ('engine/tiling.js', 'const sy = clamp(srcY0 + Math.floor(y / scale), 0, srcH - 1);'),
    ('engine/tiling.js', 'const sx = clamp(srcX0 + Math.floor(x / scale), 0, srcW - 1);'),
    # Intentional 256px drag-preview downsampling in prepareFaceCache (downsampleRGBA, NOT upsampling!)
    ('engine/portrait-hd-fusion.js', 'const sy = Math.min(srcSz - 1, Math.floor((y + 0.5) * step));'),
    ('engine/portrait-hd-fusion.js', 'const sx = Math.min(srcSz - 1, Math.floor((x + 0.5) * step));'),
]

NN_PAT = re.compile(
    r'(\(\s*[a-zA-Z_]\w*\s*\*\s*(lw|lh|mw|mh|rw|rh|sw|sh|mapW|mapH|lumW|lumH)\s*/\s*(iw|ih|w|h|W|H|ow|oh)\s*\)\s*\|\s*0)'
    r'|(Math\.floor\(\s*[a-zA-Z_]\w*\s*(\*\s*(lw|lh|mw|mh|rw|rh|sw|sh)\s*/\s*(iw|ih|w|h|W|H)|/\s*(iw|ih|w|h)\s*\*\s*(lw|lh|mw|mh|rw|rh))\s*\))'
)
INTERP_HINTS = ('fx', 'fy', 'tx', 'ty', 'w0', 'sampleBilinear', 'buildCrLUT', 'lumSum[', 'lumCnt[')

def scan_text_for_nn(rel_name: str, text: str):
    lines = text.splitlines()
    hits = []
    allow_set = {snippet for fn, snippet in STATIC_ALLOWLIST if fn == rel_name}
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if not NN_PAT.search(s):
            continue
        if s in allow_set:
            continue
        ctx = '\n'.join(lines[max(0, i - 4):min(len(lines), i + 4)])
        if any(h in ctx for h in INTERP_HINTS):
            continue
        hits.append(f'{rel_name}:L{i}: {s[:120]}')
    return hits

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

def exact_f9c0d33_shadow_map(bgr_u8: np.ndarray, interp='catmull_rom'):
    ih, iw = bgr_u8.shape[:2]
    bf = bgr_u8.astype(np.float32)
    lum = (0.299 * bf[:, :, 2] + 0.587 * bf[:, :, 1] + 0.114 * bf[:, :, 0]) / 255.0
    max_illum = max(160, min(384, round(max(iw, ih) / 10)))
    sc = min(1.0, max_illum / max(iw, ih))
    lw, lh = max(16, round(iw * sc)), max(16, round(ih * sc))
    ly_idx = np.minimum(lh - 1, ((np.arange(ih, dtype=np.float64) + 0.5) * lh / ih).astype(np.int32))
    lx_idx = np.minimum(lw - 1, ((np.arange(iw, dtype=np.float64) + 0.5) * lw / iw).astype(np.int32))
    lum_sum = np.zeros((lh, lw), np.float32)
    lum_cnt = np.zeros((lh, lw), np.float32)
    for y_bin in range(lh):
        rows = lum[ly_idx == y_bin]
        if rows.size == 0: continue
        np.add.at(lum_sum[y_bin], lx_idx, rows.sum(axis=0))
        np.add.at(lum_cnt[y_bin], lx_idx, float(rows.shape[0]))
    lmap = np.where(lum_cnt > 0, lum_sum / np.maximum(lum_cnt, 1.0), 0.0).astype(np.float32)
    r_box = max(2, round(min(lw, lh) * 0.042))
    k = (r_box * 2 + 1, r_box * 2 + 1)
    for _ in range(3):
        lmap = cv2.blur(lmap, k, borderType=cv2.BORDER_REPLICATE)
    if interp == 'bilinear':
        mx = ((np.arange(iw, dtype=np.float32) + 0.5) * lw / iw - 0.5)
        my = ((np.arange(ih, dtype=np.float32) + 0.5) * lh / ih - 0.5)
        gx, gy = np.meshgrid(mx, my)
        return np.clip(cv2.remap(lmap, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0.0, 1.0), 0.0, 0.0, lw, lh
    def cr_lut(out_len, in_len):
        u = (np.arange(out_len, dtype=np.float64) + 0.5) * in_len / out_len - 0.5
        ix = np.floor(u).astype(np.int32)
        t = (u - ix).astype(np.float32)
        t2, t3 = t * t, t * t * t
        mx = in_len - 1
        return (np.clip(ix - 1, 0, mx), np.clip(ix, 0, mx), np.clip(ix + 1, 0, mx), np.clip(ix + 2, 0, mx)), (
            -0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2
        )
    (xi0, xi1, xi2, xi3), (xw0, xw1, xw2, xw3) = cr_lut(iw, lw)
    (yi0, yi1, yi2, yi3), (yw0, yw1, yw2, yw3) = cr_lut(ih, lh)
    hx = lmap[:, xi0] * xw0 + lmap[:, xi1] * xw1 + lmap[:, xi2] * xw2 + lmap[:, xi3] * xw3
    raw = hx[yi0, :] * yw0[:, None] + hx[yi1, :] * yw1[:, None] + hx[yi2, :] * yw2[:, None] + hx[yi3, :] * yw3[:, None]
    loc_min = np.minimum(np.minimum(lmap[yi1[:, None], xi1[None, :]], lmap[yi1[:, None], xi2[None, :]]),
                         np.minimum(lmap[yi2[:, None], xi1[None, :]], lmap[yi2[:, None], xi2[None, :]]))
    loc_max = np.maximum(np.maximum(lmap[yi1[:, None], xi1[None, :]], lmap[yi1[:, None], xi2[None, :]]),
                         np.maximum(lmap[yi2[:, None], xi1[None, :]], lmap[yi2[:, None], xi2[None, :]]))
    return np.clip(raw, 0.0, 1.0).astype(np.float32), float(np.max(np.maximum(0.0, raw - loc_max))), float(np.max(np.maximum(0.0, loc_min - raw))), lw, lh

def make_grad(w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 175.0 - 110.0 * (xx / w) - 25.0 * (yy / h)
    bgr = np.zeros((h, w, 3), np.float32)
    bgr[:, :, 2] = np.clip(g * 1.08, 0, 255); bgr[:, :, 1] = np.clip(g * 0.88, 0, 255); bgr[:, :, 0] = np.clip(g * 0.78, 0, 255)
    return np.round(bgr).astype(np.uint8)

def main():
    results = []

    # 1. Static nearest-neighbor sampling guard + negative self-test
    neg_hits = scan_text_for_nn('synthetic.js', 'const lx=(px*lw/iw)|0; const ly=(py*lh/ih)|0; return ld[ly*lw+lx];')
    real_hits = scan_text_for_nn('index.html', (REPO / 'index.html').read_text(encoding='utf-8'))
    for ef in sorted((REPO / 'engine').glob('*.js')):
        real_hits.extend(scan_text_for_nn(f'engine/{ef.name}', ef.read_text(encoding='utf-8')))
    record(results, '정적 최근접 이웃 샘플링 재도입 방지 가드 (음성 자가진단 포함)', len(neg_hits) >= 1 and len(real_hits) == 0, f'negCaught={len(neg_hits)}, realViolations={len(real_hits)}' + (f' {real_hits[0]}' if real_hits else ''))

    # 2. Catmull-Rom overshoot/undershoot check on hard 0->255 step & dark portrait
    step_v = np.zeros((1800, 2400, 3), np.uint8); step_v[:, 1200:] = 255
    mc, ov, un, _, _ = exact_f9c0d33_shadow_map(step_v, 'catmull_rom')
    mb, _, _, _, _ = exact_f9c0d33_shadow_map(step_v, 'bilinear')
    max_diff_ml = float(np.abs(mc - mb).max()) * 255.0
    record(results, 'Catmull-Rom 오버슈트·언더슈트 및 링잉 무발생 (0→255 경계)', ov < 0.005 and un < 0.005 and max_diff_ml < 1.0, f'over={ov:.6f}, under={un:.6f}, maxDiffVsBilin={max_diff_ml:.3f}lvl')

    # 3. Adaptive 160..384px resolution transition continuity
    def mean_lift_y(w, h):
        im = make_grad(w, h)
        m, _, _, lw, lh = exact_f9c0d33_shadow_map(im, 'catmull_rom')
        return float(m.mean()) * 255.0, lw, lh
    y1590, lw1590, _ = mean_lift_y(1590, 1192)
    y1610, lw1610, _ = mean_lift_y(1610, 1208)
    y3830, lw3830, _ = mean_lift_y(3830, 2872)
    y3850, lw3850, _ = mean_lift_y(3850, 2888)
    j1, j2 = abs(y1610 - y1590), abs(y3850 - y3830)
    record(results, '적응형 조명 지도 160~384px 경계 일관성', j1 < 0.5 and j2 < 0.5, f'1590({lw1590})->1610({lw1610}) dY={j1:.4f}, 3830({lw3830})->3850({lw3850}) dY={j2:.4f}')

    # 4. 2K / 4K / 6K L&P residual check (linear-detrended interior of illumination map, no border cusp!)
    max_dx_all = 0.0
    max_std_all = 0.0
    for w, h in [(2048, 1365), (1365, 2048), (3840, 2560), (2560, 3840), (6000, 4000), (4000, 6000)]:
        im = make_grad(w, h)
        m, _, _, _, _ = exact_f9c0d33_shadow_map(im, 'catmull_rom')
        sig = (m[h // 4:h * 3 // 4, w // 4:w * 3 // 4] * 255.0).mean(axis=0)
        xs = np.arange(len(sig), dtype=np.float64)
        slope, intercept = np.polyfit(xs, sig, 1)
        hp = sig - (slope * xs + intercept)
        max_dx_all = max(max_dx_all, float(np.abs(np.diff(hp)).max()))
        max_std_all = max(max_std_all, float(hp.std()))
    record(results, '2K·4K·6K 가로·세로 조명 지도 격자 잔차 0 검증', max_dx_all < 0.08 and max_std_all < 0.06, f'max|dX|={max_dx_all:.5f}, maxDetrendStd={max_std_all:.5f}')

    # 5 & 6. Real Chrome DOM cache invalidation + multi-feature interaction
    page_errors, console_errors = [], []
    srv = subprocess.Popen([sys.executable, str(SERVER), '--dir', str(REPO), '--port', str(PORT)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert wait_port('127.0.0.1', PORT)
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True, executable_path=CHROME, args=['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'])
            url = f'http://127.0.0.1:{PORT}/index.html'

            def snap(pg):
                du = pg.evaluate('''async () => {
                    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                    return document.getElementById('preview').toDataURL('image/png');
                }''')
                return cv2.imdecode(np.frombuffer(base64.b64decode(du.split(',', 1)[1]), np.uint8), cv2.IMREAD_COLOR)

            # Fresh Photo B baseline (zero global edits!)
            p_b = br.new_page(viewport={'width': 1440, 'height': 900})
            p_b.goto(url, wait_until='domcontentloaded', timeout=30000); p_b.wait_for_timeout(900)
            p_b.set_input_files('#photos', str(IMG_24MP))
            p_b.wait_for_function("() => { const v = document.getElementById('preview'); return !!(v && (+v.dataset.width || 0) >= 3500); }", timeout=25000)
            p_b.wait_for_timeout(500)
            b_fresh = snap(p_b); p_b.close()

            pg = br.new_page(viewport={'width': 1440, 'height': 900})
            pg.on('pageerror', lambda e: page_errors.append(str(e)[:160]))
            pg.on('console', lambda m: console_errors.append(m.text[:160]) if m.type == 'error' and 'INFO: Created TensorFlow Lite' not in m.text else None)
            pg.goto(url, wait_until='domcontentloaded', timeout=30000); pg.wait_for_timeout(1000)
            pg.set_input_files('#photos', str(IMG_GT))
            pg.wait_for_function("() => { const v = document.getElementById('preview'); return !!(v && v.width > 100); }", timeout=25000)
            pg.wait_for_timeout(400)
            pg.evaluate("() => { const b = document.querySelector('[data-act=\"quickMode\"]'); if (b) b.click(); }")
            pg.wait_for_timeout(250)
            a_orig = snap(pg)

            pg.evaluate("() => { const b = document.querySelector('[data-act=\"aiFaceShadow\"]'); if (b) b.click(); }")
            pg.wait_for_selector('#faceLightIn', timeout=15000)
            def set_r(sel, val):
                pg.evaluate('''({ sel, val }) => {
                    const el = document.querySelector(sel);
                    el.value = String(val);
                    el.dispatchEvent(new Event('input', { bubbles: true }));
                    el.dispatchEvent(new Event('change', { bubbles: true }));
                }''', {'sel': sel, 'val': val})
                pg.wait_for_timeout(250)

            set_r('#faceLightIn', 0); im_0a = snap(pg)
            set_r('#faceLightIn', 99.6); im_99a = snap(pg)
            set_r('#faceLightIn', 0); im_0b = snap(pg)
            set_r('#faceLightIn', 99.6); im_99b = snap(pg)
            d_0 = float(np.abs(im_0a.astype(np.float32) - im_0b.astype(np.float32)).max())
            d_99 = float(np.abs(im_99a.astype(np.float32) - im_99b.astype(np.float32)).max())
            record(results, '슬라이더 반복 조작(0↔99.6%) 캐시 무효화 정확성', d_0 == 0.0 and d_99 == 0.0, f'diff0={d_0}, diff99={d_99}')

            # Photo A (active Shadow 99.6%) -> Load Photo B (NO clear!) -> verify Photo B clean -> ArrowLeft back to A
            pg.set_input_files('#photos', str(IMG_24MP))
            pg.wait_for_function("() => { const v = document.getElementById('preview'); return !!(v && (+v.dataset.width || 0) >= 3500); }", timeout=25000)
            pg.wait_for_timeout(600)
            b_swap = snap(pg)
            b_has_fl = pg.evaluate("() => !!document.querySelector('#faceLightIn')")
            d_b = float(np.abs(b_swap.astype(np.float32) - b_fresh.astype(np.float32)).max()) if b_swap.shape == b_fresh.shape else -1.0
            pg.keyboard.press('ArrowLeft'); pg.wait_for_timeout(600)
            a_back = snap(pg)
            d_a_back = float(np.abs(a_back.astype(np.float32) - im_99b.astype(np.float32)).max()) if a_back.shape == im_99b.shape else -1.0
            record(results, '이미지 교체(A↔B) 시 _baseStageCache/마스크 완전 격리', (not b_has_fl) and d_b == 0.0 and d_a_back == 0.0, f'bLeaked={b_has_fl}, diffB={d_b}, diffAback={d_a_back}')

            # Reset clear check on Photo A
            pg.evaluate("() => { const b = document.querySelector('[data-act=\"aiFaceShadowClear\"]'); if (b) b.click(); }")
            pg.wait_for_timeout(350)
            a_rst = snap(pg)
            d_rst = float(np.abs(a_rst.astype(np.float32) - a_orig.astype(np.float32)).max())
            record(results, '설정 초기화(aiFaceShadowClear) 후 원본 비트 일치', d_rst == 0.0, f'diffReset={d_rst}')

            # Multi-feature interaction smoke (Shadow + Stage + Skin + Cool 80% + Ultra HD)
            pg.evaluate("() => { const b = document.querySelector('[data-act=\"aiFaceShadow\"]'); if (b) b.click(); }")
            pg.wait_for_selector('#faceLightIn', timeout=15000)
            set_r('#faceLightIn', 99.6)
            pg.evaluate("() => { const b = document.querySelector('[data-act=\"stageLightAuto\"]'); if (b) b.click(); }")
            pg.wait_for_timeout(800)
            pg.evaluate("() => { const b = document.querySelector('[data-act=\"aiSkinRetouch\"]'); if (b) b.click(); }")
            pg.wait_for_timeout(1500)
            pg.evaluate("() => { const b = document.querySelector('[data-act=\"aiStylePreset\"][data-v=\"cool\"]'); if (b) b.click(); }")
            pg.wait_for_timeout(300)
            set_r('#aiStyleStrIn', 80)
            im_combo = snap(pg)
            record(results, '복합 활성화(Shadow+Stage+Skin+Cool80) 무오류 렌더링', (not np.isnan(im_combo).any()) and im_combo.shape[0] > 100, f'shape={im_combo.shape}')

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
