#!/usr/bin/env python3
"""
Aperture World 자동 회귀 테스트 스크립트 (Playwright 기반)

사용법:
  pip install playwright pillow
  playwright install chromium

  python3 aperture_regression_test.py --html index.html --image sample.jpg
  python3 aperture_regression_test.py --html index.html --image sample.jpg --mobile --run-edits --out ./test_report
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, Page


def create_fallback_sample_png(path: Path) -> Path:
    """--image가 없을 때 640x480 테스트용 PNG를 생성합니다."""
    import struct
    import zlib

    w, h = 640, 480
    raw_rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            r = int(180 + 70 * (x / w))
            g = int(90 + 90 * (y / h))
            b = int(150 + 80 * ((w - x) / w))
            row.extend((r, g, b))
        raw_rows.append(bytes(row))
    raw = b"".join(raw_rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def is_any_visible(page: Page, selectors: list[str]) -> bool:
    """셀렉터 목록 중 화면에 보이는 요소가 하나라도 있는지 확인합니다."""
    for sel in selectors:
        loc = page.locator(sel)
        for i in range(loc.count()):
            try:
                if loc.nth(i).is_visible():
                    return True
            except Exception:
                continue
    return False


def click_first_visible(page: Page, selectors: list[str], timeout: int = 5000) -> bool:
    """여러 셀렉터 중 실제로 화면에 보이는 첫 번째 요소를 스크롤 후 클릭합니다."""
    for sel in selectors:
        loc = page.locator(sel)
        count = loc.count()
        for i in range(count):
            el = loc.nth(i)
            try:
                if el.is_visible():
                    el.scroll_into_view_if_needed(timeout=timeout)
                    el.click(timeout=timeout)
                    return True
            except Exception:
                continue
    return False


def enter_quick_mode(page: Page, is_mobile: bool) -> bool:
    """데스크톱·모바일 공통으로 빠른 보정 모드로 전환합니다."""
    if click_first_visible(page, ['[data-act="quickMode"]']):
        return True
    if is_mobile:
        # 모바일 드롭다운 메뉴 열기 시도
        click_first_visible(page, ['#mobModeBtn', '.mobModeBtn', '[data-act="mobModeMenu"]'])
        page.wait_for_timeout(200)
        if click_first_visible(page, ['[data-mob-mode="quickMode"]']):
            return True
    # 마지막 안전장치: 앱 내부 액션 직접 호출
    return bool(
        page.evaluate(
            """() => {
                if (typeof action === 'function') { action('quickMode'); return true; }
                const btn = document.querySelector('[data-act="quickMode"]');
                if (btn) { btn.click(); return true; }
                return false;
            }"""
        )
    )


def snapshot_canvas(page: Page) -> dict:
    """#preview 캔버스 크기와 대표 픽셀/PNG 데이터를 캡처합니다."""
    return page.evaluate(
        """() => {
            const c = document.getElementById('preview');
            if (!c) return { exists: false, width: 0, height: 0, blank: true, dataUrl: '' };
            const w = c.width, h = c.height;
            if (w <= 0 || h <= 0) return { exists: true, width: w, height: h, blank: true, dataUrl: '' };
            const ctx = c.getContext('2d');
            if (!ctx || (ctx.isContextLost && ctx.isContextLost())) {
                return { exists: true, width: w, height: h, blank: true, contextLost: true, dataUrl: '' };
            }
            const pts = [[0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
            let hasAlpha = false;
            const samples = pts.map(([rx, ry]) => {
                const d = ctx.getImageData(Math.floor(w * rx), Math.floor(h * ry), 1, 1).data;
                if (d[3] > 0) hasAlpha = true;
                return [d[0], d[1], d[2], d[3]];
            });
            return {
                exists: true,
                width: w,
                height: h,
                blank: !hasAlpha,
                contextLost: false,
                samples,
                dataUrl: c.toDataURL('image/png'),
            };
        }"""
    )


def pixel_diff_ratio(data_url_a: str, data_url_b: str) -> float | None:
    """두 PNG dataURL의 픽셀 변화율(0~100%)을 비교합니다."""
    if not data_url_a or not data_url_b:
        return None
    if data_url_a == data_url_b:
        return 0.0
    try:
        import io
        from PIL import Image, ImageChops

        img_a = Image.open(io.BytesIO(base64.b64decode(data_url_a.split(",", 1)[1]))).convert("RGBA")
        img_b = Image.open(io.BytesIO(base64.b64decode(data_url_b.split(",", 1)[1]))).convert("RGBA")
        if img_a.size != img_b.size:
            return 100.0
        diff = ImageChops.difference(img_a, img_b)
        px = list(diff.getdata())
        changed = sum(1 for r, g, b, a in px if r > 2 or g > 2 or b > 2 or a > 2)
        return round(changed / max(1, len(px)) * 100.0, 2)
    except Exception:
        return -1.0


def record(results: list[dict], name: str, passed: bool, detail: str = "") -> None:
    results.append({"name": name, "passed": bool(passed), "detail": detail})
    mark = "PASS" if passed else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))


def run_tests(html_path: Path, image_path: Path, out_dir: Path, is_mobile: bool, run_edits: bool) -> dict:
    viewport = (390, 844) if is_mobile else (1440, 900)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        _sys_chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        _kw = {"headless": True}
        if _sys_chrome.exists():
            _kw["executable_path"] = str(_sys_chrome)
        browser = p.chromium.launch(**_kw)
        context = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]}, device_scale_factor=2)
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(1200)

        # 1. 사진 업로드 및 초기 미리보기 렌더링 확인
        page.set_input_files("#photos", str(image_path.resolve()))
        page.wait_for_timeout(2000)
        before = snapshot_canvas(page)
        record(
            results,
            "초기 사진 업로드 및 #preview 렌더링",
            before["exists"] and before["width"] > 1 and before["height"] > 1 and not before["blank"],
            f"{before['width']}x{before['height']}, blank={before['blank']}",
        )
        page.screenshot(path=str(out_dir / "01_loaded.png"))

        # 2. 빠른 보정 모드 진입 & 7개 메뉴 추천 순서 배너(.qkOrderBar) 표시 여부
        entered = enter_quick_mode(page, is_mobile)
        page.wait_for_timeout(600)
        bar_count = page.locator(".qkOrderBar").count()
        record(
            results,
            "빠른 보정 7개 메뉴 추천 순서 배너 노출",
            entered and bar_count >= 7,
            f"모드 진입={entered}, 감지된 .qkOrderBar 개수={bar_count} (기대값: 7)",
        )
        page.screenshot(path=str(out_dir / "02_quick_mode.png"))

        # 3. TIPS 버튼 클릭 테스트 (데스크톱은 바로 클릭, 모바일은 메뉴 열어 보정 팁 클릭)
        tips_clicked = click_first_visible(page, ['.qkOrderBar [data-act="tips"]', '[data-act="tips"]'])
        if not tips_clicked and is_mobile:
            if click_first_visible(page, ['#mobModeBtn']):
                page.wait_for_timeout(250)
                tips_clicked = click_first_visible(page, ['#mobModeMenu [data-act="tips"]'])
        if tips_clicked:
            page.wait_for_timeout(300)
            modal_visible = page.locator("dialog[open], #modal[open], .modal:visible").count() > 0
            record(results, "TIPS 안내창 열기", modal_visible, "TIPS 안내창 열림 확인" if modal_visible else "클릭했으나 안내창 미노출")
            page.keyboard.press("Escape")
            page.wait_for_timeout(200)
            if is_mobile and is_any_visible(page, ['#mxMenuX']):
                click_first_visible(page, ['#mxMenuX'])
                page.wait_for_timeout(150)
        else:
            record(results, "TIPS 안내창 열기", False, "화면에 보이는 TIPS 버튼 미발견")

        # 4. 백그라운드 전환 -> 복귀 회귀 테스트 (미리보기 유실 방지 패치 검증)
        before_resume = snapshot_canvas(page)
        page.evaluate(
            """() => {
                Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
                document.dispatchEvent(new Event('visibilitychange'));
                window.dispatchEvent(new Event('pagehide'));
            }"""
        )
        page.wait_for_timeout(300)
        page.evaluate(
            """() => {
                Object.defineProperty(document, 'hidden', { configurable: true, get: () => false });
                document.dispatchEvent(new Event('visibilitychange'));
                window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true }));
                window.dispatchEvent(new Event('focus'));
            }"""
        )
        page.wait_for_timeout(700)
        after_resume = snapshot_canvas(page)
        diff_pct = pixel_diff_ratio(before_resume["dataUrl"], after_resume["dataUrl"])
        resume_ok = (
            after_resume["exists"]
            and after_resume["width"] > 1
            and after_resume["height"] > 1
            and not after_resume["blank"]
            and (diff_pct is None or diff_pct == -1.0 or diff_pct < 2.0)
        )
        record(
            results,
            "백그라운드 복귀 후 미리보기 유지",
            resume_ok,
            f"복귀 전 {before_resume['width']}x{before_resume['height']} -> 후 {after_resume['width']}x{after_resume['height']}, 픽셀 변화율={diff_pct}%",
        )
        page.screenshot(path=str(out_dir / "03_after_resume.png"))

        # 4-2. 2D 캔버스 contextlost 자동 복구 허용 여부 및 contextrestored 복구 검증
        before_ctx = snapshot_canvas(page)
        ctx_canceled = page.evaluate(
            """() => {
                const c = document.getElementById('preview');
                if (!c) return true;
                const ev = new Event('contextlost', { cancelable: true });
                c.dispatchEvent(ev);
                return ev.defaultPrevented;
            }"""
        )
        if not ctx_canceled:
            page.wait_for_timeout(200)
            page.evaluate(
                """() => {
                    const c = document.getElementById('preview');
                    if (c) c.dispatchEvent(new Event('contextrestored'));
                }"""
            )
            page.wait_for_timeout(600)
            after_ctx = snapshot_canvas(page)
            ctx_diff = pixel_diff_ratio(before_ctx["dataUrl"], after_ctx["dataUrl"])
            ctx_ok = (
                after_ctx["exists"]
                and after_ctx["width"] > 1
                and after_ctx["height"] > 1
                and not after_ctx["blank"]
                and (ctx_diff is None or ctx_diff == -1.0 or ctx_diff < 2.0)
            )
            record(
                results,
                "contextlost 자동 복구 허용 및 복원",
                ctx_ok,
                f"defaultPrevented=False, 복원 후 {after_ctx['width']}x{after_ctx['height']}, 픽셀 변화율={ctx_diff}%",
            )
        else:
            record(
                results,
                "contextlost 자동 복구 허용 및 복원",
                False,
                "contextlost 이벤트에서 preventDefault() 호출 감지 (브라우저 자동 복구 차단됨)",
            )

        # 5. 맞춤(fit) 버튼 클릭 후 캔버스 정상 확인
        if click_first_visible(page, ['#mxFit', '#zoomcaption', '[data-act="fit"]']):
            page.wait_for_timeout(400)
            after_fit = snapshot_canvas(page)
            record(
                results,
                "맞춤(fit) 버튼 복구/유지",
                not after_fit["blank"] and after_fit["width"] > 1,
                f"{after_fit['width']}x{after_fit['height']}, blank={after_fit['blank']}",
            )
        else:
            record(results, "맞춤(fit) 버튼 복구/유지", False, "화면에 보이는 맞춤 버튼 미발견")

        # 6. 선택적 핵심 보정 스모크 테스트 (--run-edits)
        if run_edits:
            for act_name, label, mob_card_id in [
                ("stageLightAuto", "원클릭 자동 조명 제거 실행", "qk-stage"),
                ("quickNrRun", "일반 필터 빠른 노이즈 분석 실행", "qk-nr"),
            ]:
                btn_sel = [f'[data-act="{act_name}"]']
                if is_mobile and not is_any_visible(page, btn_sel):
                    # 모바일 시트가 열려 있으면 하단 독(#mobToolDock)이 숨겨지므로 먼저 닫기
                    if is_any_visible(page, ['#mobTrayDone']):
                        click_first_visible(page, ['#mobTrayDone'])
                        page.wait_for_timeout(250)
                    click_first_visible(page, [f'[data-mob-card="{mob_card_id}"]'])
                    page.wait_for_timeout(450)
                if click_first_visible(page, btn_sel):
                    page.wait_for_timeout(1500)
                    snap = snapshot_canvas(page)
                    record(results, label, not snap["blank"] and snap["width"] > 1, f"{snap['width']}x{snap['height']}")
                else:
                    record(results, label, False, f"화면에 보이는 버튼([data-act={act_name}]) 미발견")
            if is_mobile and is_any_visible(page, ['#mobTrayDone']):
                click_first_visible(page, ['#mobTrayDone'])
                page.wait_for_timeout(250)
            page.screenshot(path=str(out_dir / "04_after_edits.png"))

        # 7. JS 런타임 에러 0건 체크
        record(
            results,
            "페이지 JS 에러 0건",
            len(page_errors) == 0,
            f"{len(page_errors)}건" + (f" ({page_errors[0][:120]})" if page_errors else ""),
        )
        record(
            results,
            "콘솔 error 0건",
            len(console_errors) == 0,
            f"{len(console_errors)}건" + (f" ({console_errors[0][:120]})" if console_errors else ""),
        )

        browser.close()

    summary = {
        "html": str(html_path),
        "image": str(image_path),
        "viewport": f"{viewport[0]}x{viewport[1]}",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "results": results,
        "page_errors": page_errors,
        "console_errors": console_errors,
    }
    (out_dir / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Aperture World 자동 회귀 테스트")
    parser.add_argument("--html", default="index.html", help="테스트할 HTML 파일 경로")
    parser.add_argument("--image", default="", help="테스트용 샘플 사진 경로 (미지정 시 자동 생성)")
    parser.add_argument("--out", default="./regression_report", help="리포트/스크린샷 출력 폴더")
    parser.add_argument("--mobile", action="store_true", help="모바일 뷰포트(390x844)로 테스트")
    parser.add_argument("--run-edits", action="store_true", help="조명 제거·노이즈 필터 스모크 테스트 포함")
    args = parser.parse_args()

    html_path = Path(args.html)
    if not html_path.exists():
        print(f"오류: HTML 파일을 찾을 수 없습니다: {html_path}", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            print(f"오류: 이미지 파일을 찾을 수 없습니다: {image_path}", file=sys.stderr)
            return 2
    else:
        image_path = create_fallback_sample_png(out_dir / "_sample_test.png")

    summary = run_tests(html_path, image_path, out_dir, args.mobile, args.run_edits)
    print(f"\n완료: PASS {summary['passed']} / FAIL {summary['failed']}  (리포트: {out_dir / 'report.json'})")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
