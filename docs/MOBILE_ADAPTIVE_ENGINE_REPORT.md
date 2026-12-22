# Aperture World Portrait HD — Adaptive Performance Engine 설계·구현·검증 보고서

- **브랜치**: `feat/nextgen-restoration-engine` (기준 P0 커밋 `eb1da42`)
- **핵심 모듈**: [`engine/adaptive-perf.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/adaptive-perf.js)
- **비교 시트**: [`docs/comparison_v4/adaptive_same_model_v137_vs_new.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/adaptive_same_model_v137_vs_new.png)
- **자동 검증 스위트**: [`tests/test_adaptive_engine.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/test_adaptive_engine.py) (9/9 PASS)

---

## 1. 설계 목표 및 5대 핵심 원칙

1. **단일 적응형 엔진**: RTX 5070 Ti급 외장 GPU PC부터 내장 그래픽 노트북, CPU 전용 환경, Android·iOS 모바일까지 기기별 별도 제품이 아닌 하나의 엔진이 런타임에 동적 조절.
2. **기존 경량 모델·복원 기능 유지**: `2x-nomosuni-span-multijpg-fp16` (`0.80 MB`), `realesr-general-x4v3` (`4.64 MB`), `modnet-fp16` (`12.38 MB`), `nafnet-sidd-w32` (`56.23 MB` 3분할) 그대로 유지.
3. **신규 합성 엔진 혜택 공유**: Hann 오버랩 타일 블렌딩, YCrCb 색수차 경계 보호, 8부위/11부위 융합, `256px`/`192px` 드래그 프리뷰 캐시를 저사양·CPU 사용자도 동일하게 체감.
4. **고비용 생성형 AI 선택 실행**: `RestoreFormer++` 및 2단계 `1024px` SR은 기본 OFF 유지, `Lite`/`Balanced` 티어에서는 2단계 SR 비활성·얼굴 수 제한으로 메모리 보호.
5. **로컬 처리 유지 (서버 비용 0)**: 호환성 탐지, 벤치마크, 모델 추론, 폴백 전부 브라우저 로컬(`WebGPU`/`WebGL2`/`WASM SIMD`)에서 수행.

---

## 2. 10대 적응형 성능 관리 구현 상세

### 2-1. 티어 정책 매트릭스 (`Auto / Lite / Balanced / Ultra`)
| 항목 | `Lite` (저사양·모바일·CPU·iOS) | `Balanced` (일반 PC·플래그십 모바일) | `Ultra` (고성능 외장 GPU) |
|---|---|---|---|
| 작업 해상도 캡 (`1× / 2× / 4×`) | `1280 / 768 / 512 px` | `2560 / 1536 / 1024 px` | `4096 / 1920 / 1280 px` |
| 타일 크기 (`1× / 2× / 4×`) | `192 / 128 / 96 px` | `320 / 224 / 144 px` | `512 / 320 / 224 px` |
| 오버랩 (`1× / 2× / 4×`) | `24 / 16 / 12 px` | `48 / 24 / 16 px` | `64 / 32 / 24 px` |
| 버퍼 메모리 한도 | `64 MB` | `160 MB` | `256 MB` |
| 드래그 프록시 / 생성형 프리뷰 | `640 px` / `192 px` | `960 px` / `256 px` | `1280 px` / `256 px` |
| 생성형 최대 얼굴 / 2단계 1024px | `1명` / **차단** (경고) | `2명` / **차단** | `4명` / **허용** |
| 동시 세션 / 동시 처리 / 유휴 해제 | `1` / `1` / **`15초`** | `2` / `1` / **`45초`** | `3` / `2` / **`120초`** |
| WASM 스레드 상한 (`COOP/COEP`) | `2` (비격리·iOS `1`) | `4` (비격리·iOS `1`) | `4` (비격리·iOS `1`) |

### 2-2. 핵심 기능 구현 매핑
1. **호환성 검사** ([`engine/adaptive-perf.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/adaptive-perf.js)): `navigator.gpu` (`shader-f16`, `maxBufferSize`, 소프트웨어 어댑터 필터), `webgl2` (`MAX_TEXTURE_SIZE`, `WEBGL_debug_renderer_info`), `WebAssembly.validate()` 기반 실제 SIMD v128 검사, `crossOriginIsolated + SharedArrayBuffer` 멀티스레드 검사.
2. **초기 경량 벤치마크**: `256×256` YCbCr+블러 CPU 루프 + `256×256` WebGL2 텍스처 업로드·렌더(`gl.finish()`), 결과를 `sessionStorage`에 캐싱해 재방문 시 오버헤드 0. (온디맨드 `probeRealModelCompat()`로 64×64 `2× SPAN` 실모델 호환성 검증 가능.)
3. **모드 UI & 동적 연동** ([`index.html`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/index.html)): AI 패널 내 **`[자동 | Lite | Balanced | Ultra]`** 1줄 선택기와 실시간 배지(`#aiPerfBadge`) 추가. `tiling.js`, `ai-client.js`, `ai-worker.js`, `portrait-hd-fusion.js`, `generative-hybrid.js`, `getDragProxy()` 전부 `AdaptivePerf.getPolicy()` 참조.
4. **4단계 OOM / GPU Device Lost 폴백** ([`engine/ai-worker.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/ai-worker.js)):
   - ① WebGPU OOM → 미사용 세션 해제 + 타일 50% 축소 후 WebGPU 재시도
   - ② WebGPU Device Lost/반복 OOM → `WASM SIMD` 세션 전환 후 재시도
   - ③ WASM OOM → 세션 해제 + 타일 50% 추가 축소(`≥64px`) 재시도
   - ④ 최후 수단 → 원본 타일 안전 대체(`addTileRGBAFallback`) + `badTiles` 보고
   - 추가로 [`engine/gpu-compositor.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/gpu-compositor.js)는 `webglcontextlost` 발생 시 **30초 쿨다운(`_lostCooldownUntil`)** 을 두어 무한 재생성 크래시 루프를 차단하고 즉시 `PortraitDetail` CPU 폴백으로 전환. *(자동 테스트에서 실제 버그로 검출해 수정 완료!)*
5. **프리뷰 / 최종 출력 해상도 분리**: 드래그 중 `dragProxyMaxPx` + `genDragPreviewPx`(`192/256px`), 드래그 종료 시 고해상도 커밋, 내보내기 시 `encode()` 원본 해상도 렌더링.
6. **지연 로딩 & 유휴 메모리 해제**: 모델은 최초 실행 시만 로드(Cache API 캐싱), `idleReleaseMs` 동안 작업 없으면 워커가 자동 `session.release()` 호출 후 `idleReleased` 이벤트 보고.
7. **슬라이더 조작 시 AI 재추론 방지**: `aiNrStrIn`, `aiNrFgIn`, `aiHdStrIn`, `aiPd*In`, `aiGenHybridStrIn`, `aiGenPart_*In` 모두 캐시된 레이어/ROI 알파·융합만 실행(20회 연속 조작 시 `runTiled` 호출 **`0회`** 검증).
8. **발열 / 지속부하 감시**: 초기 2회 `ms/MPix` 기준선 대비 3회 연속 `1.65×` 이상 느려지면 `thermalThrottled: true` 표시 및 티어 자동 하향(`ultra → balanced → lite`).

---

## 3. 테스트 환경별 실측 결과 (실측 / 에뮬레이션 / 미검증 구분)

### 3-1. 실제 호스트 테스트 (**REAL**) 및 에뮬레이션 (**EMULATED**)
> 호스트 PC: Windows · `NVIDIA GeForce RTX 5070 Ti` · `adb devices = 0` · Playwright `webkit = 미설치`

| 구분 | 환경 | `Auto → 적용 티어` | WebGPU / GL2 / SIMD | 벤치 (`CPU / GPU ms`) | `2× SPAN` 실추론 (타일) | 드래그 융합 (`fps`) | `JSHeap` | JS 에러 |
|---|---|---|---|---:|---:|---:|---:|---:|
| **REAL** | 고성능 외장 GPU (`RTX 5070 Ti`) | **`ultra → ultra`** | `true / true / true` | `0.99 / 0.32` | WebGPU `810.7 ms` (`320px`) | **`3.34 ms` (`120 fps`)** | `63 MB` | `0` |
| **REAL** | GPU 비활성화 CPU 전용 (`--disable-gpu`) | **`lite → lite`** | `false / false / true` | `0.96 / -1` | WASM `724.6 ms` (`128px`) | **`2.76 ms` (`120 fps`)** | `56 MB` | `0` |
| **EMULATED** | 내장 그래픽 모사 (`3× CPU` 스로틀) ⚠ | `ultra → ultra` *(주석)* | `true / true / true` | `3.29 / 1.20` | WASM `1448.3 ms` (`320px`) | **`11.64 ms` (`86 fps`)** | `58 MB` | `0` |
| **EMULATED** | Android 플래그십 (`390×844 dpr3 + 4× CPU`) | **`balanced → balanced`** | `true / true / true` | `4.44 / 1.78` | WebGPU `780.9 ms` (`224px`) | **`12.68 ms` (`79 fps`)** | `62 MB` | `0` |
| **EMULATED** | Android 중급형 (`360×800 dpr2 + CPU + 6×`) | **`lite → lite`** | `false / false / true` | `7.04 / -1` | WASM `751.1 ms` (`128px`) | **`13.21 ms` (`76 fps`)** | `54 MB` | `0` |

> ⚠ **정직한 측정 주석**: `emu_igpu_laptop`에서 사용한 `--disable-unsafe-webgpu` 플래그가 호스트 Chrome의 RTX 5070 Ti WebGPU를 비활성화하지 못해 `gpuMs=1.20`으로 측정되었고, 이로 인해 `Auto`가 `ultra`로 분류되었습니다(`force_cpu_ep`로 모델 추론만 WASM 측정). 실제 Intel/AMD iGPU 노트북에서의 분류 결과는 미검증입니다.

### 3-2. 미검증 기기 목록 (**UNVERIFIED**)
- 보급형 외장 GPU PC 실기기 (하드웨어 미보유)
- 내장 그래픽(Intel Iris Xe / AMD Radeon) 노트북 실기기 (하드웨어 미보유)
- Android 중급형 · 플래그십 스마트폰 실기기 (`adb devices` 연결 기기 0대)
- iOS Safari / WebKit 실기기 및 에뮬레이션 (Windows 호스트에서 macOS/iOS·Playwright WebKit 실행 불가)

---

## 4. 동일 AI 모델 기준 기존 v1.3.7 vs 신규 엔진 A/B 비교

> 동일한 번들 모델([`aperture-world-v1.3.7-backup/ai-models/`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-v1.3.7-backup/ai-models))을 사용해 **엔진 아키텍처 개선 효과만** 분리 측정.
> 시각 비교 시트: [`docs/comparison_v4/adaptive_same_model_v137_vs_new.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/adaptive_same_model_v137_vs_new.png)

| 모델 | 비교 항목 | 기존 v1.3.7 (768px 축소 + 하드 크롭) | 신규 엔진 (원해상도 + Hann + 엣지 가드) | 변화 |
|---|---|---:|---:|---|
| `realesr-general-x4v3` (`4.64 MB`) | PSNR ↑ | `29.90 dB` | **`30.15 dB`** | **`+0.25 dB`** |
| `realesr-general-x4v3` (`4.64 MB`) | SSIM ↑ | `0.8051` | `0.8049` | 동등 (`-0.0002`) |
| `realesr-general-x4v3` (`4.64 MB`) | 타일 경계 점프 (`x=256`) ↓ | `3.19` | **`1.09`** | **`-65.8%`** (경계선 대폭 완화) |
| `realesr-general-x4v3` (`4.64 MB`) | 눈 영역 Tenengrad (GT=`34.64`) | `20.09` | `18.72` | `1.37` 낮음 (하드경계/업샘플 과대비 차이) |
| `realesr-general-x4v3` (`4.64 MB`) | 총 연산 ms / 메인 스레드 Long Task | `66.6 ms` / 블로킹 | `305.1 ms` (더 큰 원해상도) / **`0 ms`** | UI 논블로킹 확보 |
| `nafnet-sidd-w32` (`56.23 MB`) | `LIMITED EDITION` 색수차 `dCb / dCr` ↓ | `6.60 / 7.32` | **`0.69 / 0.76`** | **`-89.5%`** |

---

## 5. 경량 모델 및 INT8 / FP16 최적화 실측 검증

> 저장소 모델 파일은 변경하지 않고, `realesr-general-x4v3`의 동적 INT8 양자화 사본만 scratch에서 생성·검증.

| 모델 | 정밀도 | 용량 (MB) | 실행 EP | 속도 (ms) | 기준 대비 화질 | 비고 |
|---|---|---:|---|---:|---|---|
| `2x-nomosuni-span-multijpg` | FP16 | **`0.80`** | CPU / WebGPU / WASM | `80.0` / `810.7` / `724.6` | 기준 | 기본 경량 최우선 모델 |
| `realesr-general-x4v3` | FP32 | `4.64` | CPU | **`206.1`** | 기준 | 호환성 최상 |
| `realesr-general-x4v3` *(scratch 실험)* | **Dyn INT8** | **`1.22` (-73.7%)** | CPU | **`237.8` (+15.4% 느림)** | **`42.54 dB / 0.9704`** | 용량 3.8× 절감, 단 CPU 속도는 정적 QDQ 캘리브레이션 필요 |
| `nafnet-sidd-w32` | FP16 (3분할) | `56.23` | Worker | *(번들 `20+20+16.2MB`)* | 기준 | `Lite` 모드에서는 선택 경고 |
| `RestoreFormer++` | FP16w | `140.69` | DirectML | `79.1` | 기준 | 고품질 백엔드 전용 |
| `RestoreFormer++` | **INT8w** | **`70.93` (-49.6%)** | DirectML | **`78.3`** | **`33.47 dB / 0.9615`** | **권장 기본 생성형 가중치** (동일 속도 · 절반 용량) |

---

## 6. 폴백 · 유휴 해제 · 발열 스로틀링 검증

### 6-1. 런타임 폴백 & 메모리 회수 (`tests/test_adaptive_engine.py`)
- **WebGPU `device_lost` 시뮬레이션**: `badTiles: 0`, `webgpu → wasm` 자동 전환, 티어 **`ultra → balanced`** 하향.
- **WebGPU `oom_buffer` 시뮬레이션**: `badTiles: 0`, 타일 **`256px → 128px`** 자동 축소 후 완주.
- **유휴 세션 자동 해제** (`idleReleaseMs=600`): **`activeSessions: 1 → 0`**.
- **WebGL2 컨텍스트 손실**: 30초 쿨다운으로 재크래시 차단(`gpuRet: false`), `PortraitDetail` CPU 폴백 무에러 동작.
- **슬라이더 20회 연속 조작**: `runTiled` AI 재추론 호출 **`0회`**.

### 6-2. 10라운드 연속 부하 & 발열 스로틀링 감시 (CDP `CPUThrottle 1→6×`)
| 라운드 | `CPUThrottle` | 지연 (`ms`) | `ms/MP` | 기준선 | `slowStreak` | `throttled` | 적용 티어 | `JSHeap` |
|---:|---:|---:|---:|---:|---:|---|---|---:|
| 1 | `1×` | `154.4` | `589.0` | `589.0` | `0` | `false` | `ultra` | `71 MB` |
| 2 | `1×` | `189.6` | `723.3` | `656.1` | `0` | `false` | `ultra` | `55 MB` |
| 3~4 | `2×` | `280.3 / 260.0` | `1069 / 992` | `726.9` | `0` | `false` | `ultra` | `92 / 130 MB` |
| 5~6 | `4×` | `539.1 / 541.2` | `2057 / 2065` | `726.9` | `1 → 2` | `false` | `ultra` | `165 / 203 MB` |
| **7** | **`6×`** | **`877.7`** | **`3348.2`** | `726.9` | **`3`** | **`true`** | **`balanced` (하향)** | **`55 MB`** (GC 회수) |
| 8~10 | `6×` | `839.9 ~ 858.8` | `3204 ~ 3276` | `726.9` | `4 → 6` | `true` | `balanced` 유지 | `92 / 130 / 57 MB` |

---

## 7. 5대 회귀 테스트 스위트 전수 통과 결과

| 스위트 | 결과 | JS / 콘솔 에러 |
|---|---:|---:|
| [`tests/test_adaptive_engine.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/test_adaptive_engine.py) | **PASS 9 / FAIL 0** | `0 / 0` |
| [`tests/test_phase3_hybrid.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/test_phase3_hybrid.py) | **PASS 7 / FAIL 0** | `0 / 0` |
| [`tests/test_restoration_engine.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/test_restoration_engine.py) | **PASS 9 / FAIL 0** | `0 / 0` |
| [`tests/aperture_regression_test.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/aperture_regression_test.py) (Desktop) | **PASS 8 / FAIL 0** | `0 / 0` |
| [`tests/aperture_regression_test.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/aperture_regression_test.py) (`--mobile`) | **PASS 8 / FAIL 0** | `0 / 0` |
| **합계** | **PASS 41 / FAIL 0** | **`0 / 0`** |

---

## 8. iOS Safari 제약 및 향후 로드맵

- **iOS Safari 전용 제약 (미검증)**: WebGPU 제한적 지원, 캔버스 단일 면적 및 탭 RAM 상한(약 300~500MB), `SharedArrayBuffer` 스레드 불안정 → 엔진이 `isIOS` 감지 시 자동으로 **`Lite` + `wasmThreads=1` + `maxSessions=1` + `idleReleaseMs=15s`** 정책 적용.
- **다음 고도화 우선순위**:
  1. `prepareFaceCache(1024px)` (`426~430ms`)의 Web Worker 이전 및 `Float32Array` 버퍼 풀링(P0-2 잔여 Long Task 및 GC 전 일시 누적 해소).
  2. `realesr-general-x4v3` 정적 QDQ INT8 캘리브레이션으로 다운로드 절감 + CPU 속도 동시 확보 검증.
  3. 실기기 QA 체크리스트 수행 (보급형 dGPU, Intel/AMD iGPU 노트북, Android 중급형/플래그십, iOS Safari 실기기에서 `Auto` 분류·발열·OOM 안정성 실측).
