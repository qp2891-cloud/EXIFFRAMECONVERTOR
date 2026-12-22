# 품질 및 성능 최종 검증 리포트 (v1.3.7 vs Next-Gen Engine)

## 1. 테스트 환경 및 기준
- **하드웨어**: NVIDIA GeForce RTX 5070 Ti · RAM 48 GB · 16 logical CPUs · Windows 11
- **브라우저**: Google Chrome (Playwright + `--enable-unsafe-webgpu`, COOP `same-origin` / COEP `credentialless`)
- **테스트 이미지**: `front_portrait_GT.png` (Wikimedia Commons `Char (4088888924).jpg`, `CC BY-SA 2.0`) `768×768` 눈·홍채·속눈썹·앞머리·피부 정밀 크롭 (모든 결과 동일 해상도 기준 비교)
- **비교 대상**:
  - 원본 GT / 열화 입력 (`T1`~`T5`)
  - 기존 **Aperture World v1.3.7** (`768px` 사전 축소 + 하드 크롭 타일 + 선형 RGB 블렌딩)
  - 개선 **Aperture World Portrait HD Next-Gen** (8축 진단 스마트 라우터 + 비파괴 해상도 전략 + Hann 오버랩 타일 + YCrCb 휘도 분리 합성)

## 2. 정량 지표 비교 (`docs/comparison/comparison_metrics.json`)

| 시나리오 | 구분 | PSNR (dB) | SSIM | Chroma ΔE | Excess Halo | Tex Ratio | Seam Ratio | CPU 처리 시간 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T1_lowres`** (4× 저해상도) | 열화 입력 | 27.91 | 0.7505 | 1.59 | 0.77 | 0.204 | — | — |
| | v1.3.7 | 27.43 | 0.7410 | 1.85 | 1.27 | 0.188 | 0.7840 | 882 ms |
| | **Next-Gen** | **27.92** | **0.7487** | **1.78** | 1.53 | **0.245** | **0.9798** | **250 ms** (3.5×↓) |
| **`T2_blur`** (초점+모션 블러) | 열화 입력 | 29.05 | 0.7435 | 1.44 | 0.05 | 0.108 | — | — |
| | v1.3.7 | 28.94 | 0.7293 | 1.61 | 0.06 | 0.134 | 0.8713 | 5,510 ms |
| | **Next-Gen** | 28.05 | **0.7298** | 1.85 | **0.05** | **0.149** | **0.9988** | **2,709 ms** (2.0×↓) |
| **`T3_jpeg_q28`** (JPEG 손상) | 열화 입력 | 32.43 | 0.8611 | 2.41 | 2.74 | 0.696 | — | — |
| | v1.3.7 | 31.81 | 0.8573 | 2.29 | 3.85 | 0.730 | 1.3712 | 5,814 ms |
| | **Next-Gen** | 30.50 | **0.8668** | 2.61 | **2.11** (−45%) | 0.677 | 1.5545 | **2,796 ms** (2.1×↓) |
| **`T4_noise`** (고감도 노이즈) | 열화 입력 | 25.89 | 0.5074 | 6.62 | 5.28 | 3.568 | — | — |
| | v1.3.7 | 33.09 | 0.8684 | 1.97 | 1.37 | 0.651 | 0.9916 | 10,331 ms |
| | **Next-Gen** | 32.66 | 0.8426 | 2.08 | **0.93** (−32%) | **0.888** (원본 1.0 근접) | **0.9779** | **4,622 ms** (2.2×↓) |
| **`T5_closeup`** (고화질 원본) | 열화 입력 | ∞ | 1.0000 | 0.00 | 0.00 | 1.000 | — | — |
| | v1.3.7 | 36.51 | 0.9694 | 1.15 | 4.00 | 1.214 | 1.0539 | 5,680 ms |
| | **Next-Gen** | **∞** | **1.0000** | **0.00** | **0.00** (−100%) | **1.000** | 1.0607 | **0 ms** (SR 생략) |

## 3. 200% 크롭 육안 검증 결과 (눈동자 · 홍채 · 속눈썹 · 앞머리 · 피부)
- [cmp_T1_lowres_eye200.png](./comparison/cmp_T1_lowres_eye200.png): Next-Gen은 타일 경계 단차(`seam 0.9798`) 없이 앞머리·홍채·눈꺼풀 윤곽이 v1.3.7 대비 깔끔하며 3.5배 빠름.
- [cmp_T3_jpeg_q28_eye200.png](./comparison/cmp_T3_jpeg_q28_eye200.png): v1.3.7은 앞머리 흰색 링잉 할로와 홍채 수채화 왜곡이 두드러진 반면, Next-Gen(`0.80MB SPAN 2×` + YCrCb 분리)은 **할로를 45% 줄이고 SSIM을 개선**하면서 자연스러운 홍채·캐치라이트를 유지함.
- [cmp_T4_noise_eye200.png](./comparison/cmp_T4_noise_eye200.png): v1.3.7은 홍채·속눈썹이 매끄러운 플라스틱처럼 뭉개졌으나(`tex 0.651`), Next-Gen은 노이즈를 깨끗이 제거하면서 **홍채 섬유질과 자연스러운 미세 질감(`tex 0.888`)**을 보존함.
- [cmp_T5_closeup_eye200.png](./comparison/cmp_T5_closeup_eye200.png): v1.3.7은 이미 선명한 원본 앞머리에 흰색 계단 오버슈트 할로(`4.00`)와 홍채 변형을 만들었으나, Next-Gen은 8축 진단으로 불필요한 글로벌 SR을 생략해 **원본 100% 보존**.

## 4. 실제 Chrome WebGPU / Worker / WebGL2 / 회귀 테스트 결과

| 테스트 스위트 | 결과 | 핵심 측정값 |
| :--- | :---: | :--- |
| `tests/aperture_regression_test.py` (Desktop, `--run-edits`) | **10 / 10 PASS** | JS 에러 0건 · 콘솔 error 0건 |
| `tests/aperture_regression_test.py` (Mobile 390×844, `--run-edits`) | **10 / 10 PASS** | JS 에러 0건 · 콘솔 error 0건 |
| `tests/test_restoration_engine.py` (COOP/COEP + 실 Chrome WebGPU) | **9 / 9 PASS** | `crossOriginIsolated=True` · Hann 누적 최대 오차 `1/255` · **Worker `2× SPAN` 네이티브 WebGPU (`badTiles=0`, `maxLongTask=0 ms`, 1.68 s incl. compile)** · **WebGL2 셰이더 합성 `4.1 ms`** · JS/콘솔 error 0건 |

## 5. Evoto AI 동적 실측 및 4-Way 비교 가이드
- 본 세션에서는 Evoto AI가 로그인/실행되지 않아 독점 인증/바이너리 우회 없이 읽기 전용 측정 스크립트([measure_evoto_runtime.ps1](../tools/measure_evoto_runtime.ps1))를 제공했습니다.
- 실행 방법:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\tools\measure_evoto_runtime.ps1 -DurationSeconds 60 -OutCsv .\evoto_runtime_log.csv
  ```
- Evoto에서 동일한 테스트 이미지를 보정·익스포트한 뒤 출력 이미지를 비교 폴더에 넣으면 원본 / v1.3.7 / Next-Gen / Evoto 4-way 100%·200% 크롭 비교를 즉시 수행할 수 있습니다.
