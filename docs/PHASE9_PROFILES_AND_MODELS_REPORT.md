# Phase 9. 4요인 병목 소거 실험 · 3프로파일 · 고품질 모델 · 로컬 GPU 백엔드 보고서

> **비교 시트**:
> - [`p9_4factor_ablation_200_400.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p9_4factor_ablation_200_400.png)
> - [`p9_profiles_natural_portraithd_ultrahd.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p9_profiles_natural_portraithd_ultrahd.png)
> **실측 GPU**: NVIDIA GeForce RTX 5070 Ti (`16,303 MiB`, `sm_120`), `onnxruntime-directml==1.23.0` (`DmlExecutionProvider`)

## 1. DirectML GPU 가속 실측 및 수치 동등성 검증

| 모델 | 해상도 | CPU Warm(ms) | DirectML Warm(ms) | 가속 배율 | DML vs CPU PSNR | 최대 오차 | 상태 |
|---|---:|---:|---:|---:|---:|---:|---|
| `RestoreFormer++ fp16w` | 512×512 | 2,061.6 | **82.8** | **24.9×** | **81.70 dB** | 1 | 정상 (기본 배포 가능) |
| `RestoreFormer++ int8w` | 512×512 | 2,188.3 | **86.9** | **25.2×** | **81.44 dB** | 1 | 정상 (기본 배포 가능) |
| `GPEN-BFR-1024` (연구 비교) | 1024×1024 | 1,967.0 | **93.7** | **21.0×** | **94.85 dB** | 1 | 정상 (비상업 제한) |
| `2× NomosUni SPAN (fp16)` | 512→1024 | 788.1 | **18.8** | **41.9×** | **59.27 dB** | 1 | 정상 (2단계 SR용) |
| `GFPGAN v1.4 (fp16)` | 512×512 | 1,138.0 | 24.0 | — | **11.07 dB (실패!)** | 오버플로 | **DML FP16 오버플로 → CPU 우회** |
| `CodeFormer (fp16)` | 512×512 | ~2,550 | 51~56 | — | **13.00 dB (실패!)** | 오버플로 | **DML FP16 오버플로 → CPU 우회** |

> 정직한 회귀 보고: `GFPGANv1.4.fp16.onnx` 및 `codeformer.fp16.onnx`는 `DmlExecutionProvider`에서 FP16 수치 오버플로(PSNR 11~13 dB)가 발생했다. `ablation_4factor.py`의 Factor C 비교는 해당 2종을 `CPUExecutionProvider`로 재실행하여 공정하게 측정했다.

## 2. 4요인 병목 분리 소거 실험 (`1152×1536` 동일 좌표계 · GT 기준)

| 요인 | 구성 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ArcFace ID ↑ | IOD(px) | 눈 Tenengrad ↑ | ΔE(vs GT) ↓ | 추론(ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **REF** | GT Original | ∞ | 1.0000 | 0.0000 | 1.0000 | 540.8 | 74.03 | 0.0 | 0 |
| **REF** | T1 Input (`288→1152`) | 26.75 | 0.7362 | 0.1156 | 0.9169 | 527.3 | 58.35 | 7.1 | 0 |
| **REF** | Evoto AI Lab (`preview*`) | 16.36 | 0.4509 | 0.2349 | 0.8105 | 547.6 | 68.12 | 27.9 | — |
| **A-Pad** | A1 `REFLECT_101` (미러 버그) | 23.00 | 0.5668 | 0.2488 | 0.8309 | 510.2 | 40.83 | 12.5 | 89 |
| **A-Pad** | A2 `REPLICATE` (`FFHQ 512`) | 22.56 | 0.5576 | 0.2173 | 0.8218 | 511.4 | 45.98 | 13.0 | 86 |
| **A-Pad** | A3 `Tight 1.30×` (`IOD=164`) | **24.29** | **0.6334** | **0.1765** | **0.8594** | 516.8 | 43.75 | **10.2** | 86 |
| **B-Res** | B2 `SPAN2× Pre → RF++ 512` | 22.26 | 0.5545 | 0.2168 | 0.8351 | 512.7 | 43.62 | 13.8 | 121 |
| **B-Res** | B3 `RF++ 512 → SPAN2× (1024)` | 22.18 | 0.5500 | 0.2110 | 0.7994 | 509.7 | **48.62** | 13.7 | 103 |
| **B-Res** | B4 `GPEN-1024 Native` (연구) | **26.33** | **0.6995** | **0.0923** | **0.9346** | **529.1** | **57.57** | **8.1** | 88 |
| **C-Model** | C1 `RF++ fp16w` (512, Apache-2.0) | 22.59 | 0.5581 | 0.2181 | 0.8187 | 512.1 | 45.77 | 12.9 | 113 |
| **C-Model** | C2 `GFPGAN v1.4` (CPU, NC 주의) | 24.66 | 0.6063 | 0.1942 | 0.8311 | 526.8 | 40.04 | 10.9 | 1,138 |
| **C-Model** | C3 `CodeFormer w=0.5` (CPU, NC) | 23.31 | 0.5759 | 0.1942 | **0.6393** | 523.2 | 39.17 | 12.6 | 2,532 |
| **C-Model** | C4 `CodeFormer w=0.7` (CPU, NC) | 23.89 | 0.5869 | 0.1877 | 0.7458 | 520.2 | 41.88 | 11.7 | 2,627 |
| **C-Model** | C5 `CodeFormer w=0.85` (CPU, NC) | 24.22 | 0.5945 | 0.1879 | 0.7985 | 519.3 | 43.25 | 11.2 | 2,541 |
| **C-Model** | C6 `GPEN-512` (512, 제한 라이선스) | 23.09 | 0.6028 | 0.2253 | 0.8261 | 509.8 | 52.71 | 13.0 | 40 |
| **D-Fuse** | D1 Phase 4 Adaptive (`RF++ 512`) | 26.50 | 0.6945 | 0.1325 | 0.9306 | 520.5 | 45.43 | 7.6 | 86 |
| **D-Prof** | **`RF++ 1024 2st` · Natural** | **26.76** | **0.7211** | **0.1148** | **0.9307** | 525.6 | 48.77 | **7.3** | 103 |
| **D-Prof** | **`RF++ 1024 2st` · Portrait HD** | 26.18 | 0.7036 | 0.1197 | **0.9295** | 521.5 | 51.66 | 7.9 | 103 |
| **D-Prof** | **`RF++ 1024 2st` · Ultra HD** | 25.40 | 0.6750 | 0.1305 | **0.9264** | **533.5** | **58.11** | 8.7 | 103 |
| **D-Ref** | `GPEN-1024 Ref` · Natural | **26.92** | **0.7369** | 0.0915 | 0.9202 | 524.9 | 57.70 | **7.0** | 88 |
| **D-Ref** | `GPEN-1024 Ref` · Portrait HD | 26.89 | 0.7342 | 0.0843 | 0.9208 | 523.3 | 61.04 | 7.1 | 88 |
| **D-Ref** | **`GPEN-1024 Ref` · Ultra HD** | 26.80 | 0.7289 | **0.0795** | 0.9172 | 518.1 | **65.84** | 7.2 | 88 |
| **A+D** | `Tight 1.30× RF++` · Ultra HD | 26.10 | 0.7044 | 0.1377 | **0.9415** | 528.5 | 52.46 | 7.8 | 86 |

### 핵심 결론: 병목 원인의 분리 규명
1. **#1 가장 큰 병목 = `512px` 해상도 상한 (Factor B)**:
   - 동일한 `GPEN` 계열에서도 `512px → 1024px` 네이티브 확장만으로 **`PSNR +3.24 dB`, `LPIPS 0.2253 → 0.0923 (2.4배 개선)`, `ArcFace ID 0.8261 → 0.9346`, `IOD 509.8 → 529.1px`**가 향상됨.
   - `GPEN-1024 Ref | Ultra HD`는 **`LPIPS 0.0795` (Evoto `0.2349`의 약 1/3)**, **`eyeT 65.84` (Evoto `68.12`의 96.7%)**에 도달했으며, **Evoto의 블록 격자 아티팩트 없이 자연스러운 녹색 홍채·개별 속눈썹**을 구현함.
2. **#2 상업 배포 가능 경로에서의 최적 해법 = `RF++ 512 → 2× SPAN 1024` + Phase 8 8부위 융합**:
   - `RF++ 1024 2st | Ultra HD`는 **100% 상업 배포 가능(Apache-2.0 + CC-BY-4.0)** 상태에서 Phase 4 대비 눈 선명도를 **`45.43 → 58.11 (+27.9%)`** 끌어올리고, **`ArcFace ID 0.9264`** 및 **`ΔE 8.7` (Evoto `27.9`)**를 유지함.
3. **#3 정렬 여백 개선(Factor A)**:
   - `Tight 1.30×` 크롭은 `RF++ 512`에서 **`PSNR +1.73 dB`, `LPIPS -0.0408`, `ID +0.0376`**을 개선함(단 `eyeT`는 소폭 하락 `45.98 → 43.75`).

## 3. 3계층 라이선스 검증 표 (코드 / 사전학습 가중치 / 종속 기반 모델)

| 모델 | 소스코드 라이선스 | 사전학습 가중치 라이선스 | 종속 기반 모델 라이선스 | 상업 배포 가능 여부 | 비고 |
|---|---|---|---|---|---|
| **`RestoreFormer++`** | **Apache-2.0** | **Apache-2.0** | 없음 (자체 VQGAN) | **가능 (채택)** | 유일한 상업 안전 생성형 얼굴 모델 |
| **`2× NomosUni SPAN`** | **Apache-2.0** | **CC-BY-4.0** (출처 표기) | 없음 | **가능 (채택)** | 2단계 `512→1024` SR용 |
| `GPEN-512 / GPEN-1024` | 비상업/연구 제한 | 제한 (별도 허가 필요) | FFHQ 학습 데이터 | **불가 (연구 비교만)** | 기본 배포 제외, `--allow-research-models` 격리 |
| `GFPGAN v1.4` | Apache-2.0 | 배포 조건/주의 필요 (StyleGAN2 기반) | NVIDIA StyleGAN2-ADA (비상업 조항) | **불가 (제외)** | 종속 라이선스 리스크 |
| `CodeFormer` | NTU S-Lab 1.0 (NC) | NTU S-Lab 1.0 (NC) | FFHQ / VQGAN | **불가 (제외)** | 비상업 제한 |
| `BFRffusion` | MIT | 연구용 가중치 확인 필요 | Stable Diffusion (CreativeML Open RAIL-M) | **보류** | 기반 모델 약관 별도 검토 필요 |
| `DiffBIR` | Apache-2.0 | 연구용/기반 종속 확인 | Stable Diffusion 2.1 (Open RAIL++-M) | **보류** | 브라우저 구동 불가 (고용량 확산) |
| `OSDFace` | 학술/연구용 확인 필요 | 학술/연구용 (루트 LICENSE 미확인) | Diffusion 기반 | **보류** | 상업 허가 미확인 |
| `HYPIR` | 비상업 제한 | 비상업 제한 (서면 허가 필요) | Diffusion 기반 | **불가 (제외)** | 상업 배포 불가 |
| `DifFace` | NTU S-Lab 1.0 (NC) | NTU S-Lab 1.0 (NC) | FFHQ Diffusion | **불가 (제외)** | 비상업 제한 |
| `DR2` | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | Guided Diffusion | **불가 (제외)** | 비상업 제한 |
| `SUPIR` | 비상업 제한 (SUPIR License) | 비상업 제한 | SDXL (Open RAIL++-M) | **불가 (제외)** | 상업 배포 불가 |

## 4. 실행 환경별 3대 전략 비교

| 전략 | 실행 환경 | 모델·용량 | 1인물 처리 시간 | 오프라인/프라이버시 | 권장 대상 |
|---|---|---|---:|---|---|
| **A. 브라우저 단독 (기본)** | WebGPU / WASM | 기본 번들(`SPAN`, `NAFNet-SIDD`, `Real-ESRGAN`, `MODNet`) | 0.8~7.4s | 100% 로컬 · 오프라인 | 모든 사용자 (모바일 포함) |
| **B. 브라우저 선택 모델** | WebGPU / WASM | `RestoreFormer++ int8w` (74.4 MB) / `fp16w` (147.5 MB) | ~0.35~1.5s | 100% 로컬 (최초 1회 다운로드) | 데스크톱 GPU 브라우저 사용자 |
| **C. 선택 로컬 GPU 백엔드** | `127.0.0.1:8799` DirectML/CUDA | `RF++` + 2단계 `2× SPAN 1024px` (연구 플래그 시 `GPEN-1024`) | **0.09~0.11s** (25× 가속) | 100% localhost (외부 전송 0) | 고화질 대량 처리·연구자 |

## 5. 웹앱 연동 및 회귀 테스트 결과

- [`index.html`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/index.html) 및 [`engine/generative-hybrid.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/generative-hybrid.js) 연동 완료:
  - `Natural` / `Portrait HD` / `Ultra HD` 3프로파일 버튼 + 8부위 수동 슬라이더 (원본 ROI 캐싱으로 ONNX 재추론 없이 실시간 재합성)
  - 실행 환경 선택기 (`자동` / `브라우저 단독` / `로컬 GPU 백엔드`) + 2단계 `1024px` SR 옵션
  - **기본 OFF 유지**, **`추정 디테일 (생성형)`** 배지 명시, 중복 dead code(`aiNrPanelHtml` 내부 `genHybridHtml`) 제거, `globalAlpha` 이중 적용 버그 사전 방지(`strength01: 1.0`).
- 전체 회귀 테스트 결과:
  - `tests/test_phase3_hybrid.py`: **PASS 7 / FAIL 0** (DirectML `1024px` 2단계 Ultra HD 실추론 포함, JS/콘솔 에러 0건)
  - `tests/test_restoration_engine.py`: **PASS 9 / FAIL 0** (WebGPU `2× SPAN`, WebGL2 3.1ms, 에러 0건)
  - `tests/aperture_regression_test.py` (데스크톱): **PASS 8 / FAIL 0**
  - `tests/aperture_regression_test.py --mobile`: **PASS 8 / FAIL 0**
