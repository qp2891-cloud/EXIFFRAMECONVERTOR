# Phase 7. 비교 검증 체계 재감사 및 수정 보고서

> **목적**: `docs/comparison_v3/` 비교표에서 발견된 5가지 기하·배율·아티팩트·누락 문제를 독립적으로 재검증하고, `docs/comparison_v4/`에 100% / 200% / 400% 동일 조건 비교표를 재생성함.

## 1. 발견된 5가지 결함과 원인·수정 결과

| # | 결함 항목 | 실측 원인 | 수정 내용 (`build_comparison_v4.py`) | 검증 결과 |
|---:|---|---|---|---|
| 1 | `portrait_lowres` 양안 간격 불일치 (`Hybrid ~69px` vs `Evoto ~131px`) | `front_portrait_GT.png`(`1152×1536`, `IOD=540.8px`)를 `FFHQ_512`(`IOD=126px`)로 2× 축소 정렬한 채 리사이즈된 Evoto 프리뷰와 나란히 배치 | 전 패널을 원본 **`1152×1536` 좌표계**로 역변환(inverse warp)하고, Evoto 프리뷰는 **양안 중심 2점 등방성 유사 변환(4-DOF, shear/비율왜곡=0%)**으로 정합 | GT `540.8px` vs Evoto `547.6px` (재검출 양자화 오차 1.2%, 수학적 변환 오차 `0.000px`) |
| 2 | Evoto 종횡비 **~30% 왜곡** | `evoto_raw` stripped 크기 **`867×1120` (종횡비 `0.7741`)**를 정사각형 `512×512`(`1.0000`)로 강제 리사이즈 → **가로 `+29.18%` 왜곡** | 4-DOF 등방성 유사 변환으로 원본 종횡비 **`0.7500` (`1152×1536`)**에 무왜곡 정합 | **종횡비 왜곡 `29.18% → 0.00%`** |
| 3 | 24MP 공연 사진 Evoto AI NR vs AI Lab 배율 불일치 | ORB 특징점 매칭(`100/100 inliers`) 실측 결과, AI NR `1:1`은 원본 대비 **`1.0000×`**, AI Lab 모달 `1:1`은 **`0.6670×` (`1.499배` 배율 차이, DPI 150% 스케일링 추정)** | 두 캡처 모두 ORB 4-DOF 유사 변환으로 **`1.000×` 동일 좌표계**로 리샘플링 정합하고, 비동일 조건(미리보기 캡처, 배율 차이)을 상단에 명시 | `100/100 inliers` 정밀 정합, **정량 우열 단정 금지 표기** |
| 4 | 생성형 비교표 좌우 얼굴 반복(미러링) | `align_face()`의 `cv2.BORDER_REFLECT_101`이 타이트하게 크롭된 정면 사진의 눈·볼을 좌우 여백에 반사 복제 | **`cv2.BORDER_REPLICATE`**로 교체하고 원본 `1152×1536` 캔버스에 타원 페더 역변환 | **좌우 반복 얼굴 0건** (`p7_generative_models_clean_no_mirror.png`) |
| 5 | 24MP 공연 비교표에서 Phase 2 디노이즈 및 Hybrid 누락 | 이전 시트가 원본 512px ROI와 `RF++`만 포함하고 실웹앱 내보내기 파일을 누락 | 실제 Chrome WebGPU 내보내기(`concert_24mp_raw.png`, `4000×6016`, `diff mean=1.21`) + Phase 4 Hybrid 재합성본 + 셔츠 프린트(`(2145, 2889)` 자동 탐지) + 얼굴 100%/200%/400% 전부 포함 | `p7_concert24_100_200_400.png` 완결 |

## 2. 정밀 감사 과정에서 새롭게 확인된 중요 사실

1. **생성형 모델 자체의 미세 눈 간격(IOD) 수축 현상**:
   - 동일한 `M_t1` 역변환을 적용해도 모델 출력 내부의 홍채 중심이 미세하게 안쪽으로 수축함:
     * `GT Original`: **`540.8 px`**
     * `T1 Input`: `527.3 px` (`-13.5 px`)
     * `RF++ int8w Raw`: **`511.4 px` (`-29.4 px`, `-5.4%`)**
     * `GPEN-512 Raw`: `513.7 px` (`-27.1 px`, `-5.0%`)
     * `Phase 4 Hybrid`: `520.0 px` (`-20.9 px`)
   - 또한 **Evoto AI Lab**을 양안 기준 정밀 정합한 뒤 측정한 5점 랜드마크 이동량은 **`[15.8, 11.0, 11.6, 19.4, 18.5] px`**로, 코·입 주변의 미세한 인상/형태 변화가 실제로 존재함.
2. **400% 확대에서 드러난 Evoto `업스케일 없음`의 실제 해상도 한계**:
   - `p7_portrait_100_200_400.png` 200%/400% 크롭 확인 결과, Evoto AI Lab `업스케일 없음` 결과는 **`288×384` 원본 픽셀 격자가 그대로 남아 있는 계단형 프리뷰**에 강한 대비·홍채/속눈썹 선명화를 입힌 상태였음.
   - 반면 Phase 4 Hybrid(`part_confidence_adaptive`)는 **진녹색 홍채 색상과 피부 모공을 정확히 보존**했으나, `diff_low` 억제기와 `512px` 정렬 여백 손실로 인해 체감 선명도가 약했음 → **Phase 8(8부위 해부학 엔진) 및 Phase 9(1024px·프로파일·4요인 소거 실험)의 직접적 출발점**.
3. **Phase 2 WebGPU `DENOISE` 실제 회귀 결함 발견 (셔츠 청색 레터링 색수차 프린지)**:
   - `p7_concert24_100_200_400.png` 100%/200%/400% 확대 검사 결과, 실제 Chrome WebGPU 내보내기(`concert_24mp_raw.png`, `4000×6016`, `NAFNet-SIDD + edgeAdp_strict`)에서 **검은 셔츠 위 청색 `LIMITED` 레터링 고대비 경계에 무지개/마젠타 색수차(chromatic fringing) 아티팩트**가 확인됨.
   - `Original ISO 25600`, `Evoto AI NR`, `Evoto AI Lab`에서는 나타나지 않는 **Phase 2의 실제 품질 회귀**이며, `2560px` 작업 해상도에서 추론된 색차(chroma) 채널을 `4000×6016` 원본으로 업샘플·혼합하는 과정에서 발생한 것으로 추정 → **Phase 8에서 정확한 원인을 재검증하고 보고함**.

## 3. 산출물 (`docs/comparison_v4/`)
- [`p7_portrait_100_200_400.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p7_portrait_100_200_400.png)
- [`p7_generative_models_clean_no_mirror.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p7_generative_models_clean_no_mirror.png)
- [`p7_concert24_100_200_400.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p7_concert24_100_200_400.png)
- 정량 기하 감사 JSON: `scratch/phase7_verify/phase7_geometry_audit.json`
