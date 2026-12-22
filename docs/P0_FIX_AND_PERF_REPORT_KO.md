# Aperture World Portrait HD — P0 긴급 품질·성능 수정 종합 보고서

- **브랜치**: `feat/nextgen-restoration-engine` (`main` 및 `aperture-world-v1.3.7-backup` 미변경)
- **커밋 이력**:
  - `1dca8fd` — **P0-1**: `RF++` 16px/32px VQGAN 수직 세로줄 및 타일 경계 패딩 딥 제거
  - `bcb1573` — **P0-3**: 생성형 ROI 투명 패치 합성(기존 보정 덮어쓰기 차단)
  - `f61e454` — **P0-2**: 융합 캐시 사전 계산 · `256px` 드래그 프리뷰 · 알파 전용 강도 슬라이더 · `_baseStageCache` 보존
  - *(현재 커밋)* — **P0-4**: 색수차 프린지 · 모션블러 환각 · 안경 얼룩 · 눈 간격(IOD) 수축 수정
- **제한 준수**: 신규 AI 모델 도입·파인튜닝·신규 기능 개발·외부 전송·`main` 병합·운영 배포 없음

---

## 1. P0-1. 얼굴 규칙적 세로줄 포렌식 및 근본 수정 (`1dca8fd`)

- 상세 보고서: [`docs/P0_1_STRIPE_FORENSICS.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/P0_1_STRIPE_FORENSICS.md)
- 비교 시트: [`docs/comparison_v4/p0_1_stripe_forensics_before_after.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p0_1_stripe_forensics_before_after.png)
- **근본 원인**: 무잡음 그라디언트(`std=0.034, p2p=0.19`)를 9단계 무손실 PNG로 추적한 결과, **`RestoreFormer++` `512px` VQGAN 디코더의 `16px` 격자(`ac@16=+0.321`)**가 **`2× SPAN`을 거치며 `32px`(`ac@32=+0.359`)**로 증폭되고, `PortraitHdFusion`의 평탄 피부 저/중주파 누수를 통해 볼·턱에 드러난 것이 확인됨. (첨부 `1464×1032` 이미지에서도 볼 영역 `86.2 × 84.5 px` 정사각 0° 격자가 확인되나, 이미 크롭된 JPEG이므로 원본 카메라/재압축 요인 자체를 100% 배제할 수는 없음.)
- **근본 수정 (단순 피부 블러/평활화 미사용)**:
  1. [`tools/local_hq_backend.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tools/local_hq_backend.py): `suppress_vqgan_lattice_rgb()`로 `2× SPAN` 직전 `16px/32px` VQGAN 고조파 협대역 노치를 평탄 피부(`gmag < 20`, 눈 박스 강제 제외)에만 적용. 볼 모공 Tenengrad `43.78 → 44.02 (100.5%)` 유지.
  2. [`engine/portrait-hd-fusion.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/portrait-hd-fusion.js): `flatSkinLock`으로 평탄 피부의 저/중주파 격자 잔차 누수 차단.
  3. [`engine/tiling.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/tiling.js): `createHannWindow2D()`에서 내부 타일 최외곽 CNN 패딩 마진(`≤6px`) 가중치 감쇠.
- **검증 수치**:
  - `07a Natural`: `std 0.275 → 0.068 (-75.3%)`, `p2p 2.10 → 0.37 (-82.4%)`
  - `07b Ultra HD`: `std 0.574 → 0.159 (-72.3%)`, `p2p 4.44 → 1.31 (-70.5%)`
  - `06a RF++512` / `06b RF++1K`: `ac@16`, `ac@32` 고조파 피크 소멸
- **정직한 잔여 관찰**: 원본 `06a RF++512`를 10× 명암 스트레칭할 때만 눈 보호 박스 페더 경계가 극미세하게 보일 수 있으나, 실제 합성 결과(`07a/07b/09`)에서는 육안상 보이지 않음.

---

## 2. P0-3. 생성형 ROI 투명 패치 합성 — 기존 보정 덮어쓰기 수정 (`bcb1573`)

- [`engine/generative-hybrid.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/generative-hybrid.js): 전체 캔버스 복사·덮어쓰기를 제거하고 투명 페더링 얼굴 ROI 패치(`patches`)와 `compositePatchesToCtx()`로 변경.
- [`index.html`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/index.html): `runAiGenHybrid()`가 기존 `AI_NR`/`AI_HD`/`SkinRetouch` 활성 레이어를 샘플링하고 `getGradedImage()`에서 `_baseStageCache` 복원 이후에 ROI 패치를 합성.
- **실제 Chrome 검증**: `{"noFullCanvas": true, "patches": 1, "outerChanged": 0, "outerMaxDiff": 0, "innerChanged": 24311}` — 얼굴 외부 픽셀 100% 보존.

---

## 3. P0-2. UI 버벅임 제거 및 실제 Chrome 24MP / 33MP / 45MP 벤치마크 (`f61e454`)

### 3-1. 합성 함수 단독 개선 (실제 Chrome)
| 해상도 | 수정 전 | P0-2 `256px` 드래그 프리뷰 | P0-2 최종 고해상도 커밋 | 개선 배율 |
|---|---:|---:|---:|---:|
| `512px` | `68.8 ~ 98.1 ms` | **`1.93 ms`** | **`6.99 ms`** | 드래그 **50×** / 최종 **14×** |
| `1024px` | `293.2 ~ 403.3 ms` | **`1.82 ms`** | **`27.25 ms`** | 드래그 **221×** / 최종 **15×** |

### 3-2. 실제 Chrome DOM 경로 24MP / 33MP / 45MP 전수 측정 (`RTX 5070 Ti DirectML`)
> AI 모델 추론 시간(`aiModelInferMs`, 백엔드 1회)과 체감 UI 프레임 시간(`avgMs / fps`)을 분리 측정함. 내보내기는 앱 기본 설정(`WebP`) 실제 다운로드 경로(`[data-act="export"] → [data-act="download"]`) 기준.

| 항목 | 24MP (`4000×6016`) | 33MP (`7008×4672`) | 45MP (`8192×5464`) | 목표 판정 |
|---|---:|---:|---:|---|
| 프리뷰 캔버스 | `1490×2241` | `1490×993` | `1490×994` | — |
| 사진 로드 (`#photos`) | `886.1 ms` | `933.6 ms` | `1071.5 ms` | 양호 |
| 줌 (`#stage` wheel) | `6.9 ms` (`120 fps`, max `8.4`) | `6.7 ms` (`120 fps`, max `7.0`) | `6.6 ms` (`120 fps`, max `7.0`) | 60fps 달성 |
| 팬 (`#preview` drag) | `7.0 ms` (`120 fps`, max `7.1`) | `6.9 ms` (`120 fps`, max `7.0`) | `6.9 ms` (`120 fps`, max `7.0`) | 60fps 달성 |
| 생성형 강도 알파 드래그 | `6.9 ms` (`120 fps`, max `7.1`) | `6.9 ms` (`120 fps`, max `7.0`) | `7.0 ms` (`120 fps`, max `7.9`) | 60fps 달성 |
| 8부위 슬라이더 `256px` 드래그 | `6.9 ms` (`120 fps`, max `13.4`) | `6.9 ms` (`120 fps`, max `12.7`) | `7.8 ms` (`120 fps`, max `24.6`) | 60fps 달성 |
| 드래그 종료 `1024px` 커밋 | `51.8 ms` | `53.9 ms` | `51.0 ms` | 단일 커밋 ~52ms |
| 프로파일 전환 (`1024px` 평균) | `34.7 ms` | `33.9 ms` | `34.2 ms` | 양호 |
| **AI 모델 추론 (`RF++ + 2× SPAN`)** | **`168.9 ms`** | **`166.8 ms`** | **`159.9 ms`** | DirectML GPU 분리 측정 |
| 1회 캐시 생성 (`prepareFaceCache`) | **`426.3 ms`** | **`429.6 ms`** | **`428.5 ms`** | **⚠ 메인 스레드 Long Task 1회** |
| 실제 내보내기 (`WebP`) | `1728.6 ms` (`669 KB`) | `2074.8 ms` (`777 KB`) | `3747.5 ms` (`2583 KB`) | 정상 완료 |
| Long Task (측정 구간 내 `>50ms`) | `1건` (max `505 ms`) | `1건` (max `486 ms`) | `1건` (max `476 ms`) | ⚠ 위 `prepareFaceCache` 1회 |
| RAM `JSHeap` (5사이클 GC 미강제) | `148 → 265 MB` (`+117`) | `145 → 277 MB` (`+132`) | `140 → 277 MB` (`+137`) | ⚠ GC 전 일시 누적 |
| VRAM (`nvidia-smi`) | `6741 → 7029 MB` | `6866 → 7119 MB` | `6974 → 7083 MB` | 안정 (`+109~288 MB`) |

### 정직한 잔여 병목 및 한계
1. **`prepareFaceCache(1024px)` 1회 동기 연산 (`426~430 ms`)**: 슬라이더 드래그·줌·팬 자체는 모두 `6.6~7.8 ms`로 60fps(120fps 모니터 상한)를 통과했으나, AI 실행 직후 1회 캐시를 생성할 때 메인 스레드에 `476~505 ms` Long Task가 1건 발생함. 향후 `prepareFaceCache`를 Web Worker로 이전하면 완전 제거 가능.
2. **5사이클 `JSHeap` 미회수 증가 (`+117~137 MB`)**: `disposeFaceCache()`가 참조를 `null`로 해제하나, 강제 GC 없이 연속 5회 `1024px` 캐시(~24개 `Float32Array` 평면)를 생성하면 V8 GC가 아직 수거하지 않은 메모리가 일시적으로 누적됨. 향후 typed-array 풀링으로 완화 권장.
3. **내보내기 형식**: 앱 기본 내보내기 설정이 `WebP`여서 위 시간은 `WebP` 다운로드 기준이며, 무손실 `PNG` 전체 내보내기 시간은 별도 측정하지 않음.

---

## 4. P0-4. 기존 미해결 4대 회귀 수정 검증

- 비교 시트: [`docs/comparison_v4/p0_4_regressions_before_after.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p0_4_regressions_before_after.png)
- 수정 파일: [`engine/gpu-compositor.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/gpu-compositor.js), [`engine/portrait-detail.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/portrait-detail.js), [`engine/portrait-hd-fusion.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/portrait-hd-fusion.js), [`index.html`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/index.html)

| 항목 | 원인 및 적용 수정 | 수정 전 | 수정 후 | 판정 |
|---|---|---|---|---|
| **1. 색수차 프린지** (`LIMITED EDITION`) | 저해상도 AI 업샘플 경계의 크로마 위상 어긋남 → `gpu-compositor.js` 및 `portrait-detail.js`에 엣지 인식 크로마 감쇠·클램프 적용 | `dCb=6.60`, `dCr=7.32` | **`dCb=0.69`**, **`dCr=0.76`** | **PASS (-89.5%)** |
| **2. 심한 모션블러 환각** (`p09_motion_b`) | 저주파 NCC는 번진 사진에서도 높음(`0.981`) → 중주파 DoG NCC + 해상도 정규화 그래디언트 팽창률(`gradInflation`) 기반 `motionGate` 및 UI 경고 배지 추가 | `MAD=1.14`, `ID vs in=0.4679`, `ID vs GT=0.0348` | **`MAD=0.06`**, `ID vs in=0.9960`, **`ID vs GT=0.3000` (8.6×)**, `motionGate=0.05`, `warn=True` | **PASS** |
| **3. 안경 렌즈 뒤 가짜 얼룩** (`p18_side_pro`) | 단순 고그래디언트 임계값이 속눈썹과 얇은 테를 혼동 → 눈 밑 저채도 림 밀도(`rimFrac`) + 눈 박스 저주파 휘도 괴리(`meanEyeLowDiff`) 결합 가드 + 밝은 렌즈/공막 암점 클램프 적용 | `ΔE=5.72`, `glassesDetected=False` | **`ΔE=1.58` (-72.4%)**, `glassesDetected=True`, `rimFrac=0.042`, `meanEyeLowDiff=25.8` | **PASS** |
| **4. 눈 사이 거리(IOD) 수축** (`t1_gt`) | `RF++`의 `0.7~1.8px` 내향 수축이 정수 NCC에서 0으로 소실 → 서브픽셀 포물선 보간 NCC + 눈 대역 수직 국소화 이중선형 워프(`realignGenToBaseEyes`) 적용 | `GT 540.8px` / `T1입력 527.3px` / `RF++ Raw 511.4px (-29.4px)` | **`517.3px` (`+5.9px` 회복)**, `applied=True` (`nccL=0.793, nccR=0.864`) | **부분 개선** (`RF++` 원천 한계 내 회복; `T1` 대비 `-10.0px`) |

---

## 5. 기존 4대 회귀 테스트 스위트 전수 통과 결과

| 스위트 | 결과 | JS / 콘솔 에러 | 주요 확인 |
|---|---:|---:|---|
| [`tests/test_phase3_hybrid.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/test_phase3_hybrid.py) | **PASS 7 / FAIL 0** | `0 / 0` | DirectML `1024px` Ultra HD, `realign applied=True`, 정상 인물 오탐 `0`(`motionBlurWarn=false, glassesDetected=false`) |
| [`tests/test_restoration_engine.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/test_restoration_engine.py) | **PASS 9 / FAIL 0** | `0 / 0` | `crossOriginIsolated=True`, `maxSeamErr=1`, Web Worker `2× SPAN` WebGPU `maxLongTask=0`, WebGL2 `2.8ms` |
| [`tests/aperture_regression_test.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/aperture_regression_test.py) (Desktop) | **PASS 8 / FAIL 0** | `0 / 0` | 초기 렌더, 빠른보정 7메뉴, `contextlost` 복구 0.0% 변화 |
| [`tests/aperture_regression_test.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tests/aperture_regression_test.py) (`--mobile`) | **PASS 8 / FAIL 0** | `0 / 0` | 모바일 뷰포트 동일 전수 통과 |
| **합계** | **PASS 32 / FAIL 0** | **`0 / 0`** | 전체 회귀 이상 없음 |
