# Aperture World Portrait HD — Phase 7~10 최종 연구·개발 완료 보고서

> **작업 브랜치**: `feat/nextgen-restoration-engine` (`main` 및 `aperture-world-v1.3.7-backup` 미변경)
> **제한 사항 준수**: Evoto 추가 생성 0회 · 개인 사진/프로젝트 미접근 · 유료 API/추가 비용 0원 · `main` 병합 및 Cloudflare/R2 배포 0건
> **단계별 독립 커밋**: Phase 7 (`06de348`) · Phase 8 (`8b761d4`) · Phase 9 (`2b15e03`) · Phase 10 (본 커밋)

---

## 1. 최종 요약 및 Evoto AI Lab 대비 도달 수준

본 Phase 7~10에서는 기존 `comparison_v3` 비교 검증 체계의 5대 결함을 수정하고, 8부위 해부학적 색상잠금(Hue-Locked) 융합 엔진·3개 복원 프로파일(`Natural` / `Portrait HD` / `Ultra HD`)·RTX 5070 Ti DirectML 로컬 GPU 백엔드(`21×~42×` 가속)·22장 다변량 실제 사진 블라인드 검증 뷰어까지 실제 작동하는 형태로 구현·검증했다.

### Evoto AI Lab HD 디테일 개선 대비 도달 수준 (정직한 판정)

| 평가 축 | 상업 배포 가능 경로 (`RF++ 512 → 2× SPAN 1024`, Apache+CC-BY) | 연구 참고 상한선 (`GPEN-1024 Native`, 비상업 제한) | Evoto AI Lab (`preview*`, 비동일 조건) |
|---|---|---|---|
| **눈 선명도 (`eyeT`)** | **`58.11`** (Phase 4 `45.43` 대비 **+27.9%**, GT `74.03`) | **`65.84`** (Evoto `68.12`의 **96.7%**) | `68.12` (강한 윤곽 샤프닝·`288×384` 블록 잔존) |
| **지각 품질 (`LPIPS ↓`)** | `0.1148` (Natural) ~ `0.1305` (Ultra HD) | **`0.0795`** (Evoto의 **약 1/3**) | `0.2349` |
| **인물 정체성 (`ArcFace ID ↑`)** | **`0.9264~0.9307`** | **`0.9172~0.9208`** | `0.8105` (코·입 5점 이동 `11.0~19.4px`) |
| **색상 보존 (`ΔE vs GT ↓`)** | **`7.3~8.7`** (진녹색 홍채 원색 보존) | **`7.0~7.2`** | `27.9` (입술·홍채·피부 강제 채색) |
| **추론 속도 (RTX 5070 Ti DML)** | **`103 ms`** (`rfpp_int8w` 86ms + `SPAN2×` 19ms) | **`88~94 ms`** | 클라우드 대기 (로컬 미추론) |

**핵심 결론**:
1. **병목의 제1 원인은 융합 공식이 아니라 `512px` 입력·출력 해상도 상한**이었다. 동일한 `GPEN` 계열에서도 `512px → 1024px` 네이티브 확장만으로 `PSNR +3.24 dB`, `LPIPS 0.2253 → 0.0923 (2.4배 개선)`, `ArcFace ID 0.8261 → 0.9346`이 개선되었다.
2. **현재 상업 배포 가능 모델(`RestoreFormer++` Apache-2.0)의 한계**: 단일 512px `RF++`는 Evoto나 `GPEN-1024` 대비 원천 미세 디테일이 부드럽고 녹색 홍채를 청회색으로 편향시키며 눈 간격(IOD)을 `-5.4%` 수축시킨다. Phase 8 색상잠금 엔진 + 2단계 `2× SPAN 1024px` 결합으로 정체성과 원색을 지키면서 선명도를 +27.9% 개선했으나, **`GPEN-1024` 수준의 개별 속눈썹·홍채 방사형 질감까지 상업 배포로 달성하려면 향후 상업 안전 네이티브 1024px 얼굴 복원 모델 또는 1-step 경량 확산(Distilled Diffusion) 모델이 필요**하다.
3. **웹 브라우저 단독 실행의 현실적 한계**: WebGPU/WASM은 기본 복원(`2× SPAN`, `NAFNet-SIDD`, `Real-ESRGAN`) 및 512px `RF++`에 적합하나, `1024px` 생성형/확산 모델과 대용량 FP16 가중치(오버플로 위험)에는 로컬 DirectML/CUDA 백엔드(`127.0.0.1:8799`, 외부 전송 0)를 선택 옵션으로 결합하는 하이브리드 전략이 가장 현실적이다.

---

## 2. 단계별 핵심 결과

### Phase 7. 비교 검증 체계 재감사 (`06de348`)
- 상세: [`docs/PHASE7_COMPARISON_AUDIT.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/PHASE7_COMPARISON_AUDIT.md)
- `docs/comparison_v4/`에 100% / 200% / 400% 동일 조건 시트 3종 재생성 완료:
  1. 양안 중심 4-DOF 등방성 유사 변환으로 Evoto `867×1120`(`0.774`) → GT `1152×1536`(`0.750`) **종횡비 왜곡 `29.18% → 0.00%`** 해소.
  2. `BORDER_REFLECT_101` → `BORDER_REPLICATE` 교체로 **좌우 반복 미러 얼굴 0건**.
  3. 24MP 공연 사진 ORB 정합(`100/100 inliers`)으로 Evoto AI NR(`1.000×`) vs AI Lab(`0.667×`, `1.499배` 차이)을 명시 분리하고 Phase 2 WebGPU 내보내기·Phase 4 Hybrid 누락 보완.
  4. `LIMITED EDITION` 셔츠 레터링 중심(`cx=400, cy=528`) 재정렬로 Phase 2의 실제 색수차 프린지 회귀를 100/200/400% 전 배율에서 시각적으로 입증.

### Phase 8. 8부위 해부학 HD 융합 엔진 (`8b761d4`)
- 모듈: [`engine/portrait-hd-fusion.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/portrait-hd-fusion.js) · 보고서: [`docs/PHASE8_ANATOMICAL_HD_ENGINE.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/PHASE8_ANATOMICAL_HD_ENGINE.md)
- 홍채·동공/캐치라이트·속눈썹·눈썹·앞머리/잔머리·입술·피부 모공/선택 보정·수염/턱선 **8부위 독립 제어** + 색상잠금(`±14 Cb/Cr`) + 비대칭 선명도 보호 + 포즈(`yaw`) 게이트 구현.
- `face_concert24` (측면 수염·마이크, `yaw=0.45 → pose_gate=0.292`): `RF++ Raw`가 수염을 뭉갠(`HF 0.722, 피부 0.014, ID 0.7608, LM 21.15px`) 반면, Phase 8 `Portrait HD`는 **`ID 0.9788, LM 1.23px, 수염 HF 0.971, 피부 HF 1.000`** 보존.
- `face_small`: 눈 Tenengrad `43.80 → 46.26 (Natural) → 52.27 (+19.3%, Portrait HD) → 57.25 (+30.7%, Ultra HD)`.

### Phase 9. DirectML GPU 백엔드 · 4요인 소거 실험 · 3프로파일 UI (`2b15e03`)
- 보고서: [`docs/PHASE9_PROFILES_AND_MODELS_REPORT.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/PHASE9_PROFILES_AND_MODELS_REPORT.md)
- `onnxruntime-directml==1.23.0` RTX 5070 Ti 검증: `rfpp_fp16w` **24.9×**(`82.8ms`, 81.70 dB), `rfpp_int8w` **25.2×**(`86.9ms`, 81.44 dB), `gpen_1024` **21.0×**(`93.7ms`, 94.85 dB), `span2x_fp16` **41.9×**(`18.8ms`, 59.27 dB).
- [`tools/local_hq_backend.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tools/local_hq_backend.py), [`engine/generative-hybrid.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/generative-hybrid.js), [`index.html`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/index.html)에 **3프로파일 버튼 + 8부위 수동 슬라이더(실시간 재합성 캐싱) + 실행 환경 선택기 + 2단계 1024px SR 옵션** 연동 (기본 **OFF**, **`추정 디테일 (생성형)`** 명시).
- 전체 회귀 테스트 통과: `test_phase3_hybrid.py` **7/7**, `test_restoration_engine.py` **9/9**, `aperture_regression_test.py` 데스크톱 **8/8** · 모바일 **8/8** (JS/콘솔 에러 0건).

---

## 3. Phase 10. 22장 다변량 실제 사진 평가 (8개 시나리오 · 출처 명확 분리)

- **데이터셋**: 중복 MD5 제거를 거친 **22장의 서로 다른 실제 CC0/PDM/CC-BY 사진** (`p06_front_evoto_ref` 중복 제거 후 Openverse 공식 CC API로 보충, NC/ND 0장).
- **비교 시트**:
  - [`p10_diverse_20photo_grid.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p10_diverse_20photo_grid.png)
  - [`p10_failure_cases_and_guards.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v4/p10_failure_cases_and_guards.png)

### A. 실험용 Python/DirectML GPU 배치 결과 (`RF++ 1024 2-Stage`, **추정 디테일**)

| 시나리오 (8개) | 장수 | 기존(프록시) ID | Natural ID | Portrait HD ID | Ultra HD ID | Natural 눈 배율 | Portrait HD 눈 배율 | Ultra HD 눈 배율 | Ultra HD ΔE | 평균 추론(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean_sharp_hq` (선명 원본) | 3 | 0.978 | 0.936 | 0.896 | 0.893 | 0.91× | 1.01× | 1.12× | 3.64 | 128 |
| `colored_stage_lights` (강한 무대 색조명) | 3 | 0.985 | 0.964 | 0.944 | 0.924 | 1.09× | 1.25× | **1.39×** | **2.10** | 128 |
| `high_iso_concert` (고감도 공연) | 3 | 0.973 | 0.972 | 0.950 | 0.886 | 0.95× | 0.91× | 0.94× | **1.97** | 187 |
| `mild_defocus` (미세 디포커스) | 2 | 0.962 | 0.960 | 0.955 | 0.949 | 0.95× | 1.01× | 1.07× | 2.33 | 124 |
| `motion_blur` (모션 블러 · 주의) | 2 | 0.456 | 0.579 | 0.488 | 0.440 | 1.07× | 1.27× | 1.46× | 1.44 | 130 |
| `multi_person_group` (다중 인물 7~16명) | 2 | 0.994 | 0.990 | 0.982 | 0.970 | 0.93× | 1.00× | 1.08× | 2.46 | 120 |
| `side_profile_occluded` (측면/마이크/안경) | 4 | 0.686 | 0.778 | 0.848 | 0.770 | 0.97× | 1.02× | 1.08× | 3.21 | 122 |
| `telephoto_crop` (망원 크롭) | 3 | 0.970 | 0.944 | 0.896 | 0.887 | 0.97× | 1.02× | 1.07× | 2.54 | 125 |
| **전체 평균 (22장)** | **22** | — | **0.892** | **0.877** | **0.844** | — | — | **1.14×** | **2.55** | **~130** |

### B. 실제 Chrome 웹앱 내보내기 분리 검증 (4장 대표 샘플)

> Python 배치와 명확히 분리하여 실제 `index.html`에서 내보낸 PNG 파일을 비교 뷰어에 통합 표기함.

| 사진 ID | 브라우저 단독 (`2× SPAN` WebGPU Worker, 백엔드 OFF) | 브라우저 + 로컬 GPU 백엔드 (`1024px` Ultra HD, **추정 디테일**) |
|---|---|---|
| `p01_concert_iso25600` | `webgpu` · `935 ms` (콜드) · `512×512` | `DmlExecutionProvider` · `329.7 ms` (콜드) · `1024px` |
| `p04_clean_hq_studio` | `webgpu` · `42 ms` · `512×512` | `DmlExecutionProvider` · `110.6 ms` · `1024px` |
| `p11_colored_` | `webgpu` · `39 ms` · `512×512` | `DmlExecutionProvider` · `120.9 ms` · `1024px` |
| `p15_side_pro` | `webgpu` · `39 ms` · `512×512` | `DmlExecutionProvider` · `113.1 ms` · `1024px` |

---

## 4. 실패한 실험 · 회귀 · 한계 정직 보고

1. **Phase 2 WebGPU `DENOISE` 셔츠 청색 레터링 색수차 프린지 회귀**:
   - `concert_24mp_raw.png`의 `LIMITED EDITION` 경계에서 `|ΔCb|=5.58 (최대 64.3), |ΔCr|=5.88 (최대 60.2), corr(ΔB, ΔR)=-0.307` 무지개 프린지 발생 (평탄부는 `2.39/2.62`).
   - 원인: [`engine/gpu-compositor.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/gpu-compositor.js#L110) 110행 `effC = max(effD * 1.25, 0.92)`가 경계 보호 없이 `2560→4000px` 업샘플 색차를 92~100% 덮어씌움. 기준선 보존 원칙으로 미수정 기록하며, 추후 `effC *= (1.0 - edgeW * 0.65)` 적용 권장.
2. **`RestoreFormer++` 모델 자체의 `-5.4%` 눈 간격(IOD) 내향 수축 및 청회색 홍채 편향**:
   - 동일 역변환 후 `GT 540.8px` vs `RF++ Raw 511.4px (-29.4px)`, `GPEN-512 513.7px (-27.1px)`. (Evoto도 양안 정합 후 코·입 5점 이동 `11.0~19.4px` 확인.)
3. **DirectML FP16 오버플로 (`GFPGAN v1.4`, `CodeFormer`)**:
   - `DmlExecutionProvider`에서 `GFPGANv1.4.fp16.onnx` (`11.07 dB`) 및 `codeformer.fp16.onnx` (`13.00 dB`) 수치 폭발 발생 → 해당 2종은 `CPUExecutionProvider`로 우회 측정.
4. **극심한 모션 블러에서의 생성형 환각 (`p09_motion_b`)**:
   - 방향성 블러가 심한 사진에 생성형 모델을 직접 넣으면 이동된 유령 얼굴을 생성하고 `ArcFace ID 0.024`로 붕괴함. 반드시 `NAFNet-GoPro` 디블러 선행 또는 모션 블러 감지 시 자동 차단 필요.
5. **두꺼운 안경테 근접 촬영 시 렌즈 뒤 얼룩 생성 (`p18_side_pro`)**:
   - `dE=5.5` (22장 중 최악). 안경테/렌즈 전용 세그멘테이션 마스크가 없으면 렌즈 뒤 피부에 암적색 가짜 모공을 생성함.
6. **극단 측면/저신뢰 얼굴 검출 한계**:
   - `face_tele` YuNet 재검출 흔들림(`ArcFace 0.14~1.00`), `p16_side_pro` (`yaw=0.97`, 실루엣 프로필)에서 `pose_gate=0.28`로 잘 방어했으나 생성형 자체의 효용은 거의 없음(`ID 0.696`).
7. **비영리/제한 라이선스 차단 목록 (기본 배포 제외)**:
   - `GPEN-512/1024`, `GFPGAN v1.4` (StyleGAN2 종속), `CodeFormer` (NTU S-Lab NC), `HYPIR` (NC), `DifFace` (NTU S-Lab NC), `DR2` (CC BY-NC-SA 4.0), `SUPIR` (NC).

---

## 5. 로컬 실행 및 블라인드 비교 뷰어 사용 방법

단일 명령으로 **메인 웹앱 + 블라인드 비교 뷰어 + 선택 로컬 DirectML GPU 백엔드**를 한 번에 기동할 수 있다.

```powershell
# 권장: 메인 웹앱 + 비교 뷰어 + 로컬 DirectML GPU 백엔드 (127.0.0.1 전용, 외부 전송 0)
python tools/run_local_demo.py

# 브라우저 단독 모드 (로컬 GPU 백엔드 OFF)
python tools/run_local_demo.py --no-gpu-backend
```

- **메인 웹앱 (COOP/COEP 활성)**: http://127.0.0.1:8765/index.html
- **블라인드 비교 뷰어**: http://127.0.0.1:8765/tools/comparison_viewer.html
  - 기능: 8개 시나리오 필터 · **블라인드 A/B 셔플 및 선호 투표/정답 공개** · **스플릿 스와이프** · **100%/200%/400% 픽셀 동기 루페** · 출처 배지(`실제 웹앱 내보내기 (브라우저 단독/로컬 GPU)`, `실험용 Python/GPU 배치`, `Evoto 미리보기*`, `추정 디테일`)
- **검증 결과**: `verify_viewer.py` 헤드리스 Chrome 종단 간 검증 **`page_errors=0, console_errors=0`**.
