# 모델 라이선스 및 출처 목록 (Commercial-Safe Audit)

본 문서는 Aperture World Portrait HD 차세대 이미지 복원 엔진에서 검토·채택·제외한 모든 AI 모델의 **코드 라이선스 / 가중치 라이선스 / 데이터셋 의존성 / 상업적 배포 가능 여부**를 분리 검증한 결과입니다.

## 1. 기본 내장 채택 모델 (`ai-models/` 번들 — 모두 25 MiB 이하 파일 단위 준수)

| 모델 ID | 파일명 | 용량 | 코드 라이선스 | 가중치 라이선스 | 출처 및 저작자 | 상업 배포 | 출처 표기 |
| :--- | :--- | ---: | :--- | :--- | :--- | :---: | :---: |
| `span2x-nomos` | `2x-nomosuni-span-multijpg-fp16.onnx` | **0.80 MB** (840,896 B) | Apache-2.0 (SPAN) | **CC-BY-4.0** | [Phips/2xNomosUni_span_multijpg](https://huggingface.co/Phips/2xNomosUni_span_multijpg) · ONNX opset 17 변환본 ([nesaorg](https://huggingface.co/nesaorg/2xNomosUni_span_multijpg_fp32_opset17)), FP16 변환 + WebGPU `/Clip` 우회 패치 | **가능** | 필수 |
| `dejpeg-realplksr` | `1x-dejpg-realplksr-fp16.onnx` | **14.20 MB** (14,893,888 B) | Apache-2.0 (RealPLKSR) | **CC-BY-4.0** | [Phips/1xDeJPG_realplksr_otf](https://huggingface.co/Phips/1xDeJPG_realplksr_otf) · ONNX opset 17 변환본 ([nesaorg](https://huggingface.co/nesaorg/1xDeJPG_realplksr_otf_fp32_fullyoptimized)), FP16 변환 (FP32 I/O) | **가능** | 필수 |
| `realesr-general-x4v3` | `realesr-general-x4v3.onnx` | **4.64 MB** (4,866,417 B) | BSD-3-Clause | **BSD-3-Clause** | xinntao / Tencent ARC Lab (`Real-ESRGAN`) | **가능** | 필수 |
| `nafnet-sidd-w32` | `nafnet-sidd-w32-fp16.onnx.part00~02` + manifest | **56.23 MB** (58,957,563 B, 20 MiB 분할) | MIT | **MIT** | Megvii Research (`NAFNet`) · ONNX 변환 ([tomfl/obscura-models](https://huggingface.co/tomfl/obscura-models)) | **가능** | 필수 |
| `modnet-fp16` | `modnet-fp16.onnx` | **12.38 MB** (12,984,781 B) | Apache-2.0 | **Apache-2.0** | ZHKKKe / MODNet | **가능** | 필수 |

> **고지 사항**: `CC-BY-4.0` 모델(`2xNomosUni_span_multijpg`, `1xDeJPG_realplksr_otf`)을 배포할 때는 UI 정보/라이선스 모달 또는 배포 고지문에 제작자 **Philip Hofmann (Helaman / Phips)**, 원 출처 링크, 라이선스(`CC-BY-4.0`), 변경 사항(ONNX FP16 변환 및 `SPAN` 출력 `Clip` 노드 우회)을 명시해야 합니다.

## 2. 브라우저 런타임 / 세그멘테이션 라이브러리 (CDN)

| 구성요소 | 라이선스 | 용도 | 상업 배포 |
| :--- | :--- | :--- | :---: |
| ONNX Runtime Web `1.21.0` (`ai-models/ort/` + jsDelivr) | MIT | WebGPU / WASM SIMD+Threads 추론 | **가능** |
| MediaPipe Face Landmarker (`478pt + 10 iris`) | Apache-2.0 | 눈·홍채·눈썹·입술 정밀 폴리곤 마스크 | **가능** |
| MediaPipe Multi-Class Selfie Segmenter (`256×256`, 6-class) | Apache-2.0 | 배경·머리카락·바디피부·얼굴피부·의류·기타(액세서리) | **가능** |

## 3. 라이선스 재검증 수정 및 제외 모델 (기본 배포 제외)

| 모델 | 확인된 라이선스 | 기존 보고서 대비 정정 / 제외 사유 |
| :--- | :--- | :--- |
| **FBCNN (`fbcnn_color`)** | **Apache-2.0** | 기존 보고서에 `MIT`로 기재되어 있었으나 공식 저장소(`jiaxi-jiang/FBCNN`) 확인 결과 **Apache-2.0**. 상업 배포는 가능하나 ONNX 용량이 **137.22 MB FP32 (~69 MB FP16)**로 과대하여 기본 내장 대신 `1xDeJPG_realplksr_otf`(14.20 MB) 채택. |
| **SegFormer 19-class (`model_quantized.onnx`, 89MB)** | MiT 백본 + CelebAMask-HQ (비영리 제약 주의) | 기본 배포 제외. 사용자가 선택적으로 켜는 기존 R2 Pro 옵션에만 유지(상업 배포 시 제거 권장). |
| **GFPGAN v1.4** | 코드 Apache-2.0 / 가중치 StyleGAN2-NC·FFHQ 의존 | 상업적 기본 배포 제외. |
| **CodeFormer** | S-Lab License 1.0 (비영리 전용) | 기본 배포 제외. |
| **Kim2091/UltraSharp** | `CC-BY-NC-SA-4.0` (비영리 전용) | 기본 배포 제외. |
| **NAFNet-GoPro-width64 (ONNX)** | MIT | 상업 배포 가능하나 `kurzemnieks/nafnet-gopro-onnx` FP32 용량이 **259.41 MB**로 브라우저 기본 내장 불가. 경량 `width32` FP16 (~58 MB)은 향후 R2 선택 다운로드 후보로 유지. |

## 4. 비교 벤치마크 테스트 이미지 출처 (저장소 미포함 / 로컬 scratch 전용)
- `front_portrait_GT.png`: Wikimedia Commons `File:Char (4088888924).jpg` (`CC BY-SA 2.0`, 테스트용 로컬 scratch에서만 사용)
- `eye_closeup_GT.png`: Wikimedia Commons `File:The Feminine Eye - Photo by Alyssa L. Miller.jpg` (`CC BY 2.0`, 테스트용 로컬 scratch에서만 사용)
- `stage_closeup_GT.png`: 로컬 샘플 이미지 (저장소에 미커밋)
