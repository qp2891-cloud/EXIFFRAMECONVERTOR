# Aperture World Portrait HD 차세대 이미지 복원 엔진 — 기술 설계 및 변경사항

- **개발 브랜치**: `feat/nextgen-restoration-engine` (백업: `aperture-world-v1.3.7-backup`, `main` 무변경)
- **설계 원칙**: 무서버 브라우저 로컬 추론 유지 · `file://` 및 `http(s)://` 이중 호환 · 기존 UI/기능/단축키/세션 복구 100% 보존 · 상업적 배포 가능(Commercial-Safe) 모델만 기본 내장

## 1. 기존 연구 보고서 재검증 결과 (코드·바이너리 정정)

| 항목 | 기존 보고서 기재 | 실제 재검증 결과 |
| :--- | :--- | :--- |
| MediaPipe Multi-Class Segmenter | 미적용 / 도입 필요 | `index.html`에 이미 적용되어 있었으나 **클래스 5(`others`/액세서리)를 폐기**, `faceSkin+bodySkin` 병합, **`sampleMcMap` 최근접 이웃 샘플링**으로 4K에서 12~16px 계단 경계가 발생함 → **수정 완료**. |
| `computeModnetAlphaCanvas` | 정상 검증됨 | **`outMap[outName].data`를 `await getData()` 없이 동기 참조**하여 WebGPU 환경에서 불안정했고 입출력 텐서 `.dispose()` 누락으로 VRAM 누수 존재 → **수정 완료**. |
| `FBCNN` 라이선스 | MIT | 공식 저장소(`jiaxi-jiang/FBCNN`) 검증 결과 **Apache-2.0** → `MODEL_LICENSES.md` 정정 완료. |
| `2xNomosUni_span_multijpg` WebGPU 호환성 | 최상 | ORT-Web 1.21.0에서 출력 끝단 **`/Clip` 노드가 `Failed to run JSEP kernel` 에러**로 WASM 폴백 유발 → `/Clip` 노드 및 미사용 Constant 2개 제거(클램프 후 최대 오차 `0.000244`, 용량 `840,896 B`) 후 **네이티브 WebGPU 실행 통과**. |
| Evoto AI 정적 vs 런타임 | 정적 심볼 기반 분석 | 본 세션에서 Evoto 프로세스는 미실행 상태이므로 독점 바이너리 실행/복호화 없이 **읽기 전용 리소스 측정 스크립트(`tools/measure_evoto_runtime.ps1`)**를 제공하여 실제 사용자 보정 시 CPU/RAM/GPU/VRAM/네트워크 실측 가능하도록 구성. |

## 2. 모듈형 아키텍처 (`engine/`)

기존 `index.html` 단일 파일 의존성을 줄이되 `file://` 단일 실행 및 GitHub Actions 회귀 테스트 호환성을 유지하기 위해 클래식 `<script src="./engine/...">` IIFE 구조(`window.AWEngine`)로 분리했습니다.

| 모듈 | 역할 |
| :--- | :--- |
| `engine/tiling.js` | 2D Hann(Raised-Cosine) 오버랩 가중치 누적기(`WeightedTileAccumulator`), 적응형 타일 계획(`computeAdaptiveTilePlan`), **1×/2×/4× 비파괴 작업 해상도 분리(`computeWorkingDimensions`)** |
| `engine/models.js` | 상업적 배포 가능 검증 AI 모델 레지스트리(코드/가중치 라이선스·입출력 규격·크기 분리 기록) |
| `engine/diagnostics.js` | **8축 자동 열화 진단기**(해상도, 초점 이탈, 모션 블러 이방성, JPEG 8×8 블록 지수, 휘도/색차 노이즈, 과샤프닝/링잉, 피부 질감 손실, 저조도/암부 손실) + 선택적 라우터(`planRestorationRoute`) |
| `engine/portrait-masks.js` | **11부위 상업용 청정 마스크 생성기** — MediaPipe 6클래스(액세서리 `others` 보존) + 이중선형 보간(`sampleBilinear`) + 다중 얼굴 478점·홍채 10점·눈썹·입술·안경 보호 ROI |
| `engine/portrait-detail.js` | CPU 패리티/최종 출력용 하이브리드 엔진 — **YCrCb 휘도 분리 AI 합성**, **Guided HLF 피부 질감 보존**, **등방성 8방향 DoG + Scharr 엣지 마스킹**, **비대칭 할로 억제**, **3존 눈동자(흰자/홍채·동공 보호/캐치라이트 보존)**, 눈썹 가닥 복원, 안경·액세서리 보호 |
| `engine/gpu-compositor.js` | WebGL2 프래그먼트 셰이더 컴포지터 — 실시간 슬라이더 드래그 시 `<3~16ms` YCrCb 합성 및 등방성 DoG/Scharr 처리(`webglcontextlost`/`restored` 대응) |
| `engine/ai-worker.js` | 전용 Web Worker AI 추론 런타임 — ONNX Runtime Web(WebGPU → WASM SIMD+Threads 폴백), Cache API(`aw-onnx-models-v2`), 20 MiB 청크 매니페스트 결합, 텐서 `.dispose()`, 작업 취소, **WebGPU Device Lost/OOM 자동 WASM 폴백**, LRU 세션 메모리 관리 |
| `engine/ai-client.js` | 메인 스레드 ↔ Worker 비동기 통신 클라이언트(`Transferable ArrayBuffer`, `file://` 시 메인 스레드 자동 폴백) |

## 3. 처리 파이프라인

```mermaid
flowchart TD
    IN["원본 이미지 입력 (EXIF ISO · 해상도)"] --> DIAG["1단계: 8축 자동 열화 진단 (AWEngine.Diagnostics)<br/>해상도 · 초점 · 모션 · JPEG 블록 · 노이즈 · 과샤프닝 · 피부질감 · 저조도"]
    DIAG --> ROUTE{"선택적 스마트 라우터"}
    ROUTE -->|"노이즈 감지"| NR["NAFNet-SIDD-w32 (1×, FP16)<br/>Web Worker · WebGPU · Hann 오버랩 타일"]
    ROUTE -->|"JPEG 8×8 손상"| DJ["1x-DeJPG RealPLKSR (1×, FP16)<br/>원본 해상도 유지"]
    ROUTE -->|"저해상도/복합열화"| SR["2x-NomosUni SPAN (2×, FP16, 0.80MB)<br/>또는 4x-RealESRGAN (저해상도 <1000px)"]
    ROUTE -->|"양호한 고화질 원본"| SKIP["파괴적 글로벌 SR 생략 (1:1 보존)"]
    IN --> MASK["2단계: 11부위 마스크 (Apache 2.0)<br/>MediaPipe 6클래스 + 478pt 다중 얼굴 + MODNet 알파"]
    NR --> FUSE["3단계: YCrCb 휘도 분리 합성 (WebGL2 / CPU)<br/>색감·채도 변형 및 색수차 할로 차단"]
    DJ --> FUSE
    SR --> FUSE
    SKIP --> FUSE
    MASK --> FUSE
    FUSE --> DET["4단계: 11부위 하이브리드 디테일 복원<br/>HLF 피부 모공 보존 · 3존 눈/홍채/캐치라이트 · 눈썹/속눈썹 · 안경 보호 · 등방성 DoG/Scharr"]
    DET --> OUT["최종 출력 (프리뷰/익스포트 해상도 분리)"]
```

## 4. `worker.js` COOP/COEP 설정
Cloudflare Worker 정적 응답(`env.ASSETS`)에 아래 헤더를 추가했습니다.
- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: credentialless` (외부 MediaPipe/CDN 스크립트와 호환되면서 `SharedArrayBuffer` 활성화)
- `Cross-Origin-Resource-Policy: same-origin` (`/ai-models/`, `/engine/` 한정)
