# 미해결 문제 및 향후 개선 로드맵

## 1. 현재 남은 제약 사항 (Verified Limitations)
1. **전용 모션·초점 디블러 AI 모델 미내장**:
   - `kurzemnieks/nafnet-gopro-onnx`는 `width64` 모델(259.41 MB FP32)로 브라우저 기본 배포에 부적합했습니다.
   - 경량 `NAFNet-GoPro-width32` FP16(~58 MB, MIT)을 PyTorch→ONNX로 직접 변환 후 Cloudflare R2에 **선택 다운로드**로 배치하면 `T2_blur`(흔들림/핀 나감) 복원 성능을 추가로 크게 끌어올릴 수 있습니다.
2. **Evoto AI 동적 실측 비교 미수행**:
   - 본 개발 세션에서 로컬 Evoto 데스크톱 앱이 로그인/실행되지 않았으며, 독점 인증/바이너리 우회 금지 원칙을 준수했습니다.
   - `tools/measure_evoto_runtime.ps1`를 사용해 사용자가 정상 보정/익스포트할 때의 CPU/GPU/RAM/VRAM/네트워크 로그를 수집하고, 동일 테스트 이미지의 Evoto 출력 결과를 `docs/comparison/` 4-way 시트에 투입할 수 있습니다.
3. **고해상도 최종 패스의 HLF 가이디드 필터 GPU화**:
   - 현재 실시간 슬라이더 드래그(`_fastDrag`)는 WebGL2 셰이더(`engine/gpu-compositor.js`)로 `2~3 ms`에 실행되지만, 최종 정지 출력의 Guided Luma Base(HLF)와 3존 눈동자(동공/홍채/캐치라이트) 정밀 연산은 CPU 패리티 경로(`engine/portrait-detail.js`)에서 수행됩니다. 향후 2-Pass Separable WebGL2 FBO로 이전하면 4K 정지 프레임도 `<16 ms`에 처리 가능합니다.
4. **`1xDeJPG_realplksr_otf` 고정 타일 크기(256×256)**:
   - 해당 모델은 ONNX 입력이 `[1,3,256,256]` 정적 셰이프라 현재 `fixedHW: 256`으로 타일링합니다.
5. **안경 반사광 및 정체성 보존(ArcFace 임베딩) 자동 측정**:
   - 현재는 안경 보호 ROI(`others` 클래스 + 눈 주변 프레임 영역)와 YCrCb `±34` 휘도 델타 클램프로 변형·할로를 방지합니다. 향후 상업적 라이선스가 안전한 얼굴 인식 임베딩 지표 검증을 추가할 수 있습니다.

## 2. 실제 배포 및 외부 승인 필요 체크리스트
> 아래 항목은 사용자 승인 없이 실행하지 않았습니다.

- [ ] `feat/nextgen-restoration-engine` 브랜치 리뷰 및 `main` 병합 승인
- [ ] Cloudflare Workers 배포(`wrangler deploy`) 승인 — `worker.js`의 COOP/COEP(`same-origin` / `credentialless`) 헤더가 실제 운영 도메인의 모든 기능(D1 통계, R2 모델, PDF.js, MediaPipe)과 호환되는지 스테이징 점검 권장
- [ ] R2 버킷(`aperture-models`)에 선택적 `NAFNet-GoPro-w32 (FP16)` 또는 `4xNomosWebPhoto (FP16, 33MB)` 업로드 여부 승인
- [ ] UI 라이선스 고지 모달에 `CC-BY-4.0` 저작자(`Philip Hofmann / Helaman`) 표기 최종 확인
