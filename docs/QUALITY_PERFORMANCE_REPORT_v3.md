# Aperture World Portrait HD — Quality & Performance Report v3

> **Branch**: `feat/nextgen-restoration-engine` (main branch & `aperture-world-v1.3.7-backup` completely untouched; zero R2 uploads; zero additional Evoto quota spent)
> **Companion Reports**:
> - [`EVOTO_HD_DETAIL_STUDY.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/EVOTO_HD_DETAIL_STUDY.md) (Phase 1)
> - [`MODEL_COMPATIBILITY_AND_LICENSE_REPORT.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/MODEL_COMPATIBILITY_AND_LICENSE_REPORT.md) (Phase 3)
> - [`GENERATIVE_PORTRAIT_RESTORATION_REPORT.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/GENERATIVE_PORTRAIT_RESTORATION_REPORT.md) (Phase 3)
> - [`HYBRID_RESTORATION_DESIGN.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/HYBRID_RESTORATION_DESIGN.md) (Phase 4)
> **Comparison Sheets (`docs/comparison_v3/`)**:
> - [`phase2_general_restoration_200pct.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/phase2_general_restoration_200pct.png)
> - [`portrait_lowres_full_100_200_cmp.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/portrait_lowres_full_100_200_cmp.png)
> - [`real_24mp_concert_100_200_cmp.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/real_24mp_concert_100_200_cmp.png)
> - [`generative_benchmark_sheet_face_front.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/generative_benchmark_sheet_face_front.png)
> - [`hybrid_fusion_6strategies_200pct.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/hybrid_fusion_6strategies_200pct.png)
> - [`evoto_gen1_lowres_portrait_cmp.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/evoto_gen1_lowres_portrait_cmp.png) *(right-thumbnail squish fixed)*
> - [`evoto_ainr_vs_ailab_24mp_100.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/evoto_ainr_vs_ailab_24mp_100.png)

---

## 1. Phase 2 — All 6 P0 Issues Resolved (Real Chrome Export Results)

Verified via real headless Chrome UI-driven file downloads (`PNG`, `natural` resolution) — NOT offline mock scripts:

| P0 Issue | Old Next-Gen (`dd67d58`) | Phase 2 Verified (`4785e66`) | Status |
|---|---|---|---|
| **P0-1** Noise→SR(4×) chaining | `studio_T4_noise`: `30.36 dB`, `LPIPS 0.368`, `NOISE 16` | **`DENOISE` only**: **`31.65 dB` (+1.29 dB)**, **`LPIPS 0.1688` (2.2× better)**, `NOISE 10.0` (beats Evoto AI NR LPIPS `0.1967`!) | **FIXED** |
| **P0-1** (`concert_T4_noise`) | `31.89 dB`, `NOISE 8` | **`33.88 dB` (+1.99 dB)**, `SSIM 0.8481`, `LPIPS 0.2298`, **`NOISE 5.0`**, `1.6 s` | **FIXED** |
| **P0-2** SR export crushed to `128×128` | Exported `128×128` (`BLK 7.07`) | Exported **`512×512`**: `27.70 dB` bundled (`SR4×`); `27.64 dB / LPIPS 0.3251` optional `x4plusOpt` | **FIXED** |
| **P0-3** 24 MP ISO 25600 NR skip | Silently skipped (`원본 유지`) | **`concert_24mp_raw.jpg`** (`4000×6016`, EXIF ISO 25600) → **`DENOISE (WebGPU)` in `7.4 s`** | **FIXED** |
| **P0-4** Legacy DeJPG regression | `31.29 dB`, `HALO 4.37`, `35 s` (`1x-dejpg-realplksr`) | Bundled `SR(2×)`: **`31.93 dB`, `HALO 1.45`, `0.8 s` (42× faster!)**; Optional `FBCNN WebGPU`: **`32.87 dB`** (`concert_T3_jpeg_q28`: **`37.26 dB / LPIPS 0.0754 / 0.73 s`!**) | **FIXED** |
| **P0-5** Preview-vs-export parity | Unverified | **`40.80–44.05 dB`** (`T1: 44.05`, `T3: 43.83`, `T4: 40.80` — all `> 38 dB`) | **FIXED** |
| **P0-6** Motion-vs-defocus confusion | False positives on GT/JPEG/defocus/24MP | 4-dir 2nd-deriv `d2Ratio` + `isBlurred` + `effLapVar >= 10` → **100% routing accuracy across all 14 images** (`concert_T2_motion` w/ WASM `NAFNet-GoPro`: **`34.92 dB / SSIM 0.9459 / LPIPS 0.0945`**; `T2_defocus` → `SR(2×)`, NOT deblur!) | **FIXED** |

### Regression & Integration Verification Summary
- `tests/test_restoration_engine.py`: **PASS 9 / FAIL 0** (`crossOriginIsolated=True`, `maxLongTask=0 ms`, `0` JS/console errors)
- `tests/aperture_regression_test.py` (desktop `--run-edits`): **PASS 10 / FAIL 0**
- `tests/aperture_regression_test.py` (mobile `--run-edits`): **PASS 10 / FAIL 0**
- `tests/test_phase3_hybrid.py` (Phase 5): **PASS 7 / FAIL 0** (5-pt round-trip error `0.0 px`, `512×512` JS fusion `303 ms`, default `OFF` + `추정 디테일` label verified, live Browser → Strategy C `127.0.0.1:8799` `RestoreFormer++ int8w` inference verified)

---

## 2. Phase 3 & 4 — Real-Photo Generative & Hybrid Quality Highlights

- **Sole commercial-safe generative model**: **`RestoreFormer++` (Apache-2.0)**. `int8w` (`74.4 MB`) runs in **`318 ms` per 512×512 face on Chrome WebGPU**, matching `fp16w` (`147.5 MB`, `916 ms`) numerically and visually (`PSNR 22.38 vs 22.37`, `ArcFace ID 0.8517 vs 0.8514`, `LM 1.86 vs 1.91 px`).
- **Winning hybrid fusion (`part_confidence_adaptive`)** vs. raw replacement (`rfpp_fp16w`, 3 IDs × 5 degradations):
  - PSNR: `23.42 →` **`28.30 dB` (+4.88 dB)**
  - ArcFace Identity: `0.7775 →` **`0.9474`** (`freq_sep_hf` alone only reached `0.8551`)
  - 5-Point Landmark Drift: `18.93 px →` **`3.43 px` (5.5× reduction)**
  - Cheek Skin Texture Ratio: `1.086 / 0.47 (front) →` **`0.985`** (preserves pores & subtle moles)
  - Eye/Lash HF Ratio: **`0.939`**
- **Honest Failure Case (Profile High-ISO)**: On real `concert_24mp_raw.jpg` (side-profile singer, ISO 25600), raw `RestoreFormer++` smoothed beard hairs and nose pores — confirming why **default restoration stays strictly non-generative** and `GenerativeHybrid` remains **OFF by default** as an opt-in **`추정 디테일`** tool.

---

## 3. Execution Strategy Comparison (A vs B vs C vs Cloud)

| Dimension | A. Browser Lightweight (Bundled Default) | B. Browser HQ ROI (Opt-In WebGPU) | C. Optional Local Python Backend (`tools/local_hq_backend.py`) | D. Cloud API (e.g., Evoto AI Lab model) |
|---|---|---|---|---|
| **Download / Setup** | `~74 MB` bundled (`SPAN 2×`, `Real-ESRGAN v3`, `NAFNet-SIDD`, `MODNet`) | `+74–300 MB` optional (`RF++ int8w`, `x4+`, `FBCNN`, `NAFNet-GoPro`) | One-time Python/ONNX install (`127.0.0.1:8799`) | Zero local install (proprietary app/cloud) |
| **Inference Speed** | `0.8–7.4 s` (24 MP WebGPU) | `0.32 s/face` (`RF++ int8w` WebGPU) + `0.7–8 s` optional tiles | `2.1–7.2 s/face` (CPU ONNX; faster w/ native CUDA) | `~10–14 s` (upload + server queue + download) |
| **Privacy** | **100% Local** (zero upload) | **100% Local** (zero upload) | **100% Local** (`127.0.0.1` only) | **Uploads photos to third-party servers** |
| **Ongoing Cost** | **$0** | **$0** | **$0** | **Per-image paid credits / quota** |
| **Commercial License** | Verified (Apache-2.0 / BSD-3 / MIT / CC-BY-4.0) | Verified (Apache-2.0 / BSD-3 / MIT) | Verified (Apache-2.0 `RF++`) | Proprietary TOS |
| **Mobile / Offline** | Supported (WebGPU/WASM fallback) | Desktop GPU recommended (`int8w` 74 MB) | Desktop only | Requires online connection |
| **Visual Ceiling** | Excellent **NR, JPEG, SR** (matches Evoto AI NR!) | Adds crisp eye/lash/lip **estimated detail** | Extensible to heavier native GPU models | Highest micro-detail polish (at cost of skin smoothing & cloud privacy) |

---

## 4. Honest Gap Assessment vs. Evoto AI Lab & Browser Ceilings

1. **Where Aperture Now Matches or Exceeds Evoto**:
   - **High-ISO Denoising (`AI 노이즈 제거`)**: Phase 2 `NAFNet-SIDD + edgeAdp_strict` achieved `31.65 dB / LPIPS 0.1688 / NOISE 10.0` on `studio_T4_noise` vs. Evoto's `31.71 dB / LPIPS 0.1967 / NOISE 11.0` — **100% locally in browser with zero upload and zero per-export fee**.
   - **JPEG Restoration & Motion Deblur**: Optional `FBCNN` (`37.26 dB` in `0.73 s`) and WASM-safe `NAFNet-GoPro` (`34.92 dB`) recover authentic optical signal cleanly.
   - **Skin Pores & Identity Fidelity**: Phase 4 `part_confidence_adaptive` preserves natural cheek pores (`0.985`), subtle moles, and true iris color (`ArcFace 0.9474`) without Evoto AI Lab's "airbrushed doll skin" smoothing visible on `evoto_gen1_lowres_portrait_cmp.png`.
2. **Where Evoto AI Lab Remains Ahead (Honest Browser Ceiling)**:
   - On severely degraded low-res portraits (`288×384`), Evoto AI Lab's cloud generative model produces **noticeably crisper, glossy individual eyelashes, radial iris texture, and lip specular sheen** than Apache-2.0 `RestoreFormer++ int8w`.
   - **Why**: Evoto executes a multi-GB proprietary server-side generative pipeline (`TX +6.7–12 MB`, `~8–13 s`), whereas client-side browser WebGPU is constrained by download size (`<150–250 MB`), `25 MiB` static Worker hosting chunk limits, ORT-Web FP16 shader numerical bugs (`SCUNet` & `NAFNet-GoPro` require WASM fallback), and commercial license restrictions (`SUPIR`, `CodeFormer`, `InvSR`, `GPEN` are all NC/restricted).
3. **Recommended Next Engineering Steps**:
   - Add WebGPU **CUDA/DirectML native acceleration** option inside `tools/local_hq_backend.py` (cuts Strategy C CPU latency from `~7 s` down to `<0.3 s` on desktop RTX GPUs).
   - Provide an in-app **optional model manager UI** (pulling chunked `ai-models/optional/` manifests from approved user/CDN storage into Cache API — only after explicit deployment approval).
   - Monitor emerging **commercial-safe (Apache-2.0 / MIT), distilled 1-step diffusion** face restoration models under `250 MB` quantized ONNX to close the remaining eyelash/iris micro-texture gap locally.
   - Add side-profile / occlusion pose gating (skip `RestoreFormer++` when yaw `> 35°` or high-ISO clean input) to prevent profile smoothing artifacts like the one documented honestly in `real_24mp_concert_100_200_cmp.png`.
