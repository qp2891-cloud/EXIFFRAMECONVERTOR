# Model Compatibility & Primary License Audit Report (Phase 3)

> **Audit Basis**: All licenses verified directly from upstream GitHub repositories / Hugging Face model cards. Runtime compatibility verified in real headless Chrome (RTX 5070 Ti, ORT-Web 1.21.0, COOP/COEP `crossOriginIsolated = true`).

## 1. Summary Decision Matrix

| Model | Role | File Size (ONNX) | Code License | Weight License | Commercial Deploy? | Chrome WebGPU | Chrome WASM | Recommended Delivery |
|---|---|---:|---|---|---|---|---|---|
| `2x-nomosuni-span-multijpg-fp16` | 2× SR / JPEG | 0.80 MB | Apache-2.0 | CC-BY-4.0 | **YES** (attribution) | OK | OK | **Bundled (Default)** |
| `realesr-general-x4v3` | 4× SR (<400px) | 4.64 MB | BSD-3-Clause | BSD-3-Clause | **YES** (attribution) | OK | OK | **Bundled (Default)** |
| `nafnet-sidd-w32-fp16` | 1× Denoise | 56.23 MB | MIT | MIT | **YES** | OK | OK | **Bundled (3 chunks ≤20 MiB)** |
| `modnet-fp16` | Hair/Alpha Matting | 12.38 MB | Apache-2.0 | Apache-2.0 | **YES** | OK | OK | **Bundled (Default)** |
| `1x-dejpg-realplksr-fp16` | Legacy DeJPG | 14.20 MB | Apache-2.0 | CC-BY-4.0 | YES *(Legacy only)* | OK | OK | **Disabled from Auto-Route** (`-0.85 dB / +3.0 halo` regression) |
| `realesrgan_x4plus_fp16` | 4× SR (HQ) | 33.77 MB | BSD-3-Clause | BSD-3-Clause | **YES** (attribution) | **OK (`368 ms`)** | OK (`10.6 s`) | Optional Download (`ai-models/optional/`) |
| `fbcnn_color` | 1× JPEG DeJPEG | 143.89 MB | Apache-2.0 | Apache-2.0 | **YES** | **OK (`605 ms`)** | OK (`6.1 s`) | Optional Download (`ai-models/optional/`) |
| `nafnet_gopro_fp16` | 1× Motion Deblur | 75.76 MB | MIT | MIT | **YES** | **FAIL (overflow)** | **OK (`1152 ms`)** | Optional Download (**force `wasm` EP**) |
| `scunet_c25_fp16` | 1× Denoise (HQ) | 40.33 MB | Apache-2.0 | Apache-2.0 | **YES** | **FAIL (15.7 dB drift)** | **OK (`5.5 s`)** | Optional Download (**force `wasm` EP**) |
| **`RestoreFormer++ fp16w`** | Generative Face ROI | **147.52 MB** | **Apache-2.0** | **Apache-2.0** | **YES** | **OK (`916 ms`)** | OK (`12.7 s`) | **Experimental Opt-In (OFF by default)** |
| **`RestoreFormer++ int8w`** | Generative Face ROI | **74.38 MB** | **Apache-2.0** | **Apache-2.0** | **YES** | **OK (`318 ms`)** | OK (`12.8 s`) | **Experimental Opt-In (OFF by default)** |
| `GFPGAN v1.4 fp16` | Generative Face ROI | 170.26 MB | Apache-2.0* | **Third-party StyleGAN2 NC caveat** | **HOLD / Legal Risk** | Untested | Untested | Excluded from default/deployed bundle |
| `CodeFormer fp16` | Generative Face ROI | 188.58 MB | **S-Lab 1.0 (NC)** | **S-Lab 1.0 (NC)** | **NO** | Untested | Untested | **Benchmark upper-bound ONLY** |
| `GPEN-BFR-512 fp16` | Generative Face ROI | 142.33 MB | **Restricted** | **Restricted** | **NO** | Untested | Untested | **Benchmark comparison ONLY** |
| `SUPIR` | Diffusion Restoration | Multi-GB | **SUPIR NC License** | **SUPIR NC License** | **NO** | Impossible | Impossible | Documented only (strictly NC) |
| `DiffBIR` | Diffusion Restoration | Multi-GB | Apache-2.0 | Conditional on SD v2.1 / SwinIR | **Conditional** | Impossible | Impossible | Documented only (multi-GB VRAM) |
| `InvSR` | Diffusion Inversion SR | Multi-GB | **S-Lab 1.0 (NC)** | **S-Lab 1.0 (NC)** | **NO** | Impossible | Impossible | Documented only (strictly NC) |
| `FaithDiff` | Diffusion SR (CVPR 2025) | Multi-GB | MIT (code) | Conditional on base diffusion weights | **Conditional** | Impossible | Impossible | Documented only (no official ONNX/WebGPU) |

## 2. Empirical Chrome WebGPU vs WASM vs CPU ORT Parity Findings

Tested on real image patches (`studio_macro/T1_lowres`, `T2_motion`, `T3_jpeg_q28`, `T4_noise`, and aligned 512×512 face ROI) via [`test_real_image_parity.py`](file:///C:/Users/qp903/.gemini/antigravity/brain/ccdb0e34-be41-4c88-bb59-4c435f552e5a/scratch/webgpu_probe/test_real_image_parity.py) and [`test_nafnet_gopro_motion.py`](file:///C:/Users/qp903/.gemini/antigravity/brain/ccdb0e34-be41-4c88-bb59-4c435f552e5a/scratch/webgpu_probe/test_nafnet_gopro_motion.py):

| Model | Input Range | WebGPU Latency | WebGPU PSNR vs CPU | WASM Latency | WASM PSNR vs CPU | Engineering Rule |
|---|---:|---:|---:|---:|---:|---|
| `fbcnn_color` | `[0, 1]` | `605 ms` | **`133.35 dB`** | `6116 ms` | `146.27 dB` | WebGPU-first (`forceProvider: null`) |
| `realesrgan_x4plus_fp16` | `[0, 1]` | `368 ms` | **`50.08 dB`** | `10555 ms` | `79.69 dB` | WebGPU-first (`forceProvider: null`) |
| `restoreformer_pp_fp16w` | **`[-1, 1]`** | `916 ms` | **`114.64 dB`** | `12729 ms` | `89.00 dB` | WebGPU-first (`inputRange: [-1, 1]`) |
| `restoreformer_pp_int8w` | **`[-1, 1]`** | **`318 ms`** | **`54.28 dB`** | `12750 ms` | `88.80 dB` | WebGPU-first (`inputRange: [-1, 1]`) |
| `scunet_c25_fp16` | `[0, 1]` | `2363 ms` | **`15.70 dB` (FAIL)** | `5530 ms` | **`85.15 dB`** | **MUST force `wasm` EP** (magenta checkerboard bug on WebGPU FP16) |
| `nafnet_gopro_fp16` | `[0, 1]` | `747 ms` | **`5.78 dB` (FAIL)** | **`1152 ms`** | **`99.00 dB`** | **MUST force `wasm` EP** (FP16 activation overflow `-103k..+237k` on WebGPU) |

### Key Technical Verification Notes
1. **`ORT_DISABLE_ALL` requirement on CPU**: `codeformer.fp16.onnx` crashes ORT's `SimplifiedLayerNormFusion` optimizer during CPU load; setting `graph_optimization_level = ORT_DISABLE_ALL` loads all 6 Phase 3 ONNX graphs reliably.
2. **Input Range Normalization**: Feeding `[0, 1]` into `RestoreFormer++` produces oversaturated/over-contrasted artifacts. Exact `[-1, 1]` normalization (`x / 127.5 - 1`) is verified both numerically and visually and wired into [`engine/ai-worker.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/ai-worker.js).
3. **Zero Unverified R2 Uploads**: All large optional models (`>25 MiB` Cloudflare Workers limit) remain gitignored under `ai-models/optional/` and documented via [`tools/download_optional_models.py`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/tools/download_optional_models.py).

## 3. Excluded / Large Diffusion Models (Research Notes)

- **SUPIR** (`Fanghua-Yu/SUPIR`): SDXL + ControlNet architecture (>10 GB weights, >12–24 GB VRAM, ~15–60s/image on RTX 4090/5070 Ti). Strictly **Non-Commercial** (`SUPIR Software License Agreement`). Cannot run in browser WebGPU; excluded from deployment.
- **DiffBIR** (`XPixelGroup/DiffBIR`): Apache-2.0 code, but relies on external SD v2.1 / SwinIR checkpoints (>6 GB weights, >8 GB VRAM). Multi-step diffusion latency makes client-side WebGPU impractical today.
- **InvSR** (`zsyOAOA/InvSR`, CVPR 2025): Diffusion inversion SR; **S-Lab License 1.0 (Non-Commercial)** — excluded from commercial deployment.
- **FaithDiff** (`JyChen9811/FaithDiff`, CVPR 2025): MIT code license, PyTorch latent diffusion pipeline with no official ONNX/WebGPU export; base diffusion weight terms apply separately.
- **GPEN** (`yangxy/GPEN`): Official high-resolution restoration weights carry commercial-use restrictions and typical InsightFace detector pipelines are NC — excluded from deployment.
- **CodeFormer** (`sczhou/CodeFormer`): **S-Lab License 1.0 (Non-Commercial)** — excluded from deployment; used strictly as a read-only research comparison upper-bound.
- **GFPGAN v1.4** (`TencentARC/GFPGAN`): Apache-2.0 repo code, but **includes StyleGAN2 / DFDNet third-party components** whose NVIDIA StyleGAN2 weights carry non-commercial restrictions — held out of default deployment pending formal legal review.
