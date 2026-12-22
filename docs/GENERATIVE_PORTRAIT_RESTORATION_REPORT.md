# Generative Portrait Restoration Benchmark Report (Phase 3)

> **Purpose**: Evaluate open generative face restoration architectures purely on **portrait fine-detail quality, identity preservation, landmark stability, color fidelity, and skin naturalness** before evaluating browser feasibility and license safety.
> **Contact Sheet**: [`generative_benchmark_sheet_face_front.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/generative_benchmark_sheet_face_front.png)
> **License Matrix**: [`MODEL_COMPATIBILITY_AND_LICENSE_REPORT.md`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/MODEL_COMPATIBILITY_AND_LICENSE_REPORT.md)

## 1. 8-Category Public-License Real-Photo Dataset

All photos are verified CC0 / Public Domain / CC-BY (no NC/ND, no personal photos). Manifest: `scratch/phase3_dataset/dataset_manifest.json`.

| # | Category | File | Dimensions | License | Aligned Faces (YuNet 5-pt) |
|---:|---|---|---|---|---|
| 1 | Concert High-ISO | `01_concert_high_iso_24mp.jpg` | `4000×6016` (24 MP, ISO 25600) | CC0 / PD | 1 (`face_concert24`) |
| 2 | Distant Telephoto | `02_distant_telephoto_20mp.jpg` | `5472×3648` (20 MP) | CC0 / PD | 1 (`face_tele`, score `0.846`) |
| 3 | Small-Face High-Res | `03_small_face_highres.jpg` | `3275×4096` (13.4 MP) | Public Domain | 1 (`face_small`) |
| 4 | Slight Motion Blur | `face_front_motion.png` | `512×512` (linear `len=9, 20°`) | Derived from #7 | GT-paired |
| 5 | Defocus Blur | `face_front_defocus.png` | `512×512` (Gaussian `σ=2.4`) | Derived from #7 | GT-paired |
| 6 | JPEG Q28 Full-Face | `face_front_jpeg28.jpg` | `512×512` (JPEG Q28) | Derived from #7 | GT-paired |
| 7 | Clean HQ Portrait | `07_clean_hq_portrait.png` | `1152×1536` (Evoto Gen 1 GT) | CC0 / PD | 1 (`face_front`) |
| 8 | Multi-Person Group | `08_multi_person_group.jpg` | `3872×2592` (10 MP) | CC BY 2.0 | **15 faces** |

> **Honest Note on 45 MP Stress Input**: `concert_45mp_stress.jpg` (`8192×5464`) is explicitly labeled as an **upscaled stress-test input** rather than a native 45 MP sensor RAW capture.

## 2. Quantitative Benchmark Results (Canonical FFHQ-512 Aligned Face ROIs)

Evaluation suite: [`portrait_metrics.py`](file:///C:/Users/qp903/.gemini/antigravity/brain/ccdb0e34-be41-4c88-bb59-4c435f552e5a/scratch/phase3_eval/portrait_metrics.py) — PSNR, SSIM, LPIPS (AlexNet), DISTS, **ArcFace Cosine Similarity** (`arcface_w600k_r50.onnx`, eval-only), **5-point Landmark Displacement (px)**, CIELAB `ΔE`, Halo overshoot, Eye/Lash HF ratio, Skin cheek HF ratio.

### A. Degraded Input Baselines (`face_front`, zero detector outliers)

| Degradation | PSNR (dB) | SSIM | LPIPS ↓ | DISTS ↓ | ArcFace ID ↑ | LM Disp (px) ↓ | ΔE ↓ | eyeHF | skinHF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lowres_bicubic512` | `24.70` | `0.6347` | `0.5020` | `0.2507` | `0.9308` | `2.63` | `4.66` | `0.14` | `0.12` |
| `defocus` (`σ=2.4`) | `24.22` | `0.5948` | `0.5556` | `0.2816` | `0.9234` | `2.95` | `5.01` | `0.08` | `0.06` |
| `motion` (`len=9, 20°`) | `24.44` | `0.6232` | `0.4253` | `0.2355` | `0.9285` | `3.44` | `4.81` | `0.24` | `0.21` |
| `jpeg28` | `26.90` | `0.7961` | `0.1544` | `0.1658` | `0.9352` | `2.08` | `5.07` | `0.72` | `0.57` |
| `noise18` | `23.09` | `0.5681` | `0.2801` | `0.2479` | `0.8433` | `2.18` | `15.93` | `1.62` | `1.96` |

### B. Generative Model Comparison — Clean `face_front` Average (5 Degradations)

| Model | Size | License / Deploy | PSNR | SSIM | LPIPS ↓ | DISTS ↓ | ArcFace ID ↑ | LM Disp ↓ | ΔE ↓ | Halo ↓ | eyeHF | skinHF | CPU ms | Chrome WebGPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`rfpp_fp16w`** | `147.5 MB` | **Apache-2.0 (Deployable)** | `22.37` | `0.5435` | `0.3378` | `0.1916` | `0.8514` | `1.91 px` | `7.01` | `19.02` | `0.52` | `0.47` | `2146` | **`916 ms`** |
| **`rfpp_int8w`** | **`74.4 MB`** | **Apache-2.0 (Deployable)** | `22.38` | `0.5434` | `0.3380` | **`0.1910`** | **`0.8517`** | **`1.86 px`** | `7.01` | `19.01` | `0.51` | `0.47` | `2138` | **`318 ms`** |
| `gfpgan_v14` | `170.3 MB` | StyleGAN2 NC caveat | `23.98` | `0.6307` | `0.3216` | `0.1860` | `0.8501` | `2.91 px` | `5.99` | `16.10` | `0.49` | `0.41` | `1085` | Untested |
| `codeformer_w05` | `188.6 MB` | S-Lab 1.0 NC *(Ref ONLY)* | `23.19` | `0.5824` | `0.3378` | `0.1947` | **`0.6197`** | `3.78 px` | `6.78` | `17.27` | `0.41` | `0.33` | `2578` | Untested |
| `codeformer_w08` | `188.6 MB` | S-Lab 1.0 NC *(Ref ONLY)* | `23.97` | `0.6254` | `0.3267` | `0.1936` | `0.7714` | `3.70 px` | `6.11` | `15.95` | `0.40` | `0.35` | `2449` | Untested |
| `gpen_512` | `142.3 MB` | Restricted *(Ref ONLY)* | `23.36` | `0.6178` | **`0.2908`** | `0.1902` | **`0.8992`** | `1.91 px` | `6.54` | `16.85` | **`0.68`** | `0.56` | `1246` | Untested |

### C. Overall 3-Identity Average (`face_front`, `face_tele`, `face_small` × 5 Degradations)

> **Honest Caveat**: On the profile-angled, dark-stage `face_tele` crop, YuNet occasionally returned `LM = -1` (no detection) or latched onto background highlights (`LM = 62–69 px`), pulling raw `arcface_cos` down for `rfpp_fp16w` (`0.7738`) and `codeformer_w05` (`0.5876`) despite visually aligned faces. Both clean `face_front` and overall averages are reported below without hiding failures.

| Model | PSNR | SSIM | LPIPS ↓ | DISTS ↓ | ArcFace ID (incl. outliers) | ΔE ↓ | eyeHF | skinHF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rfpp_fp16w` | `23.34` | `0.6188` | `0.3170` | **`0.1874`** | `0.7738` | `6.44` | `0.92` | `1.11` |
| `rfpp_int8w` | `23.35` | `0.6191` | `0.3182` | `0.1875` | `0.8349` | `6.46` | `0.91` | `1.11` |
| `gfpgan_v14` | `25.59` | `0.7209` | `0.2972` | `0.1900` | `0.8698` | `5.15` | `1.04` | `1.09` |
| `codeformer_w05` | `24.76` | `0.6754` | `0.3169` | `0.2051` | `0.5876` | `5.27` | `0.94` | `0.98` |
| `codeformer_w08` | `25.83` | `0.7149` | **`0.2952`** | `0.1934` | `0.7461` | `4.68` | `0.94` | `1.00` |
| `gpen_512` | `23.82` | `0.6669` | `0.3263` | `0.2057` | `0.8847` | `5.84` | `1.60` | `1.85` |

## 3. Critical Findings & Honest Failure Analysis

1. **Identity Drift vs. Geometry Stability**:
   - **CodeFormer (`w=0.5`)** caused severe identity drift on `face_front` (`ArcFace 0.93 → 0.62`, `LM 3.78 px`) and heavy plastic skin smoothing (`skinHF = 0.33`). Raising fidelity weight to `w=0.8` recovered `ID = 0.7714` but still trailed `RestoreFormer++` (`0.8517`) and `GPEN-512` (`0.8992`).
   - **RestoreFormer++ (`int8w` & `fp16w`)** achieved the **tightest facial landmark preservation (`1.86–1.91 px`)**, beating both `GFPGAN v1.4` (`2.91 px`) and `CodeFormer` (`3.70–3.78 px`).
2. **Why Raw Generative Replacement Fails Photographic Fidelity**:
   - Every single raw generative model **dropped PSNR below the bicubic/defocus degraded inputs** (`22.37–23.98 dB` vs `24.22–24.70 dB`), shifted global skin/lighting color (`ΔE = 5.99–7.01`), and **over-smoothed cheek pores (`skinHF = 0.33–0.56`)** — mirroring the exact "airbrushed doll skin" trade-off observed on **Evoto AI Lab** in Phase 1!
   - On `jpeg28` and `noise18`, raw generative replacement is strictly worse perceptually than dedicated non-generative Phase 2 models (`FBCNN`: `32.87–37.26 dB`; `NAFNet-SIDD + edgeAdp_strict`: `31.65–33.88 dB`).
3. **Why `RestoreFormer++ int8w` (Apache-2.0) Was Selected for Phase 4/5**:
   - Visually **indistinguishable from `fp16w`** (`PSNR 22.38 vs 22.37`, `ID 0.8517 vs 0.8514`, `LM 1.86 vs 1.91 px`) at **half the download size (`74.4 MB` vs `147.5 MB`)** and **nearly 3× faster WebGPU inference (`318 ms` vs `916 ms` per face)** — while being the **sole commercial-safe Apache-2.0** generative architecture tested!
4. **Why Diffusion Restoration Models (`SUPIR`, `DiffBIR`, `InvSR`, `FaithDiff`) Are Excluded from Web Runtime**:
   - Weight footprint (`6–15 GB`), VRAM (`12–24 GB`), latency (`15–60 s/image` on desktop RTX GPU), lack of ONNX/WebGPU export, and NC licensing (`SUPIR`, `InvSR`) preclude browser deployment.
   - Reaching **Evoto AI Lab-grade** ultra-crisp micro-texture strictly inside a zero-server browser would require **commercial-safe, quantized 1-step distilled diffusion face priors** under `<250 MB` WebGPU — an open research frontier beyond current Apache-2.0 checkpoints.
