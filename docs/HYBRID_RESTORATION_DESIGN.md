# Hybrid ROI & Frequency-Separation Restoration Design (Phase 4)

> **Benchmark Sheet (200% Zoom)**: [`hybrid_fusion_6strategies_200pct.png`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/docs/comparison_v3/hybrid_fusion_6strategies_200pct.png)
> **Prototype Source**: [`hybrid_prototype.py`](file:///C:/Users/qp903/.gemini/antigravity/brain/ccdb0e34-be41-4c88-bb59-4c435f552e5a/scratch/phase3_eval/hybrid_prototype.py)
> **Production Web Module**: [`engine/generative-hybrid.js`](file:///I:/내 드라이브/백업자료/게임프로젝트/aperture-world-portrait-hd/engine/generative-hybrid.js)

## 1. 9-Stage Hybrid Restoration Pipeline

Rather than running generative models across an entire photograph (which erases genuine textures, shifts colors, and alters background/clothing), our hybrid architecture strictly isolates generative inference to aligned facial ROIs and blends only verified, confidence-gated frequency bands:

```text
1. 8-Axis Degradation Diagnosis        (engine/diagnostics.js — multi-patch, ISO-aware, motion-vs-defocus)
2. Base Non-Generative Restoration     (Phase 2: NAFNet-SIDD + edgeAdp_strict / FBCNN / NAFNet-GoPro / SR)
3. Multi-Face Detection (5-Point)      (MediaPipe 478-pt landmarks in browser; YuNet ONNX offline)
4. Canonical 4-DOF Similarity Warp     (5-point -> FFHQ-512 aligned ROI, round-trip error = 0.0 px)
5. Generative Face Detail Inference    (RestoreFormer++ Apache-2.0, int8w 74 MB WebGPU 318 ms, [-1, 1])
6. Subpixel Alignment                  (Phase correlation, clamped ±3 px; prevents double-edge ghosting)
7. Multi-Scale YCrCb Frequency Split   (Low σ=6.0 / Mid σ=1.8–6.0 / High <1.8 luminance + separate Cr/Cb)
8. Part-Confidence Adaptive Fusion     (Anatomical map + low-freq consistency & edge-erase gates)
9. Feathered Inverse-Warp Recombine    (Full original-resolution canvas, zero global re-sampling)
```

## 2. Quantitative Comparison of All 6 Fusion Strategies

Evaluated using commercial-safe **RestoreFormer++ (`rfpp_fp16w`, Apache-2.0)** across **3 diverse identities** (`face_front`, `face_tele`, `face_small`) × **5 degradations** (`lowres_bicubic512`, `defocus`, `motion`, `jpeg28`, `noise18`):

| Strategy | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | ArcFace ID ↑ | LM Disp (px) ↓ | ΔE ↓ | eyeHF (1.0=GT) | skinHF (1.0=GT) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `full_replace` | `23.42` | `0.6210` | `0.3176` | `0.1886` | `0.7775` | `18.93 px` | `6.40` | `0.897` | `1.086` | Color shift (green iris → blue!), identity drift |
| `rgb_blend` (`w=0.65`) | `25.93` | `0.6926` | **`0.2845`** | **`0.1777`** | `0.8762` | `9.64 px` | **`5.39`** | `0.806` | `0.910` | Still shifts iris hue & blurs lashes |
| `ycrcb_luma` (`w=0.70`) | `25.04` | `0.6349` | `0.3012` | `0.1920` | `0.8793` | `8.97 px` | `6.60` | `0.809` | `0.924` | Fixes hue shift; still smooths pores |
| `freq_sep_hf` (`σ=4.0`) | `25.28` | `0.6306` | `0.3015` | `0.1898` | `0.8551` | `11.94 px` | `6.35` | `0.805` | `0.934` | **Does NOT prevent identity/LM drift alone** |
| `multiscale_lap` (3-band) | `25.22` | `0.6306` | `0.3033` | `0.1894` | `0.8540` | `12.16 px` | `6.37` | `0.799` | `0.943` | Similar limitation without spatial gating |
| **`part_confidence_adaptive`** | **`28.30`** | **`0.7180`** | `0.3206` | `0.1900` | **`0.9474`** | **`3.43 px`** | `5.72` | **`0.939`** | **`0.985`** | **WINNER (+4.88 dB, 5.5× lower LM drift)** |

## 3. Critical Scientific Answer: Does Frequency Separation Alone Prevent Identity Drift?

**No.** Comparing `freq_sep_hf` (`ID = 0.8551, LM = 11.94 px, PSNR = 25.28 dB`) directly against `part_confidence_adaptive` (`ID = 0.9474, LM = 3.43 px, PSNR = 28.30 dB`) demonstrates that **spatial anatomical weighting + consistency gating** — not frequency separation alone — is essential to prevent identity distortion:

- **Eye & Iris Color Preservation**: In the 200% zoom sheet, `full_replace` turned the subject's natural green iris **blue**. `ycrcb_luma` and `part_confidence_adaptive` both restore true green iris chromaticity.
- **Skin Pore & Mole Preservation**: Global strategies (`full_replace`, `rgb_blend`, `freq_sep_hf`) flatten natural cheek micro-texture. Holding the skin baseline weight at `0.22` inside `part_confidence_adaptive` preserves natural skin texture (`skinHF = 0.985`, virtually indistinguishable from GT `1.000`).
- **Low-Frequency Consistency & Edge-Erase Gates**: Whenever `|low(gen) - low(base)| > 12`, confidence smoothly decays toward `0.25`, protecting eyeglasses rims, earrings, moles, and facial contours from hallucinated shifts.
- **Pupil Core Protection**: Suppressing the inner pupil weight (`r ≈ 9 px`) prevents catchlight shape distortion.

## 4. Recovered Optical Signal vs. Estimated Detail (`추정 디테일`)

All generative pixels injected during Stages 5–8 are **estimated high-frequency detail (`추정 디테일`)**, NOT mathematically recovered optical ground truth. Therefore:
1. Default restoration ALWAYS runs **non-generative** Phase 2 models (`NAFNet-SIDD + edgeAdp_strict`, `SPAN 2×`, `Real-ESRGAN`, `FBCNN`, `NAFNet-GoPro`).
2. `GenerativeHybrid` ships strictly **OFF by default** behind an explicit opt-in toggle clearly labeled **`실험적: 생성형 인물 디테일 복원 (추정 디테일)`**.
3. On sharp high-ISO profile photos (e.g., `concert_24mp_raw.jpg`), raw generative face replacement can hurt realism by smoothing real facial hair and skin texture — reinforcing why opt-in + adaptive gating are mandatory.
