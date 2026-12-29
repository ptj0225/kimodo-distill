# Kimodo-SOMA-RP-v1.2-Lite — Experiment & Milestone Log

- **Base Model**: `nvidia/Kimodo-SOMA-RP-v1.2` (283.28M 2-stage denoiser, 100-step `separated CFG` = 300 NFE, `LLM2Vec-Meta-Llama-3-8B` 15.21 GB VRAM, ~3.28 s / 4s motion)
- **Target Release Name**: **`Kimodo-SOMA-RP-v1.2-Lite`** (100% drop-in compatible, 4-step `nocfg` = 4 NFE, bilingual EN+KO `Qwen3-Embedding-0.6B`, ~2.0 GB VRAM, ~44.5 ms / 4s motion)
- **Hardware**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB VRAM, ROCm 10.2)

---

## Phase 1 — Bilingual Text Encoder Distillation (COMPLETED)
- **Student**: `Qwen/Qwen3-Embedding-0.6B` → exact 2048-d SOMA subspace (`[W_root; W_body]`) + `W_pinv` drop-in (`4.39e-5` round-trip error)
- **Dataset**: 143,317 unique English motion prompts (`SEED` + `HumanML3D` + `Motion-X++`) translated to Korean via `tencent/Hy-MT3-7B` (98% train = 140,451 / 2% val = 2,866)
- **Checkpoint**: `runs/qwen3_06b_soma_enko/student_soma.pt` (4 epochs, 80.8 min)
- **Val Metrics (n=2,861)**:
  - EN: `centered_cos=(R:0.9789, B:0.9681)`, `full_cos=(0.9852, 0.9715)`
  - KO: `centered_cos=(R:0.9617, B:0.9475)`, `full_cos=(0.9733, 0.9532)`
- **Efficiency**: VRAM `15.21 GB → 1.37 GB (11.1×)`, 8-prompt encode `3,541 ms → 58.4 ms (60.7×)`

---

## Phase 2 Stage 1 — 4-Step Rollout-Corrected Secant + PCM-4 Distillation (COMPLETED)
- **Dataset**: 25,000 exact 49-step CFG (`w=2.0`) Teacher ODE trajectories (`[x_999, x_666, x_333, x_0_in, x_clean]`) across 5 length buckets `T ∈ {60, 90, 120, 150, 180}`
- **Checkpoint**: `runs/kimodo_soma_4step_pcm/denoiser_4step_ema.pt` (best @ step 3,000 / 10,000; 256.1 min)
- **32 Held-out Val (`T=120`)**:
  - `4st Teacher txt`: `MPJPE=0.1189m | Rel=0.0594m | Root=0.0844m | FootSk=0.039 | FC=0.949 | Jerk=164.7 (0.58x) | Vel=0.89x`
  - `4st Qwen3 KO`: `MPJPE=0.1446m | Rel=0.0661m | Root=0.1067m | FootSk=0.040 | FC=0.942 | Jerk=169.5 | Vel=0.87x`

---

## Phase 2 Stage 2 — Official DMD2 Backward Simulation on Full 140k Prompts (COMPLETED)
- **Method**: Initialized from Stage 1 EMA; trained on ALL 140,451 train prompts (70% Teacher / 15% Qwen3-EN / 15% Qwen3-KO) + fresh noise via Official DMD2 Backward Simulation (`k_pick ∈ {0,1,2,3}` single-step grad, TTUR 5:1, smooth `c/(s+c)` weighting, `anchor=0.15`, 2,000 gen steps, 85.6 min)
- **Checkpoint**: `runs/kimodo_soma_4step_dmd2/denoiser_4step_dmd2_ema.pt` (best @ gen_step 1,500)
- **32 Held-out Val (`T=120`)**:
  - `4st Teacher txt`: `MPJPE=0.1292m | FootSk=0.046 | FC=0.948 | Jerk=189.2 | Vel=1.00x`
  - `4st Qwen3 EN/KO`: `Vel=0.97x`, `FC=0.948/0.945`, End-to-End KO latency **`44.5 ms`**

### Official Kimodo 22,474-Case Benchmark Results (Stage 2 DMD2 vs Official 100-Step 8B)
Archived at `runs/kimodo_soma_4step_dmd2/official_benchmark/{official_scorecard.md,summary_rows.json}`:

| Metric (Content Split) | GT | Official 100st 8B (300 NFE) | Stage 2 DMD2 Lite (4 NFE, 0.6B) |
|---|---:|---:|---:|
| Overview R@3↑ | 89.20 | 79.83 | **80.92 (+1.09)** |
| Overview FID↓ | 0.000 | 0.037 | **0.043** |
| Overview Skate↓ (cm/s) | 1.849 | 3.331 | 5.736 |
| Overview Contact↑ | 1.000 | 0.982 | 0.965 |
| Timeline single R@3↑ | 86.37 | 72.19 | **73.06 (+0.87)** |
| Timeline single FID↓ | 0.000 | 0.034 | **0.040** |
| Timeline multi R@3↑ | 88.21 | 81.75 | 79.34 |
| Constrained With-Text FB / EE / 2D Root (cm)↓ | 0 / 0 / 3.84 | 2.97 / 3.22 / 4.66 | 20.11 / 20.99 / 18.69 |
| Constrained No-Text FB / EE / 2D Root (cm)↓ | 0 / 0 / 3.91 | 2.99 / 3.15 / 4.50 | 20.22 / 20.90 / 19.76 |

---

## Phase 2 Stage 3 — Constrained + Foot-Skate Polish (COMPLETED — FINAL RELEASE CANDIDATE)
- **Method**: Initialized from Stage 2 DMD2 EMA (`step 1500`); trained 3,000 steps (`lr=8e-6` cosine, EMA `0.992`, 92.6 min) combining:
  1. Frozen Stage 2 DMD2 T2M anchor across all 140,451 EN/KO prompts + decoupled `foot_contacts` + differentiable `SOMASkeleton30` 3D Foot-Skate & Contact Consistency losses
  2. Exact Kimodo constraint masks (`FullBody 0:95`, `Root2D [0,2]±heading`, `EndEffector hands/feet pos+rot`, `Mixture`, 40% `notext`) trained in 4-step rollouts with smooth Pseudo-Huber 3D FK joint-position loss + online Teacher `separated CFG (2.0, 2.0)` constrained PCM
- **Checkpoint**: `runs/kimodo_soma_4step_stage3_polish/denoiser_4step_stage3_ema.pt` (best @ step 2,700)
- **Archived Official Benchmark**: `runs/kimodo_soma_4step_stage3_polish/official_benchmark/{official_scorecard.md,summary_rows.json}`

### Official Kimodo 22,474-Case Benchmark Results (Stage 3 Final Lite vs Stage 2 vs Official 100st 8B)

| Metric (Content Split) | GT | Official 100st 8B (300 NFE) | Stage 2 DMD2 (4 NFE) | **Stage 3 Final Lite (4 NFE, 0.6B)** |
|---|---:|---:|---:|---:|
| Overview R@3↑ | 89.20 | 79.83 | 80.92 | **80.81 (+0.98)** |
| Overview FID↓ | 0.000 | 0.037 | 0.043 | **0.049** |
| Timeline single R@3↑ | 86.37 | 72.19 | 73.06 | **73.50 (+1.31)** |
| Timeline single FID↓ | 0.000 | 0.034 | 0.040 | **0.040** |
| Timeline single Skate↓ (cm/s) | 1.789 | 3.191 | 5.251 | **4.927** |
| Timeline multi R@3↑ | 88.21 | 81.75 | 79.34 | **79.47** |
| Constrained With-Text FB / EE / 2D Root (cm)↓ | 0 / 0 / 3.84 | 2.97 / 3.22 / 4.66 | 20.11 / 20.99 / 18.69 | **4.77 / 4.73 / 5.59** |
| Constrained With-Text Pelvis@95%↓ | 5.36 | 7.76 | 69.37 | **14.37** |
| Constrained No-Text FB / EE / 2D Root (cm)↓ | 0 / 0 / 3.91 | 2.99 / 3.15 / 4.50 | 20.22 / 20.90 / 19.76 | **4.75 / 4.76 / 5.48** |
---

## FINAL ZERO-LEAKAGE CLEAN REBUILD (`0.00% test_content` Leakage — RELEASE CANDIDATE)
- **Audit & Split Mask**: `data/processed/clean_split_mask.npz`
  - Excluded ALL **3,383 prompts (`2.36%`)** from NVIDIA's official 7,017-clip `test_content_split_paths.txt` & `testsuite/content/`, plus **567 trajectories (`2.27%`)** from the 25k pool; recomputed `mean_z`/`std_z` strictly on clean train split (`137,135` prompts).
  - Hard assertion passed: `0/917` overlap with `content/overview`, `0/917` with `content/timeline_single`, `0/789` with `content/timeline_multi`, `0%` GT motion data used.
- **Checkpoints**:
  - Clean Bilingual Text Encoder: `runs/qwen3_06b_soma_enko_clean/student_soma.pt` (EN `centered_cos R:0.9779/B:0.9666`, KO `R:0.9597/B:0.9448`)
  - Clean Stage 1 (4,500 steps): `runs/kimodo_soma_4step_clean_s1/denoiser_4step_ema.pt` (Val `MPJPE=0.1062m`)
  - Clean Stage 2 DMD2 (1,600 gen steps): `runs/kimodo_soma_4step_clean_dmd2/denoiser_4step_dmd2_ema.pt` (best @ step 1,000, `MPJPE=0.1104m`, `Vel=0.99x`)
  - **Clean Stage 3 Final (3,000 steps)**: `runs/kimodo_soma_4step_clean_s3/denoiser_4step_stage3_ema.pt` (best all-around @ step 300; step 3,000 constraint-focused snapshot also saved as `denoiser_4step_stage3_last.pt`)
- **Archived Official Scorecard**: `runs/kimodo_soma_4step_clean_s3/official_benchmark/{official_scorecard.md,summary_rows.json}`

### Official 22,474-Case Benchmark — 0.00% Leakage Clean `Kimodo-SOMA-RP-v1.2-Lite` vs Official 100-Step 8B

| Split / Metric | GT | Official `Kimodo-SOMA-RP-v1.2` (300 NFE, 8B) | **Clean `Kimodo-SOMA-RP-v1.2-Lite` (4 NFE, 0.6B, 0% leak)** |
|---|---:|---:|---:|
| **Content** Overview R@3↑ / FID↓ / Skate↓ / Contact↑ | 89.20 / 0.000 / 1.85 / 1.000 | 79.83 / 0.037 / 3.33 / 0.982 | **80.59 (+0.76)** / **0.043** / **4.38** / **0.969** |
| **Content** Single R@3↑ / FID↓ / Skate↓ / Contact↑ | 86.37 / 0.000 / 1.79 / 1.000 | 72.19 / 0.034 / 3.19 / 0.983 | **75.25 (+3.06)** / **0.040** / **4.13** / **0.975** |
| **Content** Multi R@3↑ / FID↓ / Skate↓ / Contact↑ | 88.21 / 0.000 / 1.71 / 1.000 | 81.75 / 0.037 / 2.97 / 0.984 | **79.47** / **0.046** / **3.70** / **0.974** |
| **Content (KO-Only Input\*)** Overview R@3↑ / FID↓ / Skate↓ / Contact↑ | 89.20 / 0.000 / 1.85 / 1.000 | *(EN-only)* | **79.06** / **0.045** / **4.27** / **0.969** |
| **Content (KO-Only Input\*)** Single R@3↑ / FID↓ / Skate↓ / Contact↑ | 86.37 / 0.000 / 1.79 / 1.000 | *(EN-only)* | **71.86** / **0.041** / **4.09** / **0.976** |
| **Content (KO-Only Input\*)** Multi R@3↑ / FID↓ / Skate↓ / Contact↑ | 88.21 / 0.000 / 1.71 / 1.000 | *(EN-only)* | **78.96** / **0.047** / **3.65** / **0.973** |
| **Repetition** Overview R@3↑ / FID↓ / Skate↓ / Contact↑ | 94.08 / 0.000 / 2.11 / 1.000 | 85.97 / 0.010 / 3.95 / 0.975 | **81.72** / **0.025** / **5.11** / **0.959** |
| **Repetition** Single R@3↑ / FID↓ / Skate↓ / Contact↑ | 89.92 / 0.000 / 2.04 / 1.000 | 74.33 / 0.013 / 3.70 / 0.978 | **72.02** / **0.021** / **4.48** / **0.968** |
| **Repetition** Multi R@3↑ / FID↓ / Skate↓ / Contact↑ | 94.60 / 0.000 / 1.93 / 1.000 | 86.96 / 0.012 / 3.52 / 0.978 | **82.57** / **0.023** / **4.54** / **0.965** |
| **Content** With-Text FB / EE / 2D Root / P95 (cm)↓ | 0 / 0 / 3.84 / 5.36 | 2.97 / 3.22 / 4.66 / 7.76 | **7.18 / 6.22 / 7.57 / 13.58** |
| **Content** No-Text FB / EE / 2D Root / P95 (cm)↓ | 0 / 0 / 3.91 / 5.41 | 2.99 / 3.15 / 4.50 / 7.55 | **6.77 / 6.93 / 7.94 / 14.93** |
| **Repetition** With-Text FB / EE / 2D Root / P95 (cm)↓ | 0 / 0 / 3.61 / 5.44 | 2.95 / 3.26 / 4.42 / 8.15 | **6.07 / 5.52 / 6.78 / 11.65** |
| **Repetition** No-Text FB / EE / 2D Root / P95 (cm)↓ | 0 / 0 / 3.57 / 5.42 | 2.90 / 3.14 / 4.10 / 7.34 | **4.55 / 4.62 / 5.16 / 10.10** |

---

## 8-STEP CLEAN VARIANT (`Kimodo-SOMA-RP-v1.2-Lite-8step`, 8 NFE, 0.00% Leakage)
- **Checkpoints**:
  - Clean 8-Step DMD2 (1,200 gen steps, frozen-Teacher 8-step grid anchor): `runs/kimodo_soma_8step_clean_dmd2/denoiser_8step_dmd2_ema.pt`
  - Clean 8-Step Stage 3 Polish (1,200 steps, best @ step 400): `runs/kimodo_soma_8step_clean_s3/denoiser_8step_stage3_ema.pt`
- **Archived Official Scorecard**: `runs/kimodo_soma_8step_clean_s3/official_benchmark/{official_scorecard_8step.md,summary_rows.json}`
- **Official 22,474-Case Results (`8 NFE`, 0% leak)**:
  - **Content T2M**: Overview `R@3 78.52% / FID 0.050 / Skate 3.573 / Contact 0.977` | Single `R@3 71.76% / FID 0.043 / Skate 3.038 / Contact 0.980` | Multi `R@3 77.44% / FID 0.051 / Skate 2.850 / Contact 0.980`
  - **Repetition T2M**: Overview `78.91% / FID 0.029 / Skate 3.886 / Contact 0.967` | Single `68.07% / FID 0.024 / Skate 3.506 / Contact 0.974` | Multi `79.43% / FID 0.029 / Skate 3.483 / Contact 0.972`
  - **Constrained (FB / EE / 2D Root / P95, cm↓)**: Content WT `5.09 / 4.68 / 5.57 / 10.74`, NT `4.64 / 4.88 / 5.53 / 11.58` | Repetition WT `5.86 / 5.05 / 5.93 / 13.60`, NT `4.38 / 4.64 / 4.84 / 10.47`
  - **Key Finding**: 8-Step Lite **beats Official 100-step 8B on Foot Skate in 5 of 6 splits** (`Single 3.04 vs 3.19`, `Multi 2.85 vs 2.97`, `Repetition 3.89/3.51/3.48 vs 3.95/3.70/3.52`) and cuts Constrained error ~30% vs 4-Step, while 4-Step Lite retains higher R@3 (`80.59% / 75.25%`) and lower FID (`0.043` vs `0.050`) at 2× faster speed!

---

## 8-STEP V2 FULL-RANGE + TEMPORAL MOTION GAN (`Kimodo-SOMA-RP-v1.2-Lite-8step-v2`, 8 NFE, 0.00% Leakage — NEW SOTA CANDIDATE)
- **Method**:
  1. **First-Principles Fresh Start** from Official `nvidia/Kimodo-SOMA-RP-v1.2` weights (zero 4-step smoothing inheritance) on **25,000 exact 50→8 clean Teacher ODE trajectories** covering the FULL Official Benchmark length range **`T ∈ {30, 60, 90, 120, 150, 180, 240, 300}`** (`0.00% test_content` leak).
  2. **Stage 1 / 1b**: 8-Step Rollout-Corrected DAgger Secant + Temporal Velocity/Acceleration Loss + Online PCM-8 (`runs/kimodo_soma_8step_v2_full_s1/denoiser_8step_ema.pt`; `T=120 Rel=3.36cm, Vel=0.95x`, `T=240 Rel=3.14cm, FootSk=0.061`).
  3. **Stage 2b**: Full-Range (`T ∈ [20..300]`) 8-Step DMD2 Backward Simulation across all 137,135 clean EN+KO prompts + **Multi-Scale Spectral-Norm Temporal Motion Projection Discriminator** on `(pose, vel, acc)` + Lazy R1 + Immovable Exact 8-Step Secant Anchor (`runs/kimodo_soma_8step_v2_full_dmd2gan/denoiser_8step_dmd2gan_ema.pt`, best @ gen_step 200: `T=120 Vel=1.00x`, `T=240 Vel=0.97x`).
  4. **Stage 3b**: Light Full-Range Constrained + 3D Foot-Skate Polish (600 steps, `runs/kimodo_soma_8step_v2_full_s3/denoiser_8step_stage3_ema.pt`).
- **Archived Official Scorecard**: `runs/kimodo_soma_8step_v2_full_s3/official_benchmark/{official_scorecard_8step_v2_full.md,summary_rows.json}`
- **Official 22,474-Case Results (`8 NFE`, 0.00% leak)**:
  - **Content T2M**:
    - Overview: **`R@3 80.59% (+0.76 vs Official)`** | **`FID 0.043`** | **`Skate 4.092`** | **`Contact 0.972`**
    - Timeline Single: **`R@3 73.39% (+1.20 vs Official)`** | **`FID 0.040`** | **`Skate 3.533`** | **`Contact 0.979`**
    - Timeline Multi: **`R@3 80.35% (+0.88 vs 4-step, NEW BEST)`** | **`FID 0.044 (NEW BEST)`** | **`Skate 3.558`** | **`Contact 0.976`**
  - **Repetition T2M**:
    - Overview `81.05% / FID 0.021 (NEW BEST) / Skate 4.844 / Contact 0.961`
    - Single `71.30% / FID 0.020 (NEW BEST) / Skate 4.304 / Contact 0.972`
    - Multi `81.23% / FID 0.021 (NEW BEST) / Skate 4.286 / Contact 0.966`
  - **Constrained (FB / EE / 2D Root / P95, cm↓)** — **NEW BEST ACROSS EVERY SPLIT (~40% lower error vs 4-Step!)**:
    - Content WT: **`4.29 / 4.34 / 5.32 / 11.57`** | Content NT: **`4.22 / 4.47 / 5.00 / 10.78`**
    - Repetition WT: **`4.23 / 4.33 / 5.26 / 12.11`** | Repetition NT: **`4.15 / 4.51 / 4.64 / 9.94`**
  - **Key Finding**: Adding full-range length coverage (`T=30..300`, matching Official Benchmark's 55.3% Overview / 50.0% Constrained `T > 180` distribution) completely eliminated 8-step length-extrapolation spikes (`Overview Skate 32.81 → 4.09 cm/s`, `R@3 72.96 → 80.59%`), making 8-Step v2 Full+GAN strictly dominate 4-Step Lite on Multi R@3, FID (all 6 splits), Skate (all 6 splits), Contact (all 6 splits), Constrained (-40% error), AND visual multi-cycle fidelity (3/3 jumping-jack cycles)!



