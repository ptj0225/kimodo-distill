# kimodo-distill (`Kimodo-SOMA-RP-v1.2-Lite`)

Full-stack distillation codebase for **[`attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite`](https://huggingface.co/attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite)** — compressing NVIDIA's [`Kimodo-SOMA-RP-v1.2`](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) 77-joint 3D humanoid motion diffusion model from **100-step separated CFG (300 NFE) + 8B English-only LLM2Vec** down to **4-step `nocfg` (4 NFE) + bilingual English/Korean `Qwen3-Embedding-0.6B`** on a single 32 GB GPU, with **0.00% `test_content` benchmark leakage** and **0% ground-truth motion capture data**.

<p align="center">
  <img src="assets/creative_showcase_grid.png" alt="Kimodo-SOMA-RP-v1.2-Lite SOMA 3D Body Showcase Grid" width="100%"/>
</p>

| Korean Prompt (KO, 4 NFE) | Korean Prompt (KO, 4 NFE) | English Prompt (EN, 4 NFE) |
|:---:|:---:|:---:|
| ![Kick KO](assets/creative_1_kick_ko.gif) | ![Spin & Bow KO](assets/creative_4_spin_bow_ko.gif) | ![Sneak & Sprint EN](assets/creative_5_sneak_sprint_en.gif) |

| Korean Prompt (KO, 4 NFE) | Korean Prompt (KO, 4 NFE) | English Prompt (EN, 4 NFE) |
|:---:|:---:|:---:|
| ![Wave & Jump KO](assets/creative_2_wave_jump_ko.gif) | ![Squat & Stretch KO](assets/creative_3_squat_stretch_ko.gif) | ![Celebrate EN](assets/creative_6_celebrate_en.gif) |

---

## Key Highlights

- **75× Fewer NFE**: `300 NFE (100-step separated CFG)` → **`4 NFE (4-step nocfg)`**.
- **11.1× Smaller Text Encoder**: `LLM2Vec-Meta-Llama-3-8B` (15.2 GB VRAM) → **`Qwen3-Embedding-0.6B`** (1.37 GB VRAM) via exact 2048-d SOMA subspace projection + Moore-Penrose pseudoinverse (`W_pinv`, `4.39e-5` round-trip error).
- **Native Bilingual (English + Korean)**: Distilled on 137,135 leak-free EN+KO motion prompts (`SEED` + `HumanML3D` + `Motion-X++` prompts translated via `tencent/Hy-MT3-7B`). Korean-only input reaches **79.06% Overview R@3** on official `TMR-SOMA-RP-v1` (within `-0.77%p` of Official 100-step 8B **English** `79.83%`).
- **Real-Time & Lightweight**: **~55–71 ms** per 4s clip (`~2.27–2.35 GB` Peak VRAM), 100% pure `safetensors` (zero pickle), drop-in compatible with official [`nvidia/kimodo`](https://github.com/nv-tlabs/kimodo).
- **Zero Benchmark Leakage**: Strict audit removes all 3,383 prompts (`2.36%`) overlapping NVIDIA's `test_content` split (`0/917` overview, `0/917` timeline_single, `0/789` timeline_multi) before training all stages.

---

## Official 22,474-Case Benchmark Results

<p align="center">
  <img src="assets/benchmark_overview.png" alt="Official 22,474-Case Benchmark & Efficiency Summary" width="100%"/>
</p>

<p align="center">
  <img src="assets/distillation_stages.png" alt="3-Stage Distillation Ablation — Constrained Control & 3D Foot-Skate Polish" width="100%"/>
</p>

Evaluated using official [`Kimodo-Motion-Gen-Benchmark`](https://huggingface.co/datasets/nvidia/Kimodo-Motion-Gen-Benchmark), `TMR-SOMA-RP-v1`, `evaluate_folder.py`, and `parse_folder.py` (`post_processing=False` per official protocol).

### Text-Following (`content` & `repetition`)

| Split / Model | NFE | Text Enc | Overview R@3↑ | Overview FID↓ | Overview Skate↓ | Overview Contact↑ | Single R@3↑ | Single FID↓ | Single Skate↓ | Multi R@3↑ | Multi FID↓ | Multi Skate↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Content** GT | - | - | 89.20 | 0.000 | 1.849 | 1.000 | 86.37 | 0.000 | 1.789 | 88.21 | 0.000 | 1.711 |
| **Content** Official `Kimodo-SOMA-RP-v1.2` | 300 | Llama3-8B | 79.83 | **0.037** | **3.331** | **0.982** | 72.19 | **0.034** | **3.191** | **81.75** | **0.037** | **2.965** |
| **Content** **`Lite` (EN, 0% leak)** | **4** | **Qwen3-0.6B** | **80.59** | 0.043 | 4.377 | 0.969 | **75.25** | 0.040 | 4.126 | 79.47 | 0.046 | 3.703 |
| **Content** **`Lite` (KO\*, 0% leak)** | **4** | **Qwen3-0.6B** | **79.06** | 0.045 | 4.268 | 0.969 | **71.86** | 0.041 | 4.088 | 78.96 | 0.047 | 3.645 |
| **Repetition** Official `Kimodo-SOMA-RP-v1.2` | 300 | Llama3-8B | **85.97** | **0.010** | **3.945** | **0.975** | **74.33** | **0.013** | **3.696** | **86.96** | **0.012** | **3.517** |
| **Repetition** **`Lite` (EN, 0% leak)** | **4** | **Qwen3-0.6B** | 81.72 | 0.025 | 5.112 | 0.959 | 72.02 | 0.021 | 4.484 | 82.57 | 0.023 | 4.536 |

*\*KO benchmark translates the 2,547 unique English prompts in `content/text2motion` (2,623 cases) to Korean via `tencent/Hy-MT3-7B`, runs inference with Korean-only input, and scores against original English GT captions & motions via official `TMR-SOMA-RP-v1`.*

### Constrained Generation (Full-Body / End-Effector / 2D Root, in cm↓)

| Split / Model | With-Text FB / EE / 2D Root / P95 | No-Text FB / EE / 2D Root / P95 |
|---|---|---|
| **Content** Official `Kimodo-SOMA-RP-v1.2` (300 NFE) | **2.97 / 3.22 / 4.66 / 7.76** | **2.99 / 3.15 / 4.50 / 7.55** |
| **Content** **`Lite` (4 NFE)** | 7.18 / 6.22 / 7.57 / 13.58 | 6.77 / 6.93 / 7.94 / 14.93 |
| **Repetition** Official `Kimodo-SOMA-RP-v1.2` (300 NFE) | **2.95 / 3.26 / 4.42 / 8.15** | **2.90 / 3.14 / 4.10 / 7.34** |
| **Repetition** **`Lite` (4 NFE)** | 6.07 / 5.52 / 6.78 / 11.65 | 4.55 / 4.62 / 5.16 / 10.10 |

---

## Quickstart (Inference)

```bash
pip install git+https://github.com/nv-tlabs/kimodo.git
pip install -r requirements.txt
```

```python
from kimodo_lite import load_kimodo_lite

model = load_kimodo_lite("attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite", device="cuda")

# Native Korean or English — 4 steps, ~55-71 ms, ~2.3 GB VRAM
out = model(
    ["앞으로 성큼 걸어가더니 오른발로 힘차게 발차기를 하고 제자리로 돌아온다."],
    [150],  # 5.0s @ 30fps
    num_denoising_steps=4,
    cfg_type="nocfg",
    post_processing=True,
    return_numpy=True,
)
print(out["posed_joints"].shape)  # (1, 150, 77, 3)
```

---

## Repository Structure

```text
├── kimodo_lite.py                         # Drop-in pure-safetensors loader (FP32 & BF16 modes)
├── env.sh                                 # Portable environment variables template
├── run_clean_full_pipeline.sh             # Full zero-leakage training + official benchmark runner
├── EXPERIMENT_LOG.md                      # Detailed experiment history & ablations
└── distill/
    ├── student_model.py                   # Qwen3-0.6B -> 2048-d SOMA subspace + W_pinv encoder
    ├── diffusion_metrics.py               # 4-step / 49-step DDIM + FK / Foot-Skate / Jerk / Vel
    ├── download_motion_texts.py           # 1. Download SEED + HumanML3D + Motion-X++ prompt sets
    ├── parse_motion_prompts.py            # 2. Deduplicate 143,317 unique EN prompts
    ├── translate_ko_vllm.py               # 3. Offline EN->KO translation (tencent/Hy-MT3-7B)
    ├── extract_teacher.py                 # 4. Exact zero-pad LLM2Vec-8B -> 2048-d SOMA projection
    ├── build_clean_split_mask.py          # 5. 0.00% test_content leakage audit & split mask
    ├── train_student.py                   # 6. Phase 1: Bilingual text encoder distillation
    ├── build_clean_emb_cache.py           # 7. Cache 137k clean EN+KO student embeddings
    ├── generate_teacher_trajectories.py   # 8. Generate 25k exact 49-step CFG teacher ODE trajectories
    ├── train_diffusion_student.py         # 9. Phase 2 Stage 1: 4-step Rollout-Corrected Secant + PCM-4
    ├── train_diffusion_dmd2.py            # 10. Phase 2 Stage 2: Official DMD2 Backward Simulation
    ├── train_diffusion_stage3_polish.py   # 11. Phase 2 Stage 3: Constrained + 3D Foot-Skate Polish
    ├── export_hf_release.py               # 12. Export pure-safetensors Hugging Face release folder
    ├── run_official_benchmark_gen.py      # Official 22,474-case EN & 2,623-case KO generation
    ├── run_official_benchmark_embed.py    # Official TMR-SOMA-RP-v1 embedding script
    ├── translate_benchmark_ko.py          # Translate official content/text2motion prompts to KO
    └── render_motions.py                  # 3D skeleton GIF & keyframe contact-sheet renderer
```

---

## Reproducing Distillation from Scratch

All experiments were run on a single **AMD Radeon AI PRO R9700 (32 GB VRAM, ROCm)** (works identically on any 24–32 GB+ NVIDIA CUDA GPU).

```bash
# 1. Setup environment
source env.sh

# 2. Prepare prompt corpus (EN + KO) and exact 2048-d teacher targets
python distill/download_motion_texts.py
python distill/parse_motion_prompts.py
python distill/translate_ko_vllm.py        # uses vLLM + tencent/Hy-MT3-7B
python distill/extract_teacher.py

# 3. Audit & create 0.00% test_content leakage split mask
python distill/build_clean_split_mask.py --testsuite_root benchmark_data/testsuite_built

# 4. Generate 25k exact 49-step CFG teacher ODE trajectories
python distill/generate_teacher_trajectories.py

# 5. Run full clean distillation (Phase 1 -> Stage 1 PCM-4 -> Stage 2 DMD2 -> Stage 3 Polish -> Eval)
bash run_clean_full_pipeline.sh

# 6. Export pure-safetensors Hugging Face release package
python distill/export_hf_release.py \
    --denoiser_ckpt runs/kimodo_soma_4step_clean_s3/denoiser_4step_stage3_ema.pt \
    --text_encoder_dir runs/qwen3_06b_soma_enko_clean \
    --output_dir release/Kimodo-SOMA-RP-v1.2-Lite
```

---

## License & Attribution

- **Source Code (this repository)**: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).
- **Released Model Weights** ([`attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite`](https://huggingface.co/attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite)): Distributed under the **NVIDIA Open Model License Agreement** (*"Licensed by NVIDIA Corporation under the NVIDIA Open Model License"*), distilled from `nvidia/Kimodo-SOMA-RP-v1.2` and `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0).
