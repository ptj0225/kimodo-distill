# kimodo-distill (`Kimodo-SOMA-RP-v1.2-Lite`)

Full-stack distillation & evaluation codebase for **[`attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite`](https://huggingface.co/attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite)** — compressing NVIDIA's [`Kimodo-SOMA-RP-v1.2`](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) from **300 NFE + 8B English-only LLM2Vec** down to **4 NFE (`nocfg`) + bilingual EN/KO `Qwen3-Embedding-0.6B`** on a single 32 GB GPU with **0.00% `test_content` leakage**.

| | Official `Kimodo-SOMA-RP-v1.2` | **`Kimodo-SOMA-RP-v1.2-Lite`** |
|---|---|---|
| **Sampling** | 100 steps · separated CFG (`300 NFE`) | **4 steps · `nocfg` (`4 NFE`, 75× fewer)** |
| **Text Encoder** | `LLM2Vec-Llama-3-8B` (`15.2 GB`, EN only) | **`Qwen3-Embedding-0.6B` (`1.37 GB`, EN + KO)** |
| **Latency (4s clip)** | ~3,280 ms | **~55 ms** (BF16) / **~70 ms** (FP32) |
| **Peak VRAM** | ~17.2 GB | **~2.27 GB** (BF16) / **~2.35 GB** (FP32) |

---

## Demo (Official SOMA 3D Mesh · 4 NFE · Unseen EN & KO Prompts)

| Korean (KO) | Korean (KO) | English (EN) |
|:---:|:---:|:---:|
| ![Kick KO](assets/creative_1_kick_ko.gif) | ![Wave KO](assets/creative_2_wave_ko.gif) | ![Jumping Jacks EN](assets/creative_3_jumping_jacks_en.gif) |
| *"사람이 한 발을 앞으로 내딛고 오른발로 힘차게 발차기를 한다."* | *"사람이 양팔을 높이 들어 반갑게 손을 흔든다."* | *"A person does jumping jacks energetically."* |

<details>
<summary><b>More Demos (3 more GIFs + 6-prompt SOMA keyframe grid)</b></summary>

| Korean (KO) | Korean (KO) | English (EN) |
|:---:|:---:|:---:|
| ![Squat KO](assets/creative_4_squat_ko.gif) | ![Punch KO](assets/creative_5_punch_ko.gif) | ![Sprint EN](assets/creative_6_sprint_en.gif) |
| *"사람이 제자리에서 무릎을 굽혀 깊게 스쿼트를 한다."* | *"사람이 복싱 자세로 양 주먹을 번갈아 앞으로 힘차게 펀치한다."* | *"A person sneaks forward on tiptoes and then sprints away quickly."* |

![6 Creative Prompts Keyframe Grid](assets/creative_showcase_grid.png)

</details>

---

## Quickstart (Inference)

```bash
pip install git+https://github.com/nv-tlabs/kimodo.git
pip install -r requirements.txt
```

```python
from kimodo_lite import load_kimodo_lite

model = load_kimodo_lite("attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite", device="cuda")

out = model(
    ["사람이 한 발을 앞으로 내딛고 오른발로 힘차게 발차기를 한다."],
    [90],   # 3.0s @ 30fps
    num_denoising_steps=4,
    cfg_type="nocfg",
    post_processing=True,
    return_numpy=True,
)
print(out["posed_joints"].shape)  # (1, 150, 77, 3)
```

---

## Benchmark Summary (Official 22,474 Cases · 0.00% Leakage)

![Official Benchmark & Efficiency Summary](assets/benchmark_overview.png)

| Metric (Official Content Split) | Official `Kimodo-SOMA-RP-v1.2` (300 NFE, 8B) | **`Kimodo-SOMA-RP-v1.2-Lite` (4 NFE, 0.6B)** |
|---|---:|---:|
| **Text-Following Accuracy** (Overview R@3 ↑) | 79.8% | **80.6%** |
| **Single-Action Accuracy** (Single R@3 ↑) | 72.2% | **75.3%** |
| **Multi-Action Accuracy** (Multi R@3 ↑) | **81.8%** | 79.5% |
| **Motion Realism** (FID ↓) | **0.037** | 0.043 |
| **Foot Grounding** (Contact ↑ / Skate ↓) | **98.2%** / **3.33 cm/s** | 96.9% / 4.38 cm/s |
| **Generation Speed** (4s clip ↓) | ~3,280 ms | **~55 ms** (BF16) / **~70 ms** (FP32) |
| **Peak VRAM** ↓ | ~17.2 GB | **~2.27 GB** (BF16) / **~2.35 GB** (FP32) |

<details>
<summary><b>Detailed Results (Spatial Constraints & Distillation Ablations)</b></summary>

![Distillation Polish Impact](assets/distillation_stages.png)

| Split / Model | With-Text (FB / EE / Root / P95, cm↓) | No-Text (FB / EE / Root / P95, cm↓) |
|---|---|---|
| **Content** Official (300 NFE) | **2.97 / 3.22 / 4.66 / 7.76** | **2.99 / 3.15 / 4.50 / 7.55** |
| **Content** **`Lite` (4 NFE)** | 7.18 / 6.22 / 7.57 / 13.58 | 6.77 / 6.93 / 7.94 / 14.93 |
| **Repetition** Official (300 NFE) | **2.95 / 3.26 / 4.42 / 8.15** | **2.90 / 3.14 / 4.10 / 7.34** |
| **Repetition** **`Lite` (4 NFE)** | 6.07 / 5.52 / 6.78 / 11.65 | 4.55 / 4.62 / 5.16 / 10.10 |

See [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) for full stage-by-stage logs and repetition metrics.

</details>

---

## Reproducing Training

```bash
source env.sh

# 1. Prompt corpus (EN + KO) & exact 2048-d teacher targets
python distill/download_motion_texts.py
python distill/parse_motion_prompts.py
python distill/translate_ko_vllm.py
python distill/extract_teacher.py

# 2. Zero-leakage 0.00% test_content split mask & 25k teacher ODE trajectories
python distill/build_clean_split_mask.py --testsuite_root benchmark_data/testsuite_built
python distill/generate_teacher_trajectories.py

# 3. Full clean distillation (Phase 1 Text -> Stage 1 PCM-4 -> Stage 2 DMD2 -> Stage 3 Polish -> Eval)
bash run_clean_full_pipeline.sh

# 4. Export pure-safetensors Hugging Face release & SOMA visuals
python distill/export_hf_release.py \
    --denoiser_ckpt runs/kimodo_soma_4step_clean_s3/denoiser_4step_stage3_ema.pt \
    --text_encoder_dir runs/qwen3_06b_soma_enko_clean \
    --output_dir release/Kimodo-SOMA-RP-v1.2-Lite
```

<details>
<summary><b>Repository File Map</b></summary>

```text
├── kimodo_lite.py                         # Pure-safetensors drop-in loader (FP32 & BF16)
├── env.sh / run_clean_full_pipeline.sh    # Portable env & end-to-end pipeline runner
├── EXPERIMENT_LOG.md                      # Complete milestone & ablation history
└── distill/
    ├── student_model.py                   # Qwen3-0.6B -> 2048-d SOMA subspace + W_pinv
    ├── diffusion_metrics.py               # 4-step / 49-step DDIM + FK / Skate / Jerk metrics
    ├── download_motion_texts.py           # SEED + HumanML3D + Motion-X++ prompt downloader
    ├── parse_motion_prompts.py            # 143k prompt deduplication
    ├── translate_ko_vllm.py               # Offline EN->KO translation (Hy-MT3-7B)
    ├── extract_teacher.py                 # Zero-padding LLM2Vec-8B -> 2048-d projection
    ├── build_clean_split_mask.py          # 0.00% test_content leakage audit & split mask
    ├── train_student.py                   # Phase 1: Bilingual text encoder distillation
    ├── build_clean_emb_cache.py           # 137k clean EN+KO embedding cache builder
    ├── generate_teacher_trajectories.py   # 25k exact 49-step CFG teacher ODE trajectories
    ├── train_diffusion_student.py         # Stage 1: 4-step Rollout-Corrected Secant + PCM-4
    ├── train_diffusion_dmd2.py            # Stage 2: Official DMD2 Backward Simulation
    ├── train_diffusion_stage3_polish.py   # Stage 3: Constrained + 3D Foot-Skate Polish
    ├── export_hf_release.py               # Pure-safetensors Hugging Face exporter
    ├── run_official_benchmark_gen.py      # Official 22,474-case EN & 2,623-case KO eval gen
    ├── run_official_benchmark_embed.py    # Official TMR-SOMA-RP-v1 embedding script
    ├── translate_benchmark_ko.py          # Official content/text2motion KO translator
    ├── render_soma_showcase.py            # Official SOMA 3D mesh ModernGL renderer
    └── plot_benchmarks.py                 # Publication benchmark & ablation chart generator
```

</details>

---

## License

- **Code**: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).
- **Model Weights** ([`attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite`](https://huggingface.co/attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite)): **NVIDIA Open Model License Agreement** (*"Licensed by NVIDIA Corporation under the NVIDIA Open Model License"*).
