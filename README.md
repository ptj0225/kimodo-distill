# kimodo-distill (`Kimodo-SOMA-RP-v1.2-Lite-KO`)

Full-stack distillation & evaluation codebase for **[`attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO`](https://huggingface.co/attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO)** — compressing NVIDIA's [`Kimodo-SOMA-RP-v1.2`](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) from **300 NFE + 8B English-only LLM2Vec** down to **8 NFE (`nocfg`) + bilingual EN/KO `Qwen3-Embedding-0.6B`** on a single 32 GB GPU with **0.00% `test_content` leakage**.

| | Official `Kimodo-SOMA-RP-v1.2` | **`Kimodo-SOMA-RP-v1.2-Lite-KO`** |
|---|---|---|
| **Sampling** | 100 steps · separated CFG (`300 NFE`) | **8 steps · `nocfg` (`8 NFE`, 37.5× fewer)** |
| **Text Encoder** | `LLM2Vec-Llama-3-8B` (`15.2 GB`, EN only) | **`Qwen3-Embedding-0.6B` (`1.37 GB`, EN + KO)** |
| **Latency (4s clip)** | ~3,280 ms | **~88–107 ms** (BF16) / **~120 ms** (FP32) |
| **Peak VRAM** | ~17.2 GB | **~2.27–2.52 GB** |

---

## Side-by-Side Demo (Official 300 NFE vs. Lite 8 NFE)

Rendered on the official 77-joint **SOMA 3D body mesh** with identical prompts and seeds.

![English Side-by-Side: Sneak and Sprint](assets/compare_2_sprint_en.gif)

![Korean Side-by-Side: Front Kick](assets/compare_3_kick_ko.gif)

<details>
<summary><b>More Side-by-Side Comparisons (4 more EN & KO GIFs)</b></summary>

![English Side-by-Side: Jumping Jacks](assets/compare_1_jumping_jacks_en.gif)

![Korean Side-by-Side: Wave Both Hands](assets/compare_4_wave_ko.gif)

![Korean Side-by-Side: Deep Squat](assets/compare_5_squat_ko.gif)

![Korean Side-by-Side: Boxing Punches](assets/compare_6_punch_ko.gif)

</details>

---

## Quickstart (Inference)

```bash
pip install git+https://github.com/nv-tlabs/kimodo.git
pip install -r requirements.txt
```

```python
from kimodo_lite import load_kimodo_lite

model = load_kimodo_lite("attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO", device="cuda")

out = model(
    ["사람이 한 발을 앞으로 내딛고 오른발로 힘차게 발차기를 한다."],
    [90],   # 3.0s @ 30fps
    num_denoising_steps=8,
    cfg_type="nocfg",
    post_processing=True,
    return_numpy=True,
)
print(out["posed_joints"].shape)  # (1, 90, 77, 3)
```

### Interactive 3D Web Demo (Viser UI)

Launch NVIDIA Kimodo's official interactive 3D SOMA web demo powered by `Kimodo-SOMA-RP-v1.2-Lite-KO` (~88 ms per generation, English + Korean prompts, full interactive timeline & 3D constraints, ~2.5 GB VRAM):

```bash
pip install "kimodo[demo] @ git+https://github.com/nv-tlabs/kimodo.git"
pip install -r requirements.txt

python demo_lite.py --port 7860
# Open http://localhost:7860 in your browser
```

---

## Benchmark Summary (Official 22,474 Cases · 0.00% Leakage)

![Official Benchmark & Efficiency Summary](assets/benchmark_overview.png)

| Metric (Official Content Split) | Official `Kimodo-SOMA-RP-v1.2` (300 NFE, 8B) | **`Kimodo-SOMA-RP-v1.2-Lite-KO` (8 NFE, 0.6B)** |
|---|---:|---:|
| **Text-Following Accuracy** (Overview R@3 ↑) | 79.8% | **80.6%** |
| **Single-Action Accuracy** (Single R@3 ↑) | 72.2% | **73.4%** |
| **Multi-Action Accuracy** (Multi R@3 ↑) | **81.8%** | 80.4% |
| **Motion Realism** (FID ↓) | **0.037** | 0.043 |
| **Foot Grounding** (Contact ↑ / Skate ↓) | **98.2%** / **3.33 cm/s** | 97.2% / 4.09 cm/s |
| **Spatial Constraints** (With-Text FB / EE / Root ↓) | **2.97 / 3.22 / 4.66 cm** | **4.29 / 4.34 / 5.32 cm** |
| **Generation Speed** (4s clip ↓) | ~3,280 ms | **~88–107 ms** (BF16) / **~120 ms** (FP32) |
| **Peak VRAM** ↓ | ~17.2 GB | **~2.27–2.52 GB** |

<details>
<summary><b>Detailed Results (Spatial Constraints & Distillation Ablations)</b></summary>

![Distillation Polish Impact](assets/distillation_stages.png)

| Split / Model | With-Text (FB / EE / Root / P95, cm↓) | No-Text (FB / EE / Root / P95, cm↓) |
|---|---|---|
| **Content** Official (300 NFE) | **2.97 / 3.22 / 4.66 / 7.76** | **2.99 / 3.15 / 4.50 / 7.55** |
| **Content** **`Lite` (8 NFE)** | **4.29 / 4.34 / 5.32 / 11.57** | **4.22 / 4.47 / 5.00 / 10.78** |
| **Repetition** Official (300 NFE) | **2.95 / 3.26 / 4.42 / 8.15** | **2.90 / 3.14 / 4.10 / 7.34** |
| **Repetition** **`Lite` (8 NFE)** | **4.23 / 4.33 / 5.26 / 12.11** | **4.15 / 4.51 / 4.64 / 9.94** |

See [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) for full stage-by-stage logs (including 4-step vs 8-step v1 vs 8-step v2 Full-Range+GAN ablations).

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

# 2. Zero-leakage 0.00% test_content split mask & Phase 1 Bilingual Text Encoder
python distill/build_clean_split_mask.py --testsuite_root benchmark_data/testsuite_built
python distill/train_student.py --split_mask_npz data/processed/clean_split_mask.npz

# 3. Full-Range (T=30..300) 8-Step v2 + Temporal Motion GAN-DMD2 + Stage 3 Polish + 22,474-Case Eval
python distill/generate_teacher_trajectories_8step.py
bash run_clean_8step_v2_fullrange.sh

# 4. Export pure-safetensors Hugging Face release & SOMA visuals
python distill/export_hf_release.py \
    --denoiser_ckpt runs/kimodo_soma_8step_v2_full_s3/denoiser_8step_stage3_ema.pt \
    --text_encoder_dir runs/qwen3_06b_soma_enko_clean \
    --denoising_steps 8 \
    --output_dir release/Kimodo-SOMA-RP-v1.2-Lite-KO
```

<details>
<summary><b>Repository File Map</b></summary>

```text
├── kimodo_lite.py                             # Pure-safetensors drop-in loader (FP32 & BF16)
├── demo_lite.py                               # 1-command interactive 3D SOMA Viser web demo launcher
├── env.sh / run_clean_8step_v2_fullrange.sh   # Portable env & full-range 8-step v2 runner
├── run_clean_full_pipeline.sh                 # Legacy 4-step clean distillation pipeline
├── EXPERIMENT_LOG.md                          # Complete milestone & ablation history
└── distill/
    ├── student_model.py                       # Qwen3-0.6B -> 2048-d SOMA subspace + W_pinv
    ├── diffusion_metrics.py                   # DDIM sampler + FK / Skate / Jerk metrics
    ├── download_motion_texts.py               # SEED + HumanML3D + Motion-X++ prompt downloader
    ├── parse_motion_prompts.py                # 143k prompt deduplication
    ├── translate_ko_vllm.py                   # Offline EN->KO translation (Hy-MT3-7B)
    ├── extract_teacher.py                     # Zero-padding LLM2Vec-8B -> 2048-d projection
    ├── build_clean_split_mask.py              # 0.00% test_content leakage audit & split mask
    ├── train_student.py                       # Phase 1: Bilingual text encoder distillation
    ├── build_clean_emb_cache.py               # 137k clean EN+KO embedding cache builder
    ├── generate_teacher_trajectories_8step.py # 20k exact 50->8 CFG teacher ODE trajectories (T=60..180)
    ├── extend_teacher_trajectories_8step.py   # +5k full-range trajectories (T=30, 240, 300)
    ├── train_diffusion_student_8step.py       # Stage 1: Fresh 8-step Secant + Vel/Acc + PCM-8
    ├── train_diffusion_dmd2_gan.py            # Stage 2: 8-step DMD2 + Multi-Scale Temporal Motion GAN
    ├── train_diffusion_stage3_polish.py       # Stage 3: Full-Range Constrained + 3D Foot-Skate Polish
    ├── export_hf_release.py                   # Pure-safetensors Hugging Face exporter
    ├── run_official_benchmark_gen.py          # Official 22,474-case EN & 2,623-case KO eval gen
    ├── run_official_benchmark_embed.py        # Official TMR-SOMA-RP-v1 embedding script
    ├── translate_benchmark_ko.py              # Official content/text2motion KO translator
    ├── render_soma_showcase.py                # Official SOMA 3D mesh ModernGL renderer
    ├── render_soma_side_by_side.py            # Official vs Lite side-by-side SOMA 3D comparison GIFs
    └── plot_benchmarks.py                     # Publication benchmark & ablation chart generator
```

</details>

---

## License

- **Code**: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).
- **Model Weights** ([`attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO`](https://huggingface.co/attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO)): **NVIDIA Open Model License Agreement** (*"Licensed by NVIDIA Corporation under the NVIDIA Open Model License"*).
