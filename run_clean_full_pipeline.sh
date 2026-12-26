#!/usr/bin/env bash
# End-to-end Zero-Leakage Distillation & Official Benchmark Pipeline
# Assumes data preparation steps (01-05) and 25k teacher trajectories have already been generated.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

PROJ="$PROJECT_ROOT"
MASK="${MASK:-$DATA_DIR/processed/clean_split_mask.npz}"
ENC_DIR="${ENC_DIR:-$RUNS_DIR/qwen3_06b_soma_enko_clean}"
CACHE_137K="${CACHE_137K:-$DATA_DIR/diffusion_teacher/student_emb_cache_clean137k.npz}"
CACHE_25K="${CACHE_25K:-$DATA_DIR/diffusion_teacher/student_emb_cache_clean25k.npz}"
SUITE="${SUITE:-$PROJ/benchmark_data/testsuite_built}"
EVAL_OUT="${EVAL_OUT:-$PROJ/benchmark_data/eval_lite_clean_final}"

echo "================================================================"
echo "CLEAN PIPELINE (0.00% test_content leakage) — START $(date)"
echo "================================================================"

echo ">>> [1/6] Phase 1: Bilingual Qwen3-0.6B EN/KO Text Encoder Distillation (4 epochs)..."
python -u "$PROJ/distill/train_student.py" \
    --run_name qwen3_06b_soma_enko_clean \
    --epochs 4 \
    --split_mask_npz "$MASK"

echo ">>> [2/6] Building length-sorted clean 137k EN+KO embedding cache..."
python -u "$PROJ/distill/build_clean_emb_cache.py" \
    --student_enc_dir "$ENC_DIR" \
    --split_mask_npz "$MASK" \
    --out_npz "$CACHE_137K"

echo ">>> [3/6] Phase 2 Stage 1: 4-Step Rollout-Corrected Secant + PCM-4 (4,500 steps)..."
python -u "$PROJ/distill/train_diffusion_student.py" \
    --run_name kimodo_soma_4step_clean_s1 \
    --steps 4500 \
    --val_every 500 \
    --student_enc_dir "$ENC_DIR" \
    --emb_cache_25k "$CACHE_25K" \
    --split_mask_npz "$MASK"

echo ">>> [4/6] Phase 2 Stage 2: Official DMD2 Backward Simulation (1,600 gen steps)..."
python -u "$PROJ/distill/train_diffusion_dmd2.py" \
    --run_name kimodo_soma_4step_clean_dmd2 \
    --init_ckpt "$RUNS_DIR/kimodo_soma_4step_clean_s1/denoiser_4step_ema.pt" \
    --gen_steps 1600 \
    --critic_steps 5 \
    --warmup_critic_steps 200 \
    --base_bs 24 \
    --anchor_bs 16 \
    --lr_gen 2e-6 \
    --lr_fake 3e-5 \
    --dmd_weight 5.0 \
    --anchor_weight 0.15 \
    --val_every 200 \
    --snap_every 400 \
    --student_enc_dir "$ENC_DIR" \
    --emb_cache_140k "$CACHE_137K" \
    --emb_cache_25k "$CACHE_25K" \
    --split_mask_npz "$MASK"

echo ">>> [5/6] Phase 2 Stage 3: Constrained + 3D Foot-Skate Polish (3,000 steps)..."
python -u "$PROJ/distill/train_diffusion_stage3_polish.py" \
    --run_name kimodo_soma_4step_clean_s3 \
    --init_ckpt "$RUNS_DIR/kimodo_soma_4step_clean_dmd2/denoiser_4step_dmd2_ema.pt" \
    --steps 3000 \
    --base_bs 20 \
    --lr 8e-6 \
    --val_every 300 \
    --student_enc_dir "$ENC_DIR" \
    --emb_cache_140k "$CACHE_137K" \
    --emb_cache_25k "$CACHE_25K" \
    --split_mask_npz "$MASK"

if [ -d "$SUITE" ]; then
    echo ">>> [6/6] Official 22,474-Case Zero-Leakage Kimodo Benchmark..."
    rm -rf "$EVAL_OUT"
    python -u "$PROJ/distill/run_official_benchmark_gen.py" \
        --benchmark "$SUITE" \
        --output "$EVAL_OUT" \
        --denoiser_ckpt "$RUNS_DIR/kimodo_soma_4step_clean_s3/denoiser_4step_stage3_ema.pt" \
        --text_encoder_dir "$ENC_DIR" \
        --diffusion_steps 4 \
        --batch_size 32 \
        --num_workers 4

    python -u "$PROJ/distill/run_official_benchmark_embed.py" \
        "$EVAL_OUT" \
        --gt_cache_root "$SUITE" \
        --model tmr-soma-rp

    python -u "$PROJ/kimodo/benchmark/evaluate_folder.py" "$EVAL_OUT"
    python -u "$PROJ/kimodo/benchmark/parse_folder.py" "$EVAL_OUT" --format md | tee "$EVAL_OUT/official_scorecard.md"
fi

echo "================================================================"
echo "CLEAN PIPELINE COMPLETE — $(date)"
echo "================================================================"
