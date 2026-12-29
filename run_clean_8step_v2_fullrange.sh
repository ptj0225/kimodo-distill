#!/usr/bin/env bash
# Full-Range (T = 14..300) 8-Step v2 + Temporal Motion GAN-DMD2 Pipeline (0.00% test_content leakage)
# Fixes T > 180 length extrapolation across Overview (55.3% >180), Multi (33.5% >180), and Constrained (50% >180).
set -euo pipefail

source "$(cd "$(dirname "$0")" && pwd)/env.sh"
export PYTHONPATH="${PROJECT_ROOT:-$(pwd)}/distill"

PROJ="$(cd "$(dirname "$0")" && pwd)"
MASK="$PROJ/data/processed/clean_split_mask.npz"
ENC_DIR="$PROJ/runs/qwen3_06b_soma_enko_clean"
TRAJ_8="$PROJ/data/diffusion_teacher_8step"
CACHE_137K="$PROJ/data/diffusion_teacher/student_emb_cache_clean137k.npz"
CACHE_25K="$TRAJ_8/student_emb_cache_clean25k.npz"
SUITE="$PROJ/benchmark_data/testsuite_built"
EVAL_OUT="$PROJ/benchmark_data/eval_lite_8step_v2_full"

echo "================================================================"
echo "8-STEP V2 FULL-RANGE (T=14..300) + GAN-DMD2 — START $(date)"
echo "================================================================"

echo ">>> [1/5] Stage 0b: Extending clean 50->8 pool with T=30 (1.5k), T=240 (2k), T=300 (1.5k)..."
python -u "$PROJ/distill/extend_teacher_trajectories_8step.py" \
    --cfg_weight 2.0 \
    --seed 2026089 \
    --out_dir "$TRAJ_8" \
    --student_enc_dir "$ENC_DIR"

echo ">>> [2/5] Stage 1b: Full-Range Length Extension Resume (2,000 steps from Stage 1 EMA)..."
python -u "$PROJ/distill/train_diffusion_student_8step.py" \
    --run_name kimodo_soma_8step_v2_full_s1 \
    --init_ckpt "$PROJ/runs/kimodo_soma_8step_v2_s1/denoiser_8step_ema.pt" \
    --boost_extreme_lengths \
    --steps 2000 \
    --base_bs 24 \
    --lr 1.5e-5 \
    --warmup_steps 150 \
    --val_every 400 \
    --traj_dir "$TRAJ_8" \
    --student_enc_dir "$ENC_DIR" \
    --emb_cache_20k "$CACHE_25K" \
    --split_mask_npz "$MASK"

echo ">>> [3/5] Stage 2b: Full-Range 8-Step DMD2 + Multi-Scale Temporal Motion GAN (800 gen steps)..."
python -u "$PROJ/distill/train_diffusion_dmd2_gan.py" \
    --run_name kimodo_soma_8step_v2_full_dmd2gan \
    --init_ckpt "$PROJ/runs/kimodo_soma_8step_v2_full_s1/denoiser_8step_ema.pt" \
    --full_range_lengths \
    --gen_steps 800 \
    --critic_steps 4 \
    --warmup_critic_steps 150 \
    --base_bs 18 \
    --anchor_bs 14 \
    --lr_gen 1.2e-6 \
    --lr_fake 3e-5 \
    --lr_disc 5e-5 \
    --dmd_weight 3.5 \
    --gan_weight 0.035 \
    --gan_start_step 120 \
    --anchor_weight 0.25 \
    --val_every 200 \
    --snap_every 400 \
    --traj_dir "$TRAJ_8" \
    --student_enc_dir "$ENC_DIR" \
    --emb_cache_140k "$CACHE_137K" \
    --emb_cache_20k "$CACHE_25K" \
    --split_mask_npz "$MASK"

echo ">>> [4/5] Stage 3b: Full-Range Light Constrained + 3D Foot-Skate Polish (600 steps)..."
python -u "$PROJ/distill/train_diffusion_stage3_polish.py" \
    --run_name kimodo_soma_8step_v2_full_s3 \
    --num_steps 8 \
    --full_range_lengths \
    --init_ckpt "$PROJ/runs/kimodo_soma_8step_v2_full_dmd2gan/denoiser_8step_dmd2gan_ema.pt" \
    --steps 600 \
    --base_bs 14 \
    --lr 5e-6 \
    --val_every 200 \
    --traj_dir "$TRAJ_8" \
    --student_enc_dir "$ENC_DIR" \
    --emb_cache_140k "$CACHE_137K" \
    --emb_cache_25k "$CACHE_25K" \
    --split_mask_npz "$MASK"

echo ">>> [5/5] Official 22,474-Case Zero-Leakage Benchmark (8 NFE)..."
rm -rf "$EVAL_OUT"
python -u "$PROJ/distill/run_official_benchmark_gen.py" \
    --benchmark "$SUITE" \
    --output "$EVAL_OUT" \
    --denoiser_ckpt "$PROJ/runs/kimodo_soma_8step_v2_full_s3/denoiser_8step_stage3_ema.pt" \
    --text_encoder_dir "$ENC_DIR" \
    --diffusion_steps 8 \
    --batch_size 32 \
    --num_workers 4

python -u "$PROJ/distill/run_official_benchmark_embed.py" \
    "$EVAL_OUT" \
    --gt_cache_root "$SUITE" \
    --model tmr-soma-rp

python -u "$PROJ/kimodo/benchmark/evaluate_folder.py" "$EVAL_OUT"
python -u "$PROJ/kimodo/benchmark/parse_folder.py" "$EVAL_OUT" --format md | tee "$EVAL_OUT/official_scorecard_8step_v2_full.md"

mkdir -p "$PROJ/runs/kimodo_soma_8step_v2_full_s3/official_benchmark"
cp "$EVAL_OUT/official_scorecard_8step_v2_full.md" "$EVAL_OUT/summary_rows.json" "$PROJ/runs/kimodo_soma_8step_v2_full_s3/official_benchmark/"
rm -rf "$EVAL_OUT"

echo "================================================================"
echo "8-STEP V2 FULL-RANGE PIPELINE COMPLETE — $(date)"
echo "================================================================"
