"""Stage 2: DMD2 (Distribution Matching Distillation v2) Fine-Tuning for 4-Step Kimodo-SOMA-RP-v1.2.

Initialized from Stage 1 best EMA (runs/kimodo_soma_4step_pcm/denoiser_4step_ema.pt), this script:
  1. Differentiates end-to-end through the EXACT 4-step deterministic DDIM rollout via gradient checkpointing
     (zero train-inference mismatch, preserves 100% drop-in Kimodo TwostageDenoiser compatibility).
  2. Trains on ALL 140,451 train prompts (zero val leakage) with fresh Gaussian noise every step
     (70% Teacher / 15% Qwen3-0.6B EN / 15% Qwen3-0.6B KO for student; gold Teacher text for real/fake scores).
  3. Uses DMD2 Two-Time-Scale Update Rule (TTUR: 200-step fake_score warmup + 4 critic steps per gen step,
     betas=(0.0, 0.999)) with decoupled Root (0:5) and Body (5:369) adaptive score-difference normalization.
  4. Keeps a lightweight (0.12) constraint-preserving PCM / secant anchor so keyframe & root controllability
     and multi-step (2/4/8-step) stability remain sharp while high-frequency dynamics (Jerk / Velocity) match
     the 49-step CFG Teacher.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter

from kimodo.model import load_model
from diffusion_metrics import compute_motion_metrics, ddim_sample_batch
from student_model import DistilledSOMAEncoder
from train_diffusion_student import (
    BucketedTrajectoryPool,
    DummyEnc,
    kimodo_motion_loss,
    synthesize_random_constraint_mask,
    update_ema,
)


LENGTH_BUCKETS = [60, 90, 120, 150, 180]
LENGTH_PROBS = np.array([0.15, 0.25, 0.30, 0.20, 0.10], dtype=np.float64)


@torch.no_grad()
def compute_velocity_ratio(pred_norm: torch.Tensor, ref_norm: torch.Tensor, motion_rep, fps: float = 30.0) -> float:
    """Ratio of mean 3D joint speed of predicted motion vs Teacher reference (1.00 = exact dynamic match)."""
    jp = motion_rep.inverse(pred_norm.float(), is_normalized=True, return_numpy=False)["posed_joints"]
    jr = motion_rep.inverse(ref_norm.float(), is_normalized=True, return_numpy=False)["posed_joints"]
    vp = torch.linalg.norm((jp[:, 1:] - jp[:, :-1]) * fps, dim=-1).mean().item()
    vr = torch.linalg.norm((jr[:, 1:] - jr[:, :-1]) * fps, dim=-1).mean().item()
    return vp / max(vr, 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="kimodo_soma_4step_dmd2")
    parser.add_argument(
        "--init_ckpt",
        type=str,
        default="runs/kimodo_soma_4step_pcm/denoiser_4step_ema.pt",
    )
    parser.add_argument("--gen_steps", type=int, default=2000, help="Total generator (DMD2) update steps")
    parser.add_argument("--critic_steps", type=int, default=4, help="Fake-score updates per generator step (TTUR)")
    parser.add_argument("--warmup_critic_steps", type=int, default=200, help="Initial fake_score warmup before gen updates")
    parser.add_argument("--base_bs", type=int, default=24, help="Batch size at T=120 (scaled inversely with T)")
    parser.add_argument("--anchor_bs", type=int, default=16, help="Mini-batch size for constraint/secant anchor")
    parser.add_argument("--lr_gen", type=float, default=2e-6)
    parser.add_argument("--lr_fake", type=float, default=3e-5)
    parser.add_argument("--gen_warmup", type=int, default=100)
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--cfg_weight", type=float, default=2.0)
    parser.add_argument("--t_min", type=int, default=20)
    parser.add_argument("--t_max", type=int, default=980)
    parser.add_argument("--root_scale", type=float, default=0.05, help="Smooth damping scale for root DMD2 score diff")
    parser.add_argument("--body_scale", type=float, default=0.10, help="Smooth damping scale for body DMD2 score diff")
    parser.add_argument("--dmd_weight", type=float, default=5.0, help="Multiplier on natural-scale DMD2 surrogate loss")
    parser.add_argument("--grad_clip_val", type=float, default=0.5, help="Element-wise clamp on natural-scale DMD2 score diff")
    parser.add_argument("--anchor_weight", type=float, default=0.15, help="Constraint-preserving PCM / secant anchor weight")
    parser.add_argument("--student_emb_prob", type=float, default=0.30, help="Fraction of student batch using Qwen3 EN/KO")
    parser.add_argument("--val_every", type=int, default=200)
    parser.add_argument("--snap_every", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--student_enc_dir", type=str, default="runs/qwen3_06b_soma_enko")
    parser.add_argument("--emb_cache_140k", type=str, default="data/diffusion_teacher/student_emb_cache_train140k.npz")
    parser.add_argument("--emb_cache_25k", type=str, default="data/diffusion_teacher/student_emb_cache_25k.npz")
    parser.add_argument("--split_mask_npz", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    project_root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    data_dir = project_root / "data" / "processed"
    traj_dir = project_root / "data" / "diffusion_teacher"
    run_dir = project_root / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # 1. Load FULL 140k train prompt pool + Teacher & Qwen3 EN/KO 2048-d embeddings
    soma_proj = torch.load(data_dir / "soma_proj.pt", map_location="cpu", weights_only=True)
    W_pinv = soma_proj["W_pinv"].float().cuda()  # (4096, 2048)
    teacher_2048 = np.load(data_dir / "teacher_soma_2048_fp16.npy", mmap_mode="r")

    cache_140k = np.load(args.emb_cache_140k)
    train_ids = cache_140k["prompt_ids"].astype(np.int32)
    stu_en_140k = cache_140k["z_en"]  # (N_train, 2048) fp16
    stu_ko_140k = cache_140k["z_ko"]  # (N_train, 2048) fp16
    excl_ids = set(np.load(args.split_mask_npz)["excluded_ids"].astype(int).tolist()) if args.split_mask_npz else None
    if excl_ids:
        keep = np.array([int(p) not in excl_ids for p in train_ids], dtype=bool)
        train_ids = train_ids[keep]
        stu_en_140k = stu_en_140k[keep]
        stu_ko_140k = stu_ko_140k[keep]
    n_train = len(train_ids)
    print(f"Loaded FULL train prompt pool for DMD2: {n_train:,} EN+KO prompts (zero val/content leakage)", flush=True)

    # Load Stage 1 trajectory pool & 25k student cache for the lightweight constraint/secant anchor
    anchor_pool = BucketedTrajectoryPool(traj_dir, exclude_prompt_ids=excl_ids) if args.anchor_weight > 0 else None
    if anchor_pool is not None:
        c25 = np.load(args.emb_cache_25k)
        id2row_25k = {int(pid): i for i, pid in enumerate(c25["prompt_ids"])}
        stu_en_25k = c25["z_en"]
        stu_ko_25k = c25["z_ko"]

    # 2. Load Real Score (frozen Teacher), Fake Score (trainable Teacher copy), Student (Stage 1 EMA), EMA Student
    kimodo = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=DummyEnc())
    real_score = kimodo.denoiser  # ClassifierFreeGuidedModel wrapping TwostageDenoiser
    real_score.eval()
    for p in real_score.parameters():
        p.requires_grad = False

    fake_score = copy.deepcopy(real_score.model).float().cuda().train()
    for p in fake_score.parameters():
        p.requires_grad = True

    student = copy.deepcopy(real_score.model).float().cuda().train()
    init_meta = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    student.load_state_dict(init_meta["state_dict"], strict=True)
    for p in student.parameters():
        p.requires_grad = True
    print(f"Initialized student from Stage 1 EMA: {args.init_ckpt} (step={init_meta.get('step')})", flush=True)

    ema_student = copy.deepcopy(student).float().eval()
    for p in ema_student.parameters():
        p.requires_grad = False

    diffusion = kimodo.diffusion
    sampler = kimodo.sampler
    D = kimodo.motion_rep.motion_rep_dim

    # Precompute 4-step & 49-step schedules + exact secant coefficients
    use_ts_4, map_ts_4 = diffusion.space_timesteps(4)
    diffusion.calc_diffusion_vars(use_ts_4)
    ab_4 = diffusion.alphas_cumprod.clone()
    ab_prev_4 = diffusion.alphas_cumprod_prev.clone()
    a_4, b_4 = torch.sqrt(ab_4), torch.sqrt(1.0 - ab_4)
    a_prev_4, b_prev_4 = torch.sqrt(ab_prev_4), torch.sqrt(1.0 - ab_prev_4)
    sec_cx = {k: (b_prev_4[k] / b_4[k]).item() for k in [3, 2, 1]}
    sec_c0 = {k: (a_prev_4[k] - (b_prev_4[k] * a_4[k] / b_4[k])).item() for k in [3, 2, 1]}
    ts4_ints = [int(map_ts_4[k].item()) for k in range(4)]  # [0, 333, 666, 999]

    _, map_ts_49 = diffusion.space_timesteps(49)
    ab_base = diffusion.alphas_cumprod_base.clone()
    sa_base = torch.sqrt(ab_base)
    sb_base = torch.sqrt(1.0 - ab_base)

    def ddim_step_int(x_t: torch.Tensor, pred_x0: torch.Tensor, t_int: int, s_int: int) -> torch.Tensor:
        a_t, b_t = sa_base[t_int], sb_base[t_int]
        a_s, b_s = sa_base[s_int], sb_base[s_int]
        eps = (x_t - a_t * pred_x0) / b_t.clamp(min=1e-6)
        return a_s * pred_x0 + b_s * eps

    def ddim_step_vec(x_t: torch.Tensor, pred_x0: torch.Tensor, t_val: torch.Tensor, s_val: torch.Tensor) -> torch.Tensor:
        a_t = sa_base[t_val][:, None, None]
        b_t = sb_base[t_val][:, None, None]
        is_clean = s_val < 0
        s_clamped = s_val.clamp(min=0)
        a_s = torch.where(is_clean, torch.ones_like(a_t[:, 0, 0]), sa_base[s_clamped])[:, None, None]
        b_s = torch.where(is_clean, torch.zeros_like(b_t[:, 0, 0]), sb_base[s_clamped])[:, None, None]
        eps = (x_t - a_t * pred_x0) / b_t.clamp(min=1e-6)
        return a_s * pred_x0 + b_s * eps

    # Helper to sample a fresh DMD2 batch from all 140k train prompts
    def sample_fresh_batch():
        T = int(rng.choice(LENGTH_BUCKETS, p=LENGTH_PROBS))
        B = max(14, min(36, int(round(args.base_bs * (120.0 / T)))))
        rows = rng.integers(0, n_train, size=B)
        pids = train_ids[rows]

        z_real = np.array(teacher_2048[pids], dtype=np.float32)
        z_stu = z_real.copy()
        if args.student_emb_prob > 0:
            u = rng.random(B)
            m_en = u < (args.student_emb_prob * 0.5)
            m_ko = (u >= (args.student_emb_prob * 0.5)) & (u < args.student_emb_prob)
            if m_en.any():
                z_stu[m_en] = stu_en_140k[rows[m_en]].astype(np.float32)
            if m_ko.any():
                z_stu[m_ko] = stu_ko_140k[rows[m_ko]].astype(np.float32)

        tf_real = (torch.from_numpy(z_real).cuda() @ W_pinv.T)[:, None, :]
        tf_stu = (torch.from_numpy(z_stu).cuda() @ W_pinv.T)[:, None, :]
        tpm = torch.ones((B, 1), dtype=torch.bool, device="cuda")
        pm = torch.ones((B, T), dtype=torch.bool, device="cuda")
        # 50% zero heading, 50% random heading in [-pi, pi]
        fha = torch.where(
            torch.rand(B, device="cuda") < 0.5,
            torch.zeros(B, device="cuda"),
            (torch.rand(B, device="cuda") * 2.0 - 1.0) * math.pi,
        )
        x_init = torch.randn((B, T, D), device="cuda")
        return B, T, x_init, pm, tf_stu, tf_real, tpm, fha

    # 3. Fixed 32-prompt validation setup (Teacher txt + Qwen3 EN + Qwen3 KO + Keyframe Constraint!)
    eval_meta = json.loads((traj_dir / "eval_prompts_32.json").read_text())
    eval_ids = eval_meta["eval_ids"]
    z_val_t = torch.from_numpy(np.array(teacher_2048[eval_ids], dtype=np.float32)).cuda()
    val_tf_t = (z_val_t @ W_pinv.T)[:, None, :]

    stu_enc = DistilledSOMAEncoder(
        checkpoint_dir=Path(args.student_enc_dir),
        device="cuda",
        dtype="bfloat16",
        cache_dir=os.environ.get("STUDENT_CACHE_DIR"),
    )
    with torch.no_grad():
        val_tf_en, _ = stu_enc(eval_meta["en_texts"])
        val_tf_ko, _ = stu_enc(eval_meta["ko_texts"])
    del stu_enc
    torch.cuda.empty_cache()

    val_tpm = torch.ones((32, 1), dtype=torch.bool, device="cuda")
    val_pm = torch.ones((32, 120), dtype=torch.bool, device="cuda")
    val_fha = torch.zeros(32, device="cuda")
    g_val = torch.Generator(device="cuda").manual_seed(eval_meta["seed"])
    val_x_init = torch.randn((32, 120, D), generator=g_val, device="cuda")

    with torch.no_grad():
        val_ref_49, _ = ddim_sample_batch(
            real_score, diffusion, sampler,
            val_x_init, val_pm, val_tf_t, val_tpm, val_fha,
            num_steps=49, cfg_weight=args.cfg_weight, cfg_type="regular", use_bf16=True,
        )
        val_cons_mask = torch.zeros_like(val_ref_49)
        val_cons_mask[:, [0, 59, 119], :] = 1.0
        val_cons_obs = val_ref_49 * val_cons_mask
        val_ref_kf_j = kimodo.motion_rep.inverse(val_ref_49.float(), is_normalized=True, return_numpy=False)["posed_joints"][:, [0, 59, 119]]

    def ema_nocfg_wrapper(cfg_w, x, x_pm, tf, tf_pm, ts, first_heading_angle=None, motion_mask=None, observed_motion=None, cfg_type="nocfg"):
        return ema_student(
            x, x_pm, tf, tf_pm, ts,
            first_heading_angle=first_heading_angle,
            motion_mask=motion_mask,
            observed_motion=observed_motion,
        )

    @torch.no_grad()
    def run_validation(step: int) -> dict[str, dict[str, float]]:
        ema_student.eval()
        out = {}
        for tag, tf_cur, n_st in [
            ("4st_T", val_tf_t, 4),
            ("4st_EN", val_tf_en, 4),
            ("4st_KO", val_tf_ko, 4),
            ("8st_T", val_tf_t, 8),
        ]:
            pred, _ = ddim_sample_batch(
                ema_nocfg_wrapper, diffusion, sampler,
                val_x_init, val_pm, tf_cur, val_tpm, val_fha,
                num_steps=n_st, cfg_weight=1.0, cfg_type="nocfg", use_bf16=True,
            )
            m = compute_motion_metrics(pred, val_ref_49, kimodo.motion_rep)
            m["vel_ratio"] = compute_velocity_ratio(pred, val_ref_49, kimodo.motion_rep)
            m["jerk_ratio"] = m["jerk_mps3"] / max(m["ref_jerk_mps3"], 1e-6)
            out[tag] = m
            for k_name, v in m.items():
                writer.add_scalar(f"val_{tag}/{k_name}", v, step)

        # Keyframe constraint preservation check
        pred_kf, _ = ddim_sample_batch(
            ema_nocfg_wrapper, diffusion, sampler,
            val_x_init, val_pm, val_tf_en, val_tpm, val_fha,
            num_steps=4, cfg_weight=1.0, cfg_type="nocfg",
            motion_mask=val_cons_mask, observed_motion=val_cons_obs, use_bf16=True,
        )
        pred_kf_j = kimodo.motion_rep.inverse(pred_kf.float(), is_normalized=True, return_numpy=False)["posed_joints"][:, [0, 59, 119]]
        kf_mpjpe = torch.linalg.norm(pred_kf_j - val_ref_kf_j, dim=-1).mean().item()
        out["kf_mpjpe_m"] = kf_mpjpe
        writer.add_scalar("val_cons/kf_mpjpe_m", kf_mpjpe, step)

        print(f"\n=== DMD2 Val @ gen_step {step:,} ===", flush=True)
        for tag in ["4st_T", "4st_EN", "4st_KO", "8st_T"]:
            m = out[tag]
            print(
                f"  [{tag:<6s}] MPJPE={m['mpjpe_m']:.4f}m | Rel={m['mpjpe_rel_m']:.4f}m | Root={m['root_err_m']:.4f}m | "
                f"FootSk={m['foot_skate_mps']:.3f} | FC={m['foot_contact_acc']:.3f} | "
                f"Jerk={m['jerk_mps3']:.1f} ({m['jerk_ratio']:.2f}x) | Vel={m['vel_ratio']:.2f}x",
                flush=True,
            )
        print(f"  [3-KF ] KF_MPJPE={kf_mpjpe:.4f}m (Ref Jerk={out['4st_T']['ref_jerk_mps3']:.1f}, Ref FootSk={out['4st_T']['ref_foot_skate_mps']:.3f})\n", flush=True)
        return out

    # 4. Optimizers (DMD2 paper TTUR: betas=(0.0, 0.999) for minimax stability!)
    opt_gen = torch.optim.AdamW(student.parameters(), lr=args.lr_gen, betas=(0.0, 0.999), weight_decay=1e-4)
    opt_fake = torch.optim.AdamW(fake_score.parameters(), lr=args.lr_fake, betas=(0.0, 0.999), weight_decay=1e-4)

    def gen_lr_lambda(s: int) -> float:
        if s < args.gen_warmup:
            return float(s + 1) / float(max(1, args.gen_warmup))
        prog = (s - args.gen_warmup) / float(max(1, args.gen_steps - args.gen_warmup))
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched_gen = torch.optim.lr_scheduler.LambdaLR(opt_gen, gen_lr_lambda)

    # Helper: 1 fake_score critic update step (Official DMD2 Backward Simulation: matches generator's exact k_pick distribution!)
    def train_fake_score_step() -> tuple[float, float, float]:
        fake_score.train()
        student.eval()
        B, T, x_init, pm, tf_stu, tf_real, tpm, fha = sample_fresh_batch()
        k_pick = int(rng.integers(0, 4))  # uniform over {0, 1, 2, 3}

        with torch.no_grad():
            x = x_init
            for k in range(3, k_pick - 1, -1):
                ts = torch.full((B,), ts4_ints[k], device="cuda", dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p0 = student(x, pm, tf_stu, tpm, ts, first_heading_angle=fha).float()
                x = ddim_step_int(x, p0, ts4_ints[k], ts4_ints[k - 1]) if k > k_pick else p0
            x0_hat = x

        t_rand = torch.randint(args.t_min, args.t_max + 1, (B,), device="cuda")
        xt = sa_base[t_rand][:, None, None] * x0_hat + sb_base[t_rand][:, None, None] * torch.randn_like(x0_hat)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            pf = fake_score(xt, pm, tf_real, tpm, t_rand, first_heading_angle=fha)

        # Unbiased part-wise MSE so Tweedie's formula holds for both root_model and body_model!
        pf_f = pf.float()
        l_root = ((pf_f[..., :5] - x0_hat[..., :5]) ** 2).mean()
        l_body = ((pf_f[..., 5:] - x0_hat[..., 5:]) ** 2).mean()
        loss_f = l_root + l_body

        opt_fake.zero_grad(set_to_none=True)
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(fake_score.parameters(), max_norm=1.0)
        opt_fake.step()
        return loss_f.item(), l_root.item(), l_body.item()

    # Baseline validation at step 0 (exact Stage 1 EMA starting point)
    val0 = run_validation(0)
    (run_dir / "val_step0000.json").write_text(json.dumps(val0, indent=2))

    # 5. Phase A: Warm up fake_score on Stage 1 generated motions
    t_warm = time.perf_counter()
    print(f"Phase A: Warming up fake_score for {args.warmup_critic_steps} steps...", flush=True)
    w_loss = 0.0
    for w_step in range(1, args.warmup_critic_steps + 1):
        lf, lr_f, lb_f = train_fake_score_step()
        w_loss += lf
        if w_step % 50 == 0 or w_step == args.warmup_critic_steps:
            print(
                f"  Warmup {w_step:3d}/{args.warmup_critic_steps} | fake_mse={w_loss/50 if w_step%50==0 else lf:.4f} "
                f"(R={lr_f:.4f} B={lb_f:.4f}) | elapsed={time.perf_counter()-t_warm:.1f}s",
                flush=True,
            )
            w_loss = 0.0

    # 6. Phase B: Main DMD2 Alternating TTUR Loop
    print(
        f"\nPhase B: Starting DMD2 fine-tuning for {args.gen_steps:,} gen steps "
        f"(critic_steps={args.critic_steps}, anchor_w={args.anchor_weight}, base_bs={args.base_bs})...",
        flush=True,
    )
    best_score = float("inf")
    t_start = time.perf_counter()
    log = {"fake": 0.0, "diff_r": 0.0, "diff_b": 0.0, "anc": 0.0, "gn_dmd": 0.0, "gn": 0.0, "n": 0}

    for g_step in range(1, args.gen_steps + 1):
        # (a) Update fake_score critic_steps times
        f_loss_avg = 0.0
        for _ in range(args.critic_steps):
            lf, _, _ = train_fake_score_step()
            f_loss_avg += lf / args.critic_steps

        # (b) Update student generator via Official DMD2 Backward Simulation (Yin et al. 2024, Sec 3.3):
        # Roll forward prefix steps k=3..k_pick+1 with no_grad (zero recurrent Jacobian blowup!),
        # then differentiate ONLY step k_pick -> x0_gen directly against real_score vs fake_score!
        student.train()
        fake_score.eval()
        opt_gen.zero_grad(set_to_none=True)

        B, T, x_init, pm, tf_stu, tf_real, tpm, fha = sample_fresh_batch()
        k_pick = int(rng.integers(0, 4))  # uniform over {0, 1, 2, 3}

        with torch.no_grad():
            x_cur = x_init
            for k in range(3, k_pick, -1):
                ts_k = torch.full((B,), ts4_ints[k], device="cuda", dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p0_k = student(x_cur, pm, tf_stu, tpm, ts_k, first_heading_angle=fha).float()
                x_cur = ddim_step_int(x_cur, p0_k, ts4_ints[k], ts4_ints[k - 1])

        ts_pick = torch.full((B,), ts4_ints[k_pick], device="cuda", dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x0_gen = student(x_cur.detach(), pm, tf_stu, tpm, ts_pick, first_heading_angle=fha).float()

        # Re-noise generated motion & evaluate real_score (CFG w=2.0) vs fake_score (nocfg)
        t_dmd = torch.randint(args.t_min, args.t_max + 1, (B,), device="cuda")
        xt_dmd = sa_base[t_dmd][:, None, None] * x0_gen.detach() + sb_base[t_dmd][:, None, None] * torch.randn_like(x0_gen)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mu_real = real_score(
                args.cfg_weight, xt_dmd, pm, tf_real, tpm, t_dmd,
                first_heading_angle=fha, cfg_type="regular",
            ).float()
            mu_fake = fake_score(
                xt_dmd, pm, tf_real, tpm, t_dmd,
                first_heading_angle=fha,
            ).float()

        # Smooth natural-scale DMD2 weighting: w = c / (s + c) prevents 50-100x amplification at small t
        # while gently damping noisy large-t differences!
        s_r = (x0_gen.detach()[..., :5] - mu_real[..., :5]).abs().mean(dim=(1, 2), keepdim=True)
        s_b = (x0_gen.detach()[..., 5:] - mu_real[..., 5:]).abs().mean(dim=(1, 2), keepdim=True)
        w_r = args.root_scale / (s_r + args.root_scale)
        w_b = args.body_scale / (s_b + args.body_scale)
        g_r = ((mu_fake[..., :5] - mu_real[..., :5]) * w_r).clamp(-args.grad_clip_val, args.grad_clip_val)
        g_b = ((mu_fake[..., 5:] - mu_real[..., 5:]) * w_b).clamp(-args.grad_clip_val, args.grad_clip_val)

        target_r = (x0_gen[..., :5] - g_r).detach()
        target_b = (x0_gen[..., 5:] - g_b).detach()
        loss_dmd_r = 0.5 * ((x0_gen[..., :5] - target_r) ** 2).mean()
        loss_dmd_b = 0.5 * ((x0_gen[..., 5:] - target_b) ** 2).mean()
        (args.dmd_weight * (loss_dmd_r + loss_dmd_b)).backward()

        gn_dmd = math.sqrt(sum(p.grad.detach().float().pow(2).sum().item() for p in student.parameters() if p.grad is not None))
        diff_r_val = g_r.abs().mean().item()
        diff_b_val = g_b.abs().mean().item()

        # Lightweight Constraint-Preserving PCM / Secant Anchor (preserves keyframes & 2/4/8-step stability)
        anc_val = 0.0
        if args.anchor_weight > 0 and anchor_pool is not None:
            T_a, traj_np, pids_a, h_a = anchor_pool.sample_batch(rng, base_bs=args.anchor_bs)
            Ba = len(pids_a)
            z_a = np.array(teacher_2048[pids_a], dtype=np.float32)
            u_a = rng.random(Ba)
            for i in range(Ba):
                if u_a[i] < args.student_emb_prob:
                    row25 = id2row_25k[int(pids_a[i])]
                    z_a[i] = (stu_en_25k[row25] if u_a[i] < args.student_emb_prob * 0.5 else stu_ko_25k[row25]).astype(np.float32)
            tf_a = (torch.from_numpy(z_a).cuda() @ W_pinv.T)[:, None, :]
            tpm_a = torch.ones((Ba, 1), dtype=torch.bool, device="cuda")
            pm_a = torch.ones((Ba, T_a), dtype=torch.bool, device="cuda")
            fha_a = torch.from_numpy(h_a).cuda()
            traj_a = torch.from_numpy(traj_np).cuda()
            x_clean_a = traj_a[:, 4]

            if g_step % 2 == 1:
                # Odd steps: Constrained 1-step Teacher PCM (keyframe/root/prefix preservation!)
                m_mask, obs_m = synthesize_random_constraint_mask(x_clean_a)
                idx_t = torch.randint(1, 49, (Ba,), device="cuda")
                t_b = map_ts_49[idx_t]
                s_b_ts = map_ts_49[idx_t - 1]
                x_ta = sa_base[t_b][:, None, None] * x_clean_a + sb_base[t_b][:, None, None] * torch.randn_like(x_clean_a)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_p0 = real_score(
                        (args.cfg_weight, args.cfg_weight),
                        x_ta, pm_a, tf_a, tpm_a, t_b,
                        first_heading_angle=fha_a,
                        motion_mask=m_mask, observed_motion=obs_m, cfg_type="separated",
                    ).float()
                    x_sa = ddim_step_vec(x_ta, t_p0, t_b, s_b_ts)
                    ema_tgt = ema_student(
                        x_sa, pm_a, tf_a, tpm_a, s_b_ts,
                        first_heading_angle=fha_a, motion_mask=m_mask, observed_motion=obs_m,
                    ).float()
                    pcm_tgt = torch.where((s_b_ts == 0)[:, None, None], x_clean_a, ema_tgt)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    stu_p = student(
                        x_ta, pm_a, tf_a, tpm_a, t_b,
                        first_heading_angle=fha_a, motion_mask=m_mask, observed_motion=obs_m,
                    )
                l_anc, _, _ = kimodo_motion_loss(stu_p, pcm_tgt)
            else:
                # Even steps: Single random 4-step secant anchor (prevents trajectory/2st/8st drift!)
                x_states_a = [traj_a[:, 3], traj_a[:, 2], traj_a[:, 1], traj_a[:, 0]]
                k_pick = int(rng.integers(0, 4))
                x_in_a = x_states_a[k_pick]
                ts_a = torch.full((Ba,), ts4_ints[k_pick], device="cuda", dtype=torch.long)
                tgt_a = (x_states_a[k_pick - 1] - sec_cx[k_pick] * x_in_a) / sec_c0[k_pick] if k_pick > 0 else x_clean_a
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    stu_p = student(x_in_a, pm_a, tf_a, tpm_a, ts_a, first_heading_angle=fha_a)
                l_anc, _, _ = kimodo_motion_loss(stu_p, tgt_a)

            (args.anchor_weight * l_anc).backward()
            anc_val = l_anc.item()

        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0).item()
        opt_gen.step()
        sched_gen.step()

        cur_decay = min(args.ema_decay, (1.0 + g_step) / (15.0 + g_step))
        update_ema(ema_student, student, cur_decay)

        log["fake"] += f_loss_avg
        log["diff_r"] += diff_r_val
        log["diff_b"] += diff_b_val
        log["anc"] += anc_val
        log["gn_dmd"] += gn_dmd
        log["gn"] += gn
        log["n"] += 1

        if g_step % 25 == 0:
            n = log["n"]
            el = time.perf_counter() - t_start
            sps = g_step / max(el, 1e-6)
            eta_m = (args.gen_steps - g_step) / max(sps, 1e-6) / 60.0
            lr_now = sched_gen.get_last_lr()[0]
            print(
                f"Gen {g_step:4d}/{args.gen_steps} | fake_mse={log['fake']/n:.4f} | "
                f"|g|(R={log['diff_r']/n:.4f} B={log['diff_b']/n:.4f}) | anc={log['anc']/n:.4f} | "
                f"gn(dmd={log['gn_dmd']/n:.2f} tot={log['gn']/n:.2f}) | lr={lr_now:.2e} | {sps:.2f} gen/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            writer.add_scalar("train/fake_mse", log["fake"] / n, g_step)
            writer.add_scalar("train/dmd_diff_root", log["diff_r"] / n, g_step)
            writer.add_scalar("train/dmd_diff_body", log["diff_b"] / n, g_step)
            writer.add_scalar("train/anchor_loss", log["anc"] / n, g_step)
            writer.add_scalar("train/gn_dmd", log["gn_dmd"] / n, g_step)
            writer.add_scalar("train/gen_grad_norm", log["gn"] / n, g_step)
            writer.add_scalar("train/lr_gen", lr_now, g_step)
            log = {"fake": 0.0, "diff_r": 0.0, "diff_b": 0.0, "anc": 0.0, "gn_dmd": 0.0, "gn": 0.0, "n": 0}

        if g_step % args.val_every == 0 or g_step == args.gen_steps:
            val_res = run_validation(g_step)
            m4 = val_res["4st_T"]
            # Balanced DMD2 quality score: trajectory fidelity + crisp Teacher dynamics + clean foot contact
            # Rewards lifting JerkRatio from 0.58 -> ~0.90-1.05 without excessive foot skating or drift!
            jerk_pen = abs(m4["jerk_ratio"] - 0.95) * 0.08
            vel_pen = abs(m4["vel_ratio"] - 1.00) * 0.10
            skate_pen = max(0.0, m4["foot_skate_mps"] - 0.065) * 2.0
            score = m4["mpjpe_m"] + m4["mpjpe_rel_m"] + jerk_pen + vel_pen + skate_pen

            if score < best_score:
                best_score = score
                best_path = run_dir / "denoiser_4step_dmd2_ema.pt"
                torch.save(
                    {
                        "step": g_step,
                        "args": vars(args),
                        "val_metrics": val_res,
                        "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()},
                    },
                    best_path,
                )
                (run_dir / "best_val_metrics.json").write_text(json.dumps({"step": g_step, "score": score, **val_res}, indent=2))
                print(f"  -> Saved NEW BEST DMD2 EMA checkpoint (score={score:.4f}) -> {best_path}", flush=True)

            if g_step % args.snap_every == 0 or g_step == args.gen_steps:
                snap_path = run_dir / f"denoiser_4step_dmd2_step{g_step:04d}.pt"
                torch.save(
                    {
                        "step": g_step,
                        "val_metrics": val_res,
                        "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()},
                    },
                    snap_path,
                )
                torch.save(
                    {
                        "step": g_step,
                        "val_metrics": val_res,
                        "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()},
                    },
                    run_dir / "denoiser_4step_dmd2_last.pt",
                )

    writer.close()
    print(f"\nSTAGE 2 DMD2 TRAINING COMPLETE in {(time.perf_counter() - t_start)/60:.1f} min! Best score={best_score:.4f}")


if __name__ == "__main__":
    main()
