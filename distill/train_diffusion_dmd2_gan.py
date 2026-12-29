# SPDX-License-Identifier: Apache-2.0
"""Stage 2 (8-Step v2): Official 8-Step DMD2 Backward Simulation + Multi-Scale Temporal Motion GAN
Projection Discriminator + Exact 8-Step Secant Anchor.

Combines:
  1. Official DMD2 Backward Simulation (Yin et al. NeurIPS 2024) across ALL 137,135 clean EN+KO prompts
  2. Multi-Scale Spectral-Norm Temporal Motion Projection Discriminator operating on (pose, velocity, accel)
     conditioned on 2048-d text embeddings — restores high-frequency multi-cycle rhythms & Teacher-level FID!
  3. Immovable Exact 8-Step Secant Anchor from 20k exact 50->8 Teacher ODE trajectories (zero EMA drift!)
     + Constrained 1-Step Teacher PCM on odd steps.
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
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.tensorboard import SummaryWriter

from diffusion_metrics import compute_motion_metrics, ddim_sample_batch
from kimodo.model import load_model
from student_model import DistilledSOMAEncoder
from train_diffusion_student import (
    BucketedTrajectoryPool,
    DummyEnc,
    kimodo_motion_loss,
    synthesize_random_constraint_mask,
    update_ema,
)


LENGTH_BUCKETS_STD = [60, 90, 120, 150, 180]
LENGTH_PROBS_STD = [0.15, 0.25, 0.30, 0.20, 0.10]
LENGTH_BUCKETS_FULL = [30, 60, 90, 120, 150, 180, 240, 300]
LENGTH_PROBS_FULL = [0.08, 0.11, 0.13, 0.16, 0.12, 0.10, 0.15, 0.15]


class TemporalMotionDiscriminator(nn.Module):
    """Multi-scale 1D Temporal ConvNet Projection Discriminator on (x, vel, acc) conditioned on 2048-d text."""

    def __init__(self, motion_dim: int = 369, text_dim: int = 2048, hidden: int = 384) -> None:
        super().__init__()
        in_ch = motion_dim * 3  # pose + velocity + acceleration
        self.stem = nn.Sequential(
            spectral_norm(nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Multi-scale temporal pyramid
        self.block1 = nn.Sequential(
            spectral_norm(nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block2 = nn.Sequential(
            spectral_norm(nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block3 = nn.Sequential(
            spectral_norm(nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Local + global multi-scale pooled feature dim = hidden * 3 (avg1 + avg2 + avg/max3)
        feat_dim = hidden * 3
        self.head_uncond = spectral_norm(nn.Linear(feat_dim, 1))
        self.text_proj = nn.Sequential(
            spectral_norm(nn.Linear(text_dim, hidden)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(hidden, feat_dim)),
        )

    def _build_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        vel = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 0, 1))
        acc = F.pad(vel[:, 1:] - vel[:, :-1], (0, 0, 0, 1))
        cat = torch.cat([x, vel, acc], dim=-1)  # (B, T, 3D)
        return cat.transpose(1, 2).contiguous()  # (B, 3D, T)

    def forward(self, x: torch.Tensor, z_text: torch.Tensor) -> torch.Tensor:
        h = self.stem(self._build_features(x.float()))
        h1 = self.block1(h)
        h2 = self.block2(h1)
        h3 = self.block3(h2)

        f1 = h1.mean(dim=-1)
        f2 = h2.mean(dim=-1)
        f3 = 0.5 * (h3.mean(dim=-1) + h3.amax(dim=-1))
        feat = torch.cat([f1, f2, f3], dim=-1)  # (B, 3*hidden)

        out = self.head_uncond(feat).squeeze(-1)
        cond_vec = self.text_proj(z_text.float())
        proj = (feat * cond_vec).sum(dim=-1) / math.sqrt(feat.shape[-1])
        return out + proj


def compute_vel_ratio(pred_norm: torch.Tensor, ref_norm: torch.Tensor, motion_rep) -> float:
    with torch.no_grad():
        pj_p = motion_rep.inverse(pred_norm.float(), is_normalized=True, return_numpy=False)["posed_joints"]
        pj_r = motion_rep.inverse(ref_norm.float(), is_normalized=True, return_numpy=False)["posed_joints"]
        vp = torch.linalg.norm(pj_p[:, 1:] - pj_p[:, :-1], dim=-1).mean().item()
        vr = torch.linalg.norm(pj_r[:, 1:] - pj_r[:, :-1], dim=-1).mean().item()
        return vp / max(vr, 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="kimodo_soma_8step_v2_dmd2gan")
    parser.add_argument("--init_ckpt", type=str, required=True)
    parser.add_argument("--gen_steps", type=int, default=1400)
    parser.add_argument("--critic_steps", type=int, default=4)
    parser.add_argument("--warmup_critic_steps", type=int, default=200)
    parser.add_argument("--base_bs", type=int, default=20)
    parser.add_argument("--anchor_bs", type=int, default=16)
    parser.add_argument("--lr_gen", type=float, default=1.5e-6)
    parser.add_argument("--lr_fake", type=float, default=3e-5)
    parser.add_argument("--lr_disc", type=float, default=5e-5)
    parser.add_argument("--gen_warmup", type=int, default=100)
    parser.add_argument("--ema_decay", type=float, default=0.992)
    parser.add_argument("--cfg_weight", type=float, default=2.0)
    parser.add_argument("--t_min", type=int, default=20)
    parser.add_argument("--t_max", type=int, default=980)
    parser.add_argument("--root_scale", type=float, default=0.05)
    parser.add_argument("--body_scale", type=float, default=0.10)
    parser.add_argument("--dmd_weight", type=float, default=3.5)
    parser.add_argument("--gan_weight", type=float, default=0.04, help="Temporal Motion GAN generator weight")
    parser.add_argument("--gan_start_step", type=int, default=150, help="Warm up discriminator before applying GAN to gen")
    parser.add_argument("--r1_gamma", type=float, default=1.0)
    parser.add_argument("--grad_clip_val", type=float, default=0.5)
    parser.add_argument("--anchor_weight", type=float, default=0.20, help="Exact 8-step secant & constrained PCM anchor")
    parser.add_argument("--student_emb_prob", type=float, default=0.30)
    parser.add_argument("--val_every", type=int, default=200)
    parser.add_argument("--snap_every", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026082)
    parser.add_argument("--traj_dir", type=str, default=None)
    parser.add_argument("--student_enc_dir", type=str, default=None)
    parser.add_argument("--emb_cache_140k", type=str, default=None)
    parser.add_argument("--emb_cache_20k", type=str, default=None)
    parser.add_argument("--full_range_lengths", action="store_true", help="Sample full Official Benchmark lengths T in [30..300]")
    parser.add_argument("--split_mask_npz", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    proj = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    data_dir = proj / "data" / "processed"
    traj_dir = Path(args.traj_dir) if args.traj_dir else (proj / "data" / "diffusion_teacher_8step")
    enc_dir = Path(args.student_enc_dir) if args.student_enc_dir else (proj / "runs" / "qwen3_06b_soma_enko_clean")
    c140_p = Path(args.emb_cache_140k) if args.emb_cache_140k else (proj / "data" / "diffusion_teacher" / "student_emb_cache_clean137k.npz")
    c20_p = Path(args.emb_cache_20k) if args.emb_cache_20k else (traj_dir / "student_emb_cache_clean20k.npz")
    mask_p = Path(args.split_mask_npz) if args.split_mask_npz else (data_dir / "clean_split_mask.npz")

    run_dir = proj / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # 1. Load clean 137k prompt pool + 20k exact 50->8 trajectory pool
    soma_proj = torch.load(data_dir / "soma_proj.pt", map_location="cpu", weights_only=True)
    W_pinv = soma_proj["W_pinv"].float().cuda()
    teacher_2048 = np.load(data_dir / "teacher_soma_2048_fp16.npy", mmap_mode="r")

    excl_ids = set(np.load(mask_p)["excluded_ids"].astype(int).tolist()) if mask_p.is_file() else None
    c140 = np.load(c140_p)
    train_ids = c140["prompt_ids"].astype(np.int32)
    stu_en_140k = c140["z_en"]
    stu_ko_140k = c140["z_ko"]
    if excl_ids:
        keep = np.array([int(p) not in excl_ids for p in train_ids], dtype=bool)
        train_ids, stu_en_140k, stu_ko_140k = train_ids[keep], stu_en_140k[keep], stu_ko_140k[keep]
    n_train = len(train_ids)

    traj_pool = BucketedTrajectoryPool(traj_dir, exclude_prompt_ids=excl_ids)
    c20 = np.load(c20_p)
    id2row_20k = {int(pid): i for i, pid in enumerate(c20["prompt_ids"])}
    stu_en_20k = c20["z_en"]
    stu_ko_20k = c20["z_ko"]
    print(f"Loaded 137k clean EN+KO prompts ({n_train:,}) + 20k exact 50->8 trajectories", flush=True)

    # 2. Load Real Score (frozen Teacher), Fake Score, Student (fresh 8-step Stage 1 EMA), EMA, & Temporal Motion Discriminator
    kimodo = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=DummyEnc())
    real_score = kimodo.denoiser.eval()
    for p in real_score.parameters():
        p.requires_grad = False

    fake_score = copy.deepcopy(real_score.model).float().cuda().train()
    for p in fake_score.parameters():
        p.requires_grad = True
    student = copy.deepcopy(real_score.model).float().cuda().train()
    for p in student.parameters():
        p.requires_grad = True
    init_meta = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    student.load_state_dict(init_meta["state_dict"], strict=True)
    ema_student = copy.deepcopy(student).float().eval()
    for p in ema_student.parameters():
        p.requires_grad = False

    D = kimodo.motion_rep.motion_rep_dim
    disc = TemporalMotionDiscriminator(motion_dim=D, text_dim=2048, hidden=384).cuda().train()
    print(f"Initialized 8-step DMD2-GAN from {args.init_ckpt} (step={init_meta.get('step')}) | Disc params={sum(p.numel() for p in disc.parameters())/1e6:.2f}M", flush=True)

    diffusion = kimodo.diffusion
    sampler = kimodo.sampler

    # Exact 8-step schedule & secant coeffs
    N_STEPS = 8
    use_ts_8, map_ts_8 = diffusion.space_timesteps(N_STEPS)
    diffusion.calc_diffusion_vars(use_ts_8)
    ab_8, ab_prev_8 = diffusion.alphas_cumprod.clone(), diffusion.alphas_cumprod_prev.clone()
    a_8, b_8 = torch.sqrt(ab_8), torch.sqrt(1.0 - ab_8)
    a_prev_8, b_prev_8 = torch.sqrt(ab_prev_8), torch.sqrt(1.0 - ab_prev_8)
    sec_cx = {k: (b_prev_8[k] / b_8[k]).item() for k in range(7, 0, -1)}
    sec_c0 = {k: (a_prev_8[k] - (b_prev_8[k] * a_8[k] / b_8[k])).item() for k in range(7, 0, -1)}
    ts8_ints = [int(map_ts_8[k].item()) for k in range(N_STEPS)]
    _, map_ts_50 = diffusion.space_timesteps(50)

    ab_base = diffusion.alphas_cumprod_base.clone()
    sa_base, sb_base = torch.sqrt(ab_base), torch.sqrt(1.0 - ab_base)

    def ddim_step_int(x_t: torch.Tensor, p0: torch.Tensor, t_i: int, s_i: int) -> torch.Tensor:
        eps = (x_t - sa_base[t_i] * p0) / sb_base[t_i].clamp(min=1e-6)
        return sa_base[s_i] * p0 + sb_base[s_i] * eps

    def ddim_step_vec(x_t: torch.Tensor, p0: torch.Tensor, t_v: torch.Tensor, s_v: torch.Tensor) -> torch.Tensor:
        a_t, b_t = sa_base[t_v][:, None, None], sb_base[t_v][:, None, None]
        eps = (x_t - a_t * p0) / b_t.clamp(min=1e-6)
        return sa_base[s_v][:, None, None] * p0 + sb_base[s_v][:, None, None] * eps

    len_buckets = LENGTH_BUCKETS_FULL if args.full_range_lengths else LENGTH_BUCKETS_STD
    len_probs = LENGTH_PROBS_FULL if args.full_range_lengths else LENGTH_PROBS_STD

    def sample_fresh_batch(T_override: int | None = None, bs_override: int | None = None):
        if T_override is not None:
            T = T_override
        else:
            T = int(rng.choice(len_buckets, p=len_probs))
            if args.full_range_lengths and rng.random() < 0.25:
                T = int(rng.integers(20, 301))
        B = bs_override if bs_override is not None else max(8, min(28, int(round(args.base_bs * (120.0 / T)))))
        rows = rng.integers(0, n_train, size=B)
        pids = train_ids[rows]
        z_real = np.array(teacher_2048[pids], dtype=np.float32)
        z_stu = z_real.copy()
        u = rng.random(B)
        m_en = u < (args.student_emb_prob * 0.5)
        m_ko = (u >= (args.student_emb_prob * 0.5)) & (u < args.student_emb_prob)
        if m_en.any():
            z_stu[m_en] = stu_en_140k[rows[m_en]].astype(np.float32)
        if m_ko.any():
            z_stu[m_ko] = stu_ko_140k[rows[m_ko]].astype(np.float32)

        z_real_t = torch.from_numpy(z_real).cuda()
        tf_real = (z_real_t @ W_pinv.T)[:, None, :]
        tf_stu = (torch.from_numpy(z_stu).cuda() @ W_pinv.T)[:, None, :]
        tpm = torch.ones((B, 1), dtype=torch.bool, device="cuda")
        pm = torch.ones((B, T), dtype=torch.bool, device="cuda")
        fha = torch.where(
            torch.rand(B, device="cuda") < 0.5,
            torch.zeros(B, device="cuda"),
            (torch.rand(B, device="cuda") * 2.0 - 1.0) * math.pi,
        )
        x_init = torch.randn((B, T, D), device="cuda", dtype=torch.float32)
        return B, T, x_init, pm, tf_stu, tf_real, z_real_t, tpm, fha

    # 3. Fixed 32 held-out clean validation set
    val_ids = np.load(mask_p)["val_ids"].astype(int)[:32]
    table = pq.read_table(data_dir / "prompts_en_ko.parquet")
    en_all, ko_all, ko_ok = table["text_en"].to_pylist(), table["text_ko"].to_pylist(), table["ko_ok"].to_pylist()
    val_en = [en_all[i] for i in val_ids]
    val_ko = [ko_all[i] if ko_ok[i] else en_all[i] for i in val_ids]

    enc = DistilledSOMAEncoder(checkpoint_dir=enc_dir, device="cuda", dtype="bfloat16", cache_dir=os.environ.get("STUDENT_CACHE_DIR"))
    with torch.no_grad():
        val_tf_t = (torch.from_numpy(np.array(teacher_2048[val_ids], dtype=np.float32)).cuda() @ W_pinv.T)[:, None, :]
        val_tf_en = (enc.encode_2048(val_en) @ W_pinv.T)[:, None, :]
        val_tf_ko = (enc.encode_2048(val_ko) @ W_pinv.T)[:, None, :]
    del enc
    torch.cuda.empty_cache()

    val_pm = torch.ones((32, 120), dtype=torch.bool, device="cuda")
    val_tpm = torch.ones((32, 1), dtype=torch.bool, device="cuda")
    val_fha = torch.zeros(32, device="cuda")
    val_x_init = torch.randn((32, 120, D), generator=torch.Generator(device="cuda").manual_seed(9999), device="cuda")
    val_pm_240 = torch.ones((16, 240), dtype=torch.bool, device="cuda")
    val_tpm_240 = torch.ones((16, 1), dtype=torch.bool, device="cuda")
    val_fha_240 = torch.zeros(16, device="cuda")
    val_x_init_240 = torch.randn((16, 240, D), generator=torch.Generator(device="cuda").manual_seed(9998), device="cuda")
    with torch.no_grad():
        val_ref_50, _ = ddim_sample_batch(
            real_score, diffusion, sampler, val_x_init, val_pm, val_tf_t, val_tpm, val_fha,
            num_steps=50, cfg_weight=args.cfg_weight, cfg_type="regular", use_bf16=True,
        )
        val_ref_240, _ = ddim_sample_batch(
            real_score, diffusion, sampler, val_x_init_240, val_pm_240, val_tf_t[:16], val_tpm_240, val_fha_240,
            num_steps=50, cfg_weight=args.cfg_weight, cfg_type="regular", use_bf16=True,
        )

    def ema_wrap(cfg_w, x, x_pm, tf, tf_pm, ts, first_heading_angle=None, motion_mask=None, observed_motion=None, cfg_type="nocfg"):
        return ema_student(x, x_pm, tf, tf_pm, ts, first_heading_angle=first_heading_angle, motion_mask=motion_mask, observed_motion=observed_motion)

    @torch.no_grad()
    def run_val(step: int) -> dict[str, dict[str, float]]:
        ema_student.eval()
        out = {}
        for tag, tf_cur in [("8st_T", val_tf_t), ("8st_EN", val_tf_en), ("8st_KO", val_tf_ko)]:
            pred, _ = ddim_sample_batch(
                ema_wrap, diffusion, sampler, val_x_init, val_pm, tf_cur, val_tpm, val_fha,
                num_steps=8, cfg_weight=1.0, cfg_type="nocfg", use_bf16=True,
            )
            m = compute_motion_metrics(pred, val_ref_50, kimodo.motion_rep)
            m["vel_ratio"] = compute_vel_ratio(pred, val_ref_50, kimodo.motion_rep)
            m["jerk_ratio"] = m["jerk_mps3"] / max(m["ref_jerk_mps3"], 1e-6)
            out[tag] = m
            for k_n, v in m.items():
                writer.add_scalar(f"val_{tag}/{k_n}", v, step)
        pred_240, _ = ddim_sample_batch(
            ema_wrap, diffusion, sampler, val_x_init_240, val_pm_240, val_tf_t[:16], val_tpm_240, val_fha_240,
            num_steps=8, cfg_weight=1.0, cfg_type="nocfg", use_bf16=True,
        )
        m240 = compute_motion_metrics(pred_240, val_ref_240, kimodo.motion_rep)
        m240["vel_ratio"] = compute_vel_ratio(pred_240, val_ref_240, kimodo.motion_rep)
        m240["jerk_ratio"] = m240["jerk_mps3"] / max(m240["ref_jerk_mps3"], 1e-6)
        out["8st_240"] = m240
        print(f"\n=== 8-Step DMD2-GAN Val @ gen_step {step:,} ===", flush=True)
        for tag in ["8st_T", "8st_EN", "8st_KO", "8st_240"]:
            m = out[tag]
            print(
                f"  [{tag:<7s}] MPJPE={m['mpjpe_m']:.4f}m | Rel={m['mpjpe_rel_m']:.4f}m | Root={m['root_err_m']:.4f}m | "
                f"FootSk={m['foot_skate_mps']:.3f} | FC={m['foot_contact_acc']:.3f} | "
                f"Jerk={m['jerk_mps3']:.1f} ({m['jerk_ratio']:.2f}x) | Vel={m['vel_ratio']:.2f}x",
                flush=True,
            )
        print("", flush=True)
        return out

    # 4. Optimizers (TTUR betas=(0.0, 0.999) for minimax GAN + DMD2 stability)
    opt_gen = torch.optim.AdamW(student.parameters(), lr=args.lr_gen, betas=(0.0, 0.999), weight_decay=1e-4)
    opt_fake = torch.optim.AdamW(fake_score.parameters(), lr=args.lr_fake, betas=(0.0, 0.999), weight_decay=1e-4)
    opt_disc = torch.optim.AdamW(disc.parameters(), lr=args.lr_disc, betas=(0.0, 0.999), weight_decay=1e-4)

    def gen_lr_lambda(s: int) -> float:
        if s < args.gen_warmup:
            return float(s + 1) / float(max(1, args.gen_warmup))
        prog = (s - args.gen_warmup) / float(max(1, args.gen_steps - args.gen_warmup))
        return 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched_gen = torch.optim.lr_scheduler.LambdaLR(opt_gen, gen_lr_lambda)

    def rollout_student_no_grad(x_init, pm, tf_stu, tpm, fha, k_stop: int = 0) -> torch.Tensor:
        x = x_init
        B = x_init.shape[0]
        for k in range(N_STEPS - 1, k_stop - 1, -1):
            ts = torch.full((B,), ts8_ints[k], device="cuda", dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p0 = student(x, pm, tf_stu, tpm, ts, first_heading_angle=fha).float()
            x = ddim_step_int(x, p0, ts8_ints[k], ts8_ints[k - 1]) if k > k_stop else p0
        return x

    def train_fake_score_step() -> float:
        fake_score.train()
        student.eval()
        B, T, x_init, pm, tf_stu, tf_real, _, tpm, fha = sample_fresh_batch()
        k_pick = int(rng.integers(0, N_STEPS))
        with torch.no_grad():
            x0_hat = rollout_student_no_grad(x_init, pm, tf_stu, tpm, fha, k_stop=k_pick)
        t_rand = torch.randint(args.t_min, args.t_max + 1, (B,), device="cuda")
        xt = sa_base[t_rand][:, None, None] * x0_hat + sb_base[t_rand][:, None, None] * torch.randn_like(x0_hat)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pf = fake_score(xt, pm, tf_real, tpm, t_rand, first_heading_angle=fha)
        pf_f = pf.float()
        loss_f = ((pf_f[..., :5] - x0_hat[..., :5]) ** 2).mean() + ((pf_f[..., 5:] - x0_hat[..., 5:]) ** 2).mean()
        opt_fake.zero_grad(set_to_none=True)
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(fake_score.parameters(), max_norm=1.0)
        opt_fake.step()
        return loss_f.item()

    def train_disc_step(apply_r1: bool = False) -> tuple[float, float, float]:
        disc.train()
        student.eval()
        # Real Teacher clean motions (exact 50-step CFG outputs from clean 20k pool!)
        T_r, traj_np, pids_r, h_r = traj_pool.sample_batch(rng, base_bs=args.anchor_bs)
        Br = len(pids_r)
        z_r = torch.from_numpy(np.array(teacher_2048[pids_r], dtype=np.float32)).cuda()
        x_real = torch.from_numpy(traj_np[:, 8]).float().cuda()  # index 8 = x_clean!

        # Fake Student motions of matching length T_r (full 8-step rollout so D judges true final outputs!)
        _, _, x_init_f, pm_f, tf_stu_f, _, z_f, tpm_f, fha_f = sample_fresh_batch(T_override=T_r, bs_override=Br)
        with torch.no_grad():
            x_fake = rollout_student_no_grad(x_init_f, pm_f, tf_stu_f, tpm_f, fha_f, k_stop=0).detach()

        opt_disc.zero_grad(set_to_none=True)
        if apply_r1:
            x_real.requires_grad_(True)
        d_real = disc(x_real, z_r)
        d_fake = disc(x_fake, z_f)
        loss_d = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()

        if apply_r1:
            grad_r = torch.autograd.grad(outputs=d_real.sum(), inputs=x_real, create_graph=True)[0]
            r1_pen = 0.5 * args.r1_gamma * grad_r.pow(2).sum(dim=(1, 2)).mean()
            loss_d = loss_d + r1_pen

        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=2.0)
        opt_disc.step()
        return loss_d.item(), d_real.mean().item(), d_fake.mean().item()

    # Baseline val @ step 0
    val0 = run_val(0)
    (run_dir / "val_step0000.json").write_text(json.dumps(val0, indent=2))

    # Phase A: Warm up fake_score + Temporal Motion Discriminator
    print(f"Phase A: Warming up fake_score ({args.warmup_critic_steps} steps) + Temporal Discriminator (100 steps)...", flush=True)
    for w_s in range(1, args.warmup_critic_steps + 1):
        lf = train_fake_score_step()
        if w_s <= 100:
            ld, dr, df = train_disc_step(apply_r1=(w_s % 16 == 0))
        if w_s % 50 == 0:
            print(f"  Warmup {w_s:3d}/{args.warmup_critic_steps} | fake_mse={lf:.4f} | disc={ld:.3f} (real={dr:+.2f}, fake={df:+.2f})", flush=True)

    # Phase B: Main 8-Step DMD2 + Temporal Motion GAN Loop
    best_score = float("inf")
    t_start = time.perf_counter()
    log = {"fake": 0.0, "disc": 0.0, "dr": 0.0, "df": 0.0, "gan_g": 0.0, "anc": 0.0, "n": 0}
    print(f"\nPhase B: Starting 8-Step DMD2-GAN for {args.gen_steps:,} gen steps...", flush=True)

    for g_step in range(1, args.gen_steps + 1):
        # (a) Critic updates: fake_score (critic_steps) + Temporal Motion Discriminator (1 step)
        f_avg = 0.0
        for _ in range(args.critic_steps):
            f_avg += train_fake_score_step() / args.critic_steps
        ld, dr, df = train_disc_step(apply_r1=(g_step % 16 == 0))

        # (b) Generator update: Official 8-Step DMD2 Backward Simulation + Temporal Motion GAN!
        student.train()
        fake_score.eval()
        disc.eval()
        opt_gen.zero_grad(set_to_none=True)

        B, T, x_init, pm, tf_stu, tf_real, z_real_t, tpm, fha = sample_fresh_batch()
        k_pick = int(rng.integers(0, N_STEPS))
        # On GAN-active steps, bias k_pick=0 slightly (30%) so GAN frequently sees exact final-step gradients!
        if g_step >= args.gan_start_step and rng.random() < 0.25:
            k_pick = 0

        with torch.no_grad():
            x_cur = x_init
            for k in range(N_STEPS - 1, k_pick, -1):
                ts_k = torch.full((B,), ts8_ints[k], device="cuda", dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p0_k = student(x_cur, pm, tf_stu, tpm, ts_k, first_heading_angle=fha).float()
                x_cur = ddim_step_int(x_cur, p0_k, ts8_ints[k], ts8_ints[k - 1])

        ts_pick = torch.full((B,), ts8_ints[k_pick], device="cuda", dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x0_gen = student(x_cur.detach(), pm, tf_stu, tpm, ts_pick, first_heading_angle=fha).float()

        # DMD2 natural-scale score matching
        t_dmd = torch.randint(args.t_min, args.t_max + 1, (B,), device="cuda")
        xt_dmd = sa_base[t_dmd][:, None, None] * x0_gen.detach() + sb_base[t_dmd][:, None, None] * torch.randn_like(x0_gen)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mu_real = real_score(args.cfg_weight, xt_dmd, pm, tf_real, tpm, t_dmd, first_heading_angle=fha, cfg_type="regular").float()
            mu_fake = fake_score(xt_dmd, pm, tf_real, tpm, t_dmd, first_heading_angle=fha).float()

        s_r = (x0_gen.detach()[..., :5] - mu_real[..., :5]).abs().mean(dim=(1, 2), keepdim=True)
        s_b = (x0_gen.detach()[..., 5:] - mu_real[..., 5:]).abs().mean(dim=(1, 2), keepdim=True)
        g_r = ((mu_fake[..., :5] - mu_real[..., :5]) * (args.root_scale / (s_r + args.root_scale))).clamp(-args.grad_clip_val, args.grad_clip_val)
        g_b = ((mu_fake[..., 5:] - mu_real[..., 5:]) * (args.body_scale / (s_b + args.body_scale))).clamp(-args.grad_clip_val, args.grad_clip_val)

        l_dmd = 0.5 * ((x0_gen[..., :5] - (x0_gen[..., :5] - g_r).detach()) ** 2).mean() + \
                0.5 * ((x0_gen[..., 5:] - (x0_gen[..., 5:] - g_b).detach()) ** 2).mean()

        # Temporal Motion GAN generator loss (applied when k_pick <= 1 so x0_gen is sharp near-clean motion!)
        gan_g_val = 0.0
        total_gen_loss = args.dmd_weight * l_dmd
        if g_step >= args.gan_start_step and k_pick <= 1 and args.gan_weight > 0:
            ramp = min(1.0, (g_step - args.gan_start_step + 1) / 200.0)
            for p in disc.parameters():
                p.requires_grad_(False)
            l_gan_g = -disc(x0_gen, z_real_t).mean()
            total_gen_loss = total_gen_loss + (args.gan_weight * ramp) * l_gan_g
            gan_g_val = l_gan_g.item()
            total_gen_loss.backward()
            for p in disc.parameters():
                p.requires_grad_(True)
        else:
            total_gen_loss.backward()

        # (c) Immovable Exact 8-Step Secant Anchor (even) + Constrained 1-Step Teacher PCM (odd)
        anc_val = 0.0
        if args.anchor_weight > 0:
            T_a, traj_np, pids_a, h_a = traj_pool.sample_batch(rng, base_bs=args.anchor_bs)
            Ba = len(pids_a)
            z_a = np.array(teacher_2048[pids_a], dtype=np.float32)
            u_a = rng.random(Ba)
            for i in range(Ba):
                if u_a[i] < args.student_emb_prob:
                    r20 = id2row_20k[int(pids_a[i])]
                    z_a[i] = (stu_en_20k[r20] if u_a[i] < args.student_emb_prob * 0.5 else stu_ko_20k[r20]).astype(np.float32)
            tf_a = (torch.from_numpy(z_a).cuda() @ W_pinv.T)[:, None, :]
            tpm_a = torch.ones((Ba, 1), dtype=torch.bool, device="cuda")
            pm_a = torch.ones((Ba, T_a), dtype=torch.bool, device="cuda")
            fha_a = torch.from_numpy(h_a).cuda()
            traj_a = torch.from_numpy(traj_np).cuda()
            x_clean_a = traj_a[:, 8]

            if g_step % 2 == 1:
                m_mask, obs_m = synthesize_random_constraint_mask(x_clean_a)
                idx_t = torch.randint(1, 50, (Ba,), device="cuda")
                t_b, s_b_ts = map_ts_50[idx_t], map_ts_50[idx_t - 1]
                x_ta = sa_base[t_b][:, None, None] * x_clean_a + sb_base[t_b][:, None, None] * torch.randn_like(x_clean_a)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_p0 = real_score(
                        (args.cfg_weight, args.cfg_weight), x_ta, pm_a, tf_a, tpm_a, t_b,
                        first_heading_angle=fha_a, motion_mask=m_mask, observed_motion=obs_m, cfg_type="separated",
                    ).float()
                    x_sa = ddim_step_vec(x_ta, t_p0, t_b, s_b_ts)
                    ema_tgt = ema_student(x_sa, pm_a, tf_a, tpm_a, s_b_ts, first_heading_angle=fha_a, motion_mask=m_mask, observed_motion=obs_m).float()
                    pcm_tgt = torch.where((s_b_ts == 0)[:, None, None], x_clean_a, ema_tgt)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    stu_p = student(x_ta, pm_a, tf_a, tpm_a, t_b, first_heading_angle=fha_a, motion_mask=m_mask, observed_motion=obs_m)
                l_anc, _, _ = kimodo_motion_loss(stu_p, pcm_tgt)
            else:
                # Exact 8-step secant anchor directly from 50->8 ODE milestones (ZERO drift!)
                x_states_a = [traj_a[:, 7 - k] for k in range(8)]
                k_a = int(rng.integers(0, 8))
                x_in_a = x_states_a[k_a]
                ts_a = torch.full((Ba,), ts8_ints[k_a], device="cuda", dtype=torch.long)
                tgt_a = (x_states_a[k_a - 1] - sec_cx[k_a] * x_in_a) / sec_c0[k_a] if k_a > 0 else x_clean_a
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    stu_p = student(x_in_a, pm_a, tf_a, tpm_a, ts_a, first_heading_angle=fha_a)
                l_anc, _, _ = kimodo_motion_loss(stu_p, tgt_a)

            (args.anchor_weight * l_anc).backward()
            anc_val = l_anc.item()

        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        opt_gen.step()
        sched_gen.step()
        update_ema(ema_student, student, min(args.ema_decay, (1.0 + g_step) / (15.0 + g_step)))

        log["fake"] += f_avg
        log["disc"] += ld
        log["dr"] += dr
        log["df"] += df
        log["gan_g"] += gan_g_val
        log["anc"] += anc_val
        log["n"] += 1

        if g_step % 25 == 0:
            n = log["n"]
            el = time.perf_counter() - t_start
            sps = g_step / max(el, 1e-6)
            eta_m = (args.gen_steps - g_step) / max(sps, 1e-6) / 60.0
            print(
                f"Gen {g_step:4d}/{args.gen_steps} | fake={log['fake']/n:.4f} | disc={log['disc']/n:.3f} "
                f"(r={log['dr']/n:+.2f} f={log['df']/n:+.2f}) | anc={log['anc']/n:.4f} | "
                f"lr={sched_gen.get_last_lr()[0]:.2e} | {sps:.2f} gen/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            writer.add_scalar("train/fake_mse", log["fake"] / n, g_step)
            writer.add_scalar("train/disc_loss", log["disc"] / n, g_step)
            writer.add_scalar("train/disc_real", log["dr"] / n, g_step)
            writer.add_scalar("train/disc_fake", log["df"] / n, g_step)
            writer.add_scalar("train/anchor_loss", log["anc"] / n, g_step)
            log = {"fake": 0.0, "disc": 0.0, "dr": 0.0, "df": 0.0, "gan_g": 0.0, "anc": 0.0, "n": 0}

        if g_step % args.val_every == 0 or g_step == args.gen_steps:
            vres = run_val(g_step)
            m8 = vres["8st_T"]
            m240 = vres["8st_240"]
            score = 0.6 * (m8["mpjpe_m"] + m8["mpjpe_rel_m"]) + 0.4 * (m240["mpjpe_m"] + m240["mpjpe_rel_m"]) + abs(m8["jerk_ratio"] - 0.95) * 0.08 + abs(m8["vel_ratio"] - 1.00) * 0.12
            if score < best_score:
                best_score = score
                best_p = run_dir / "denoiser_8step_dmd2gan_ema.pt"
                torch.save(
                    {
                        "step": g_step,
                        "args": vars(args),
                        "val_metrics": vres,
                        "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()},
                    },
                    best_p,
                )
                (run_dir / "best_val_metrics.json").write_text(json.dumps({"step": g_step, "score": score, **vres}, indent=2))
                print(f"  -> Saved NEW BEST 8-step DMD2-GAN EMA (score={score:.4f}) -> {best_p}", flush=True)

            if g_step % args.snap_every == 0 or g_step == args.gen_steps:
                torch.save(
                    {"step": g_step, "val_metrics": vres, "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()}},
                    run_dir / f"denoiser_8step_dmd2gan_step{g_step:04d}.pt",
                )

    writer.close()
    print(f"\nSTAGE 2 (8-STEP DMD2-GAN) COMPLETE in {(time.perf_counter()-t_start)/60:.1f} min! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
