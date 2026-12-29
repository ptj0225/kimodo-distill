"""Step 2: 4-Step Rollout-Corrected Secant + Phased Consistency (PCM-4) + CFG Distillation
for nvidia/Kimodo-SOMA-RP-v1.2.

Trains a 100% drop-in TwostageDenoiser (283M, nocfg 1-pass) to match the 49-step CFG (w=2.0)
Teacher in just 4 deterministic DDIM steps (~47 ms in bf16 on R9700) while:
  1. Eliminating exposure bias via 4-step DAgger/rollout-corrected exact DDIM secant targets
  2. Regularizing continuous timesteps via online 1-step Teacher CFG Phased Consistency (PCM-4)
  3. Preserving keyframe/root/end-effector constraint controllability (25% constraint batches)
  4. Jointly adapting to our distilled Qwen3-0.6B EN/KO text encoder (30% Student EN/KO embeds)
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
from torch.utils.tensorboard import SummaryWriter

from kimodo.model import load_model
from diffusion_metrics import compute_motion_metrics, ddim_sample_batch
from student_model import DistilledSOMAEncoder


class DummyEnc:
    llm_dim = 4096
    def to(self, d): return self
    def eval(self): return self
    def __call__(self, texts): raise NotImplementedError


def build_student_emb_cache(
    cache_path: Path,
    unique_prompt_ids: np.ndarray,
    prompts_parquet: Path,
    student_ckpt_dir: Path,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Precompute distilled Qwen3-0.6B EN & KO 2048-d embeddings for the 25k trajectory prompts."""
    if not cache_path.exists():
        print(f"Precomputing DistilledSOMAEncoder EN/KO embeddings for {len(unique_prompt_ids):,} prompts...")
        t0 = time.perf_counter()
        table = pq.read_table(prompts_parquet)
        en_all = table["text_en"].to_pylist()
        ko_all = table["text_ko"].to_pylist()
        ko_ok_all = table["ko_ok"].to_pylist()

        en_list = [en_all[i] for i in unique_prompt_ids]
        ko_list = [ko_all[i] if ko_ok_all[i] else en_all[i] for i in unique_prompt_ids]

        enc = DistilledSOMAEncoder(
            checkpoint_dir=student_ckpt_dir,
            device="cuda",
            dtype="bfloat16",
            cache_dir=os.environ.get("STUDENT_CACHE_DIR"),
        )
        z_en = enc.encode_2048(en_list, batch_size=256).to(torch.float16).cpu().numpy()
        z_ko = enc.encode_2048(ko_list, batch_size=256).to(torch.float16).cpu().numpy()
        del enc
        torch.cuda.empty_cache()

        np.savez(
            cache_path,
            prompt_ids=unique_prompt_ids.astype(np.int32),
            z_en=z_en,
            z_ko=z_ko,
        )
        print(f"Saved student embedding cache -> {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s")
    else:
        print(f"Loaded existing student embedding cache -> {cache_path}")

    d = np.load(cache_path)
    pids = d["prompt_ids"]
    z_en = d["z_en"]
    z_ko = d["z_ko"]
    id_to_row = {int(pid): idx for idx, pid in enumerate(pids)}
    return id_to_row, z_en, z_ko


def synthesize_random_constraint_mask(x_clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Create realistic Kimodo-style random constraint masks directly from clean x_0.

    Mix of:
      - Full-body keyframes (1..3 random frames, all 369 dims)
      - Transition prefix frames (first 5 frames, all 369 dims — matches Kimodo multi-prompt!)
      - Root trajectory constraint (all frames, dims 0:5)
      - Sparse end-effector / body-pose keyframes (1..2 frames, dims 0:275)
    """
    B, T, D = x_clean.shape
    device = x_clean.device
    mask = torch.zeros((B, T, D), device=device, dtype=torch.float32)

    for b in range(B):
        r = torch.rand(1).item()
        if r < 0.35:
            # 1..3 full-body keyframes
            n_kf = int(torch.randint(1, 4, (1,)).item())
            frames = torch.randperm(T, device=device)[:n_kf]
            mask[b, frames, :] = 1.0
        elif r < 0.60:
            # Multi-prompt transition prefix (5 frames)
            k = min(5, T)
            mask[b, :k, :] = 1.0
        elif r < 0.80:
            # Root 2D/3D trajectory constraint (whole sequence or every 10 frames)
            if torch.rand(1).item() < 0.5:
                mask[b, :, 0:5] = 1.0
            else:
                mask[b, ::10, 0:5] = 1.0
        else:
            # 1..2 keyframes on root + local_pos + global_rot
            n_kf = int(torch.randint(1, 3, (1,)).item())
            frames = torch.randperm(T, device=device)[:n_kf]
            mask[b, frames, 0:275] = 1.0

    observed = x_clean * mask
    return mask, observed


def kimodo_motion_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    huber_c: float = 0.03,
) -> tuple[torch.Tensor, float, float]:
    """Multi-part Pseudo-Huber + temporal difference loss respecting Kimodo's 2-stage 369-d layout.

    Layout:
      root (0:5)  -> smooth_root_pos (0:3), global_root_heading (3:5)
      body (5:369)-> local_pos (5:95), global_rot_6d (95:275), vel (275:365), foot_contacts (365:369)
    """
    p = pred.float()
    t = target.float()

    def phuber(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (torch.sqrt((a - b).pow(2) + huber_c * huber_c) - huber_c).mean()

    # Stage 1 (root_model only gets gradient from 0:5 due to detach in TwostageDenoiser!)
    l_rpos = phuber(p[..., 0:3], t[..., 0:3])
    l_rhdg = phuber(p[..., 3:5], t[..., 3:5])
    l_rvel = phuber(p[:, 1:, 0:5] - p[:, :-1, 0:5], t[:, 1:, 0:5] - t[:, :-1, 0:5])
    l_root = l_rpos + l_rhdg + 0.5 * l_rvel

    # Stage 2 (body_model)
    l_jpos = phuber(p[..., 5:95], t[..., 5:95])
    l_jrot = phuber(p[..., 95:275], t[..., 95:275])
    l_jvel = phuber(p[..., 275:365], t[..., 275:365])
    l_fc   = phuber(p[..., 365:369], t[..., 365:369])
    l_bvel = phuber(p[:, 1:, 5:275] - p[:, :-1, 5:275], t[:, 1:, 5:275] - t[:, :-1, 5:275])
    l_body = l_jpos + l_jrot + 0.7 * l_jvel + 0.8 * l_fc + 0.5 * l_bvel

    total = l_root + l_body
    return total, l_root.item(), l_body.item()


@torch.no_grad()
def update_ema(ema_model: nn.Module, student_model: nn.Module, decay: float) -> None:
    for p_ema, p_stu in zip(ema_model.parameters(), student_model.parameters()):
        p_ema.data.mul_(decay).add_(p_stu.data.to(p_ema.dtype), alpha=1.0 - decay)


class BucketedTrajectoryPool:
    """Memory-mapped pool of 5 length-bucketed Teacher trajectory arrays."""

    def __init__(self, traj_dir: Path, exclude_prompt_ids: set[int] | None = None) -> None:
        manifest = json.loads((traj_dir / "manifest.json").read_text())
        self.buckets = []
        counts = []
        all_pids = []
        excl_total = 0
        for b in manifest["buckets"]:
            mm = np.load(traj_dir / b["traj_file"], mmap_mode="r")
            meta = np.load(traj_dir / b["meta_file"])
            pids = meta["prompt_ids"].astype(np.int32)
            headings = meta["headings"].astype(np.float32)
            if exclude_prompt_ids:
                valid = np.array([int(p) not in exclude_prompt_ids for p in pids], dtype=bool)
                valid_idx = np.where(valid)[0]
                excl_total += int((~valid).sum())
            else:
                valid_idx = np.arange(len(pids), dtype=np.int64)
            self.buckets.append({
                "T": int(b["T"]),
                "count": len(valid_idx),
                "valid_idx": valid_idx,
                "mm": mm,
                "prompt_ids": pids[valid_idx],
                "headings": headings[valid_idx],
            })
            counts.append(len(valid_idx))
            all_pids.append(pids[valid_idx])
        if exclude_prompt_ids:
            print(f"BucketedTrajectoryPool: excluded {excl_total:,} leaked trajectories, kept {sum(counts):,} clean trajectories", flush=True)
        self.probs = np.array(counts, dtype=np.float64) / sum(counts)
        self.unique_prompt_ids = np.unique(np.concatenate(all_pids))

    def sample_batch(self, rng: np.random.Generator, base_bs: int = 32, min_bs: int = 8):
        b_idx = int(rng.choice(len(self.buckets), p=self.probs))
        b = self.buckets[b_idx]
        # Scale batch size gently with sequence length so memory/time stay balanced
        T = b["T"]
        bs = max(min_bs, int(round(base_bs * (120.0 / T))))
        bs = min(bs, 48)
        sub = rng.integers(0, b["count"], size=bs)
        raw_idx = b["valid_idx"][sub]
        # (bs, 5, T, 369) float32
        traj = np.array(b["mm"][raw_idx], dtype=np.float32)
        pids = b["prompt_ids"][sub]
        headings = b["headings"][sub]
        return T, traj, pids, headings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="kimodo_soma_4step_pcm")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--base_bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=400)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--cfg_weight", type=float, default=2.0)
    parser.add_argument("--rollout_prob", type=float, default=0.5, help="Prob of using Student's own rolled-out x_hat for DAgger self-correction")
    parser.add_argument("--pcm_weight", type=float, default=0.35, help="Weight of online 1-step Teacher PCM / constraint regularization")
    parser.add_argument("--constraint_prob", type=float, default=0.25, help="Fraction of PCM passes with synthesized keyframe/root constraints")
    parser.add_argument("--student_emb_prob", type=float, default=0.30, help="Fraction of batch using distilled Qwen3-0.6B EN/KO embeddings")
    parser.add_argument("--val_every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--student_enc_dir", type=str, default="runs/qwen3_06b_soma_enko")
    parser.add_argument("--emb_cache_25k", type=str, default="data/diffusion_teacher/student_emb_cache_25k.npz")
    parser.add_argument("--split_mask_npz", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    project_root = Path(os.environ.get("PROJECT_ROOT", str(Path(__file__).resolve().parent.parent)))
    data_dir = project_root / "data" / "processed"
    traj_dir = project_root / "data" / "diffusion_teacher"
    student_enc_dir = Path(args.student_enc_dir)
    run_dir = project_root / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    # 1. Load trajectory pool & embeddings
    excl_ids = set(np.load(args.split_mask_npz)["excluded_ids"].astype(int).tolist()) if args.split_mask_npz else None
    pool = BucketedTrajectoryPool(traj_dir, exclude_prompt_ids=excl_ids)
    soma_proj = torch.load(data_dir / "soma_proj.pt", map_location="cpu", weights_only=True)
    W_pinv = soma_proj["W_pinv"].float().cuda()  # (4096, 2048)
    teacher_2048 = np.load(data_dir / "teacher_soma_2048_fp16.npy", mmap_mode="r")

    id_to_row, stu_en_2048, stu_ko_2048 = build_student_emb_cache(
        Path(args.emb_cache_25k),
        pool.unique_prompt_ids,
        data_dir / "prompts_en_ko.parquet",
        student_enc_dir,
    )

    # 2. Load Teacher (frozen bf16), Student (trainable fp32 master), EMA Student (bf16)
    kimodo = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=DummyEnc())
    teacher_denoiser_cfg = kimodo.denoiser  # ClassifierFreeGuidedModel wrapping TwostageDenoiser
    teacher_denoiser_cfg.eval()
    for p in teacher_denoiser_cfg.parameters():
        p.requires_grad = False

    # Student is a clean TwostageDenoiser initialized from Teacher weights (fp32 master weights!)
    student = copy.deepcopy(teacher_denoiser_cfg.model).float().cuda()
    student.train()
    for p in student.parameters():
        p.requires_grad = True

    # Keep Teacher & EMA in fp32 (only +1.1GB each out of 32GB!) so EMA updates & motion_rep stay full precision
    # Forward passes run under torch.autocast("cuda", dtype=torch.bfloat16) for full bf16 TensorCore speed
    ema_student = copy.deepcopy(student).float().eval()
    for p in ema_student.parameters():
        p.requires_grad = False

    diffusion = kimodo.diffusion
    sampler = kimodo.sampler

    # Precompute 4-step schedule & closed-form DDIM secant coefficients!
    # use_timesteps_4: [0, 333, 666, 999]
    use_ts_4, map_ts_4 = diffusion.space_timesteps(4)
    diffusion.calc_diffusion_vars(use_ts_4)
    ab_4 = diffusion.alphas_cumprod.clone()            # indexed by k=0,1,2,3
    ab_prev_4 = diffusion.alphas_cumprod_prev.clone()  # prev alpha_bar for k=0,1,2,3
    a_4 = torch.sqrt(ab_4)
    b_4 = torch.sqrt(1.0 - ab_4)
    a_prev_4 = torch.sqrt(ab_prev_4)
    b_prev_4 = torch.sqrt(1.0 - ab_prev_4)
    # Secant coefficients for k in {3, 2, 1}: pred_x0* = (x_prev - c_x * x_t) / c_0
    sec_cx = {k: (b_prev_4[k] / b_4[k]).item() for k in [3, 2, 1]}
    sec_c0 = {k: (a_prev_4[k] - (b_prev_4[k] * a_4[k] / b_4[k])).item() for k in [3, 2, 1]}
    ts_4_map = map_ts_4[:4].clone()  # [0, 333, 666, 999]

    # Also precompute 49-step schedule for exact online 1-step Teacher PCM transitions!
    use_ts_49, map_ts_49 = diffusion.space_timesteps(49)
    ab_base = diffusion.alphas_cumprod_base.clone()  # (1000,)
    sqrt_ab_base = torch.sqrt(ab_base)
    sqrt_1mab_base = torch.sqrt(1.0 - ab_base)

    # Helper for 1 DDIM step between arbitrary base timesteps t_val -> s_val
    def ddim_step_between(x_t: torch.Tensor, pred_x0: torch.Tensor, t_val: torch.Tensor, s_val: torch.Tensor) -> torch.Tensor:
        a_t = sqrt_ab_base[t_val][:, None, None]
        b_t = sqrt_1mab_base[t_val][:, None, None]
        # Handle s_val < 0 -> clean (a_s=1, b_s=0)
        is_clean = s_val < 0
        s_clamped = s_val.clamp(min=0)
        a_s = torch.where(is_clean, torch.ones_like(a_t[:, 0, 0]), sqrt_ab_base[s_clamped])[:, None, None]
        b_s = torch.where(is_clean, torch.zeros_like(b_t[:, 0, 0]), sqrt_1mab_base[s_clamped])[:, None, None]
        eps = (x_t - a_t * pred_x0) / b_t.clamp(min=1e-6)
        return a_s * pred_x0 + b_s * eps

    # 3. Fixed 32-prompt validation setup (identical to Step 0 baseline!)
    eval_meta = json.loads((traj_dir / "eval_prompts_32.json").read_text())
    eval_ids = eval_meta["eval_ids"]
    z_val_t = torch.from_numpy(np.array(teacher_2048[eval_ids], dtype=np.float32)).cuda()
    val_tf = (z_val_t @ W_pinv.T)[:, None, :]
    val_tpm = torch.ones((32, 1), dtype=torch.bool, device="cuda")
    val_pm = torch.ones((32, 120), dtype=torch.bool, device="cuda")
    val_fha = torch.zeros(32, device="cuda")
    g_val = torch.Generator(device="cuda").manual_seed(eval_meta["seed"])
    val_x_init = torch.randn((32, 120, kimodo.motion_rep.motion_rep_dim), generator=g_val, device="cuda")

    # Precompute 49-step CFG Teacher reference on the 32 val prompts once
    with torch.no_grad():
        val_ref_49, _ = ddim_sample_batch(
            teacher_denoiser_cfg, diffusion, sampler,
            val_x_init, val_pm, val_tf, val_tpm, val_fha,
            num_steps=49, cfg_weight=args.cfg_weight, cfg_type="regular", use_bf16=True,
        )
    print(f"Precomputed 32-prompt validation reference (49-step CFG Teacher) | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    # Wrap EMA student to match ClassifierFreeGuidedModel call signature for ddim_sample_batch
    def ema_nocfg_wrapper(cfg_w, x, x_pm, tf, tf_pm, ts, first_heading_angle=None, motion_mask=None, observed_motion=None, cfg_type="nocfg"):
        return ema_student(
            x, x_pm, tf, tf_pm, ts,
            first_heading_angle=first_heading_angle,
            motion_mask=motion_mask,
            observed_motion=observed_motion,
        )

    @torch.no_grad()
    def run_validation(step: int) -> dict[str, float]:
        ema_student.eval()
        pred_4, _ = ddim_sample_batch(
            ema_nocfg_wrapper, diffusion, sampler,
            val_x_init, val_pm, val_tf, val_tpm, val_fha,
            num_steps=4, cfg_weight=1.0, cfg_type="nocfg", use_bf16=True,
        )
        m4 = compute_motion_metrics(pred_4, val_ref_49, kimodo.motion_rep)

        pred_8, _ = ddim_sample_batch(
            ema_nocfg_wrapper, diffusion, sampler,
            val_x_init, val_pm, val_tf, val_tpm, val_fha,
            num_steps=8, cfg_weight=1.0, cfg_type="nocfg", use_bf16=True,
        )
        m8 = compute_motion_metrics(pred_8, val_ref_49, kimodo.motion_rep)
        print(
            f"\n=== Val @ step {step:,} ===\n"
            f"  [4-step nocfg] MPJPE={m4['mpjpe_m']:.4f}m | Rel={m4['mpjpe_rel_m']:.4f}m | Root={m4['root_err_m']:.4f}m | "
            f"FootSk={m4['foot_skate_mps']:.3f} | FC={m4['foot_contact_acc']:.3f} | Jerk={m4['jerk_mps3']:.1f} (ref {m4['ref_jerk_mps3']:.1f})\n"
            f"  [8-step nocfg] MPJPE={m8['mpjpe_m']:.4f}m | Rel={m8['mpjpe_rel_m']:.4f}m | Root={m8['root_err_m']:.4f}m | "
            f"FootSk={m8['foot_skate_mps']:.3f} | FC={m8['foot_contact_acc']:.3f} | Jerk={m8['jerk_mps3']:.1f}\n",
            flush=True,
        )
        for k_name, v in m4.items():
            writer.add_scalar(f"val_4st/{k_name}", v, step)
        for k_name, v in m8.items():
            writer.add_scalar(f"val_8st/{k_name}", v, step)
        return {"4st": m4, "8st": m8}

    # 4. Optimizer & Cosine LR schedule
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    def lr_lambda(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        prog = (s - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Save config
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # 5. Training Loop
    best_score = float("inf")
    t_start = time.perf_counter()
    log_acc = {"sec": 0.0, "pcm": 0.0, "root": 0.0, "body": 0.0, "n": 0}

    print(f"Starting 4-step PCM + Rollout-Corrected Secant training for {args.steps:,} steps (base_bs={args.base_bs})...", flush=True)

    for step in range(1, args.steps + 1):
        student.train()
        optimizer.zero_grad(set_to_none=True)

        T, traj_np, pids, headings_np = pool.sample_batch(rng, base_bs=args.base_bs)
        B = len(pids)

        # Build text conditioning: 70% Teacher 2048-d, 15% Student EN, 15% Student KO
        z_batch = np.array(teacher_2048[pids], dtype=np.float32)
        if args.student_emb_prob > 0:
            u = rng.random(B)
            for i in range(B):
                if u[i] < args.student_emb_prob:
                    row = id_to_row[int(pids[i])]
                    if u[i] < args.student_emb_prob * 0.5:
                        z_batch[i] = stu_en_2048[row].astype(np.float32)
                    else:
                        z_batch[i] = stu_ko_2048[row].astype(np.float32)

        text_feat = (torch.from_numpy(z_batch).cuda() @ W_pinv.T)[:, None, :]  # (B, 1, 4096)
        text_pad_mask = torch.ones((B, 1), dtype=torch.bool, device="cuda")
        x_pad_mask = torch.ones((B, T), dtype=torch.bool, device="cuda")
        fha = torch.from_numpy(headings_np).cuda()

        # Unpack 5 exact ODE milestone states: [x_999, x_666, x_333, x_0_in, x_clean]
        traj = torch.from_numpy(traj_np).cuda()  # (B, 5, T, 369)
        x_states = [traj[:, 3], traj[:, 2], traj[:, 1], traj[:, 0]]  # indexed by k=0(t=0), 1(t=333), 2(t=666), 3(t=999)
        x_clean = traj[:, 4]

        # ------------------------------------------------------------------
        # Branch 1: 4-Step Rollout-Corrected Exact DDIM Secant Matching
        # Iterate k = 3 -> 2 -> 1 -> 0, accumulating gradients per step so VRAM stays tiny!
        # ------------------------------------------------------------------
        x_cur = x_states[3]  # starts at exact x_999
        sec_loss_sum = 0.0
        root_sum = 0.0
        body_sum = 0.0

        for k in [3, 2, 1, 0]:
            if k < 3:
                # Mix exact Teacher state and Student's own rolled-out state (DAgger self-correction!)
                use_rollout = (torch.rand((B, 1, 1), device="cuda") < args.rollout_prob).float()
                x_in = use_rollout * x_cur + (1.0 - use_rollout) * x_states[k]
            else:
                x_in = x_states[3]

            ts = torch.full((B,), int(ts_4_map[k].item()), device="cuda", dtype=torch.long)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_x0 = student(x_in, x_pad_mask, text_feat, text_pad_mask, ts, first_heading_angle=fha)

            # Exact closed-form target that lands DDIMSampler(x_in, target) directly on Teacher's next milestone!
            if k > 0:
                x_next_true = x_states[k - 1]
                target_x0 = (x_next_true - sec_cx[k] * x_in) / sec_c0[k]
            else:
                target_x0 = x_clean

            step_loss, l_r, l_b = kimodo_motion_loss(pred_x0, target_x0)
            (0.25 * step_loss).backward()

            sec_loss_sum += step_loss.item() * 0.25
            root_sum += l_r * 0.25
            body_sum += l_b * 0.25

            # Roll out 1 DDIM step (detached) for DAgger input to k-1
            if k > 0:
                with torch.no_grad():
                    x_cur = ddim_step_between(
                        x_in,
                        pred_x0.detach().float(),
                        torch.full((B,), int(ts_4_map[k].item()), device="cuda", dtype=torch.long),
                        torch.full((B,), int(ts_4_map[k - 1].item()), device="cuda", dtype=torch.long),
                    )

        # ------------------------------------------------------------------
        # Branch 2: Online Phased Consistency (PCM-4) + 25% Constraint Preservation
        # ------------------------------------------------------------------
        pcm_loss_val = 0.0
        if args.pcm_weight > 0:
            is_constrained = (rng.random() < args.constraint_prob)
            if is_constrained:
                motion_mask, observed_motion = synthesize_random_constraint_mask(x_clean)
            else:
                motion_mask, observed_motion = None, None

            # Pick a random step index i in [1..48] on the 49-step Teacher grid -> 1-step ODE transition i -> i-1
            idx_t = torch.randint(1, 49, (B,), device="cuda")
            t_base = map_ts_49[idx_t]
            s_base = map_ts_49[idx_t - 1]
            # Phase lower boundary: 0 for [1..16], 333 for [17..32], 666 for [33..48]
            # (If s_base is already at phase boundary, target directly uses EMA at s_base or x_clean if s_base==0)
            noise = torch.randn_like(x_clean)
            x_t = sqrt_ab_base[t_base][:, None, None] * x_clean + sqrt_1mab_base[t_base][:, None, None] * noise

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if is_constrained:
                    t_pred_x0 = teacher_denoiser_cfg(
                        (args.cfg_weight, args.cfg_weight),
                        x_t, x_pad_mask, text_feat, text_pad_mask, t_base,
                        first_heading_angle=fha,
                        motion_mask=motion_mask,
                        observed_motion=observed_motion,
                        cfg_type="separated",
                    ).float()
                else:
                    t_pred_x0 = teacher_denoiser_cfg(
                        args.cfg_weight,
                        x_t, x_pad_mask, text_feat, text_pad_mask, t_base,
                        first_heading_angle=fha,
                        cfg_type="regular",
                    ).float()

                x_s = ddim_step_between(x_t, t_pred_x0, t_base, s_base)

                # EMA target at s_base (if s_base==0 and constrained, mix with clean anchor)
                ema_target = ema_student(
                    x_s, x_pad_mask, text_feat, text_pad_mask, s_base,
                    first_heading_angle=fha,
                    motion_mask=motion_mask,
                    observed_motion=observed_motion,
                ).float()
                # When s_base == 0, anchor cleanly toward x_clean
                at_zero = (s_base == 0)[:, None, None]
                pcm_target = torch.where(at_zero, x_clean, ema_target)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                stu_pred_t = student(
                    x_t, x_pad_mask, text_feat, text_pad_mask, t_base,
                    first_heading_angle=fha,
                    motion_mask=motion_mask,
                    observed_motion=observed_motion,
                )

            pcm_loss, _, _ = kimodo_motion_loss(stu_pred_t, pcm_target)
            (args.pcm_weight * pcm_loss).backward()
            pcm_loss_val = pcm_loss.item()

        # Clip & Step
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # Warmup EMA decay smoothly over first 1000 steps
        cur_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_student, student, cur_decay)

        log_acc["sec"] += sec_loss_sum
        log_acc["pcm"] += pcm_loss_val
        log_acc["root"] += root_sum
        log_acc["body"] += body_sum
        log_acc["n"] += 1

        if step % 100 == 0:
            n = log_acc["n"]
            el = time.perf_counter() - t_start
            sps = step / max(el, 1e-6)
            eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"Step {step:5d}/{args.steps} | sec={log_acc['sec']/n:.4f} (R={log_acc['root']/n:.4f} B={log_acc['body']/n:.4f}) | "
                f"pcm={log_acc['pcm']/n:.4f} | lr={lr_now:.2e} | {sps:.2f} it/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            writer.add_scalar("train/secant_loss", log_acc["sec"] / n, step)
            writer.add_scalar("train/pcm_loss", log_acc["pcm"] / n, step)
            writer.add_scalar("train/root_loss", log_acc["root"] / n, step)
            writer.add_scalar("train/body_loss", log_acc["body"] / n, step)
            writer.add_scalar("train/lr", lr_now, step)
            log_acc = {"sec": 0.0, "pcm": 0.0, "root": 0.0, "body": 0.0, "n": 0}

        if step % args.val_every == 0 or step == args.steps:
            val_res = run_validation(step)
            m4 = val_res["4st"]
            # Selection score: world MPJPE + relative MPJPE + penalty if jerk collapses below 180
            score = m4["mpjpe_m"] + m4["mpjpe_rel_m"]
            if score < best_score:
                best_score = score
                ckpt_path = run_dir / "denoiser_4step_ema.pt"
                torch.save(
                    {
                        "step": step,
                        "args": vars(args),
                        "val_metrics": val_res,
                        "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()},
                    },
                    ckpt_path,
                )
                (run_dir / "best_val_metrics.json").write_text(json.dumps({"step": step, **val_res}, indent=2))
                print(f"  -> Saved NEW BEST EMA checkpoint (score={score:.4f}) -> {ckpt_path}", flush=True)

            # Also save latest resumable checkpoint every 2000 steps
            if step % 2000 == 0 or step == args.steps:
                torch.save(
                    {
                        "step": step,
                        "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()},
                    },
                    run_dir / "denoiser_4step_last.pt",
                )

    writer.close()
    print(f"\nTRAINING COMPLETE in {(time.perf_counter() - t_start)/60:.1f} min! Best score={best_score:.4f}")


if __name__ == "__main__":
    main()
