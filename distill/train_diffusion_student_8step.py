# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (8-Step v2): Fresh First-Principles 8-Step Rollout-Corrected Secant + Velocity/Accel + PCM-8
Distillation starting directly from Official nvidia/Kimodo-SOMA-RP-v1.2 weights (never touched by 4-step!).

Key improvements over 4-step Stage 1:
  1. Exact 50-step -> 8-step subgrid [999, 856, 714, 571, 428, 285, 143, 0] (2.3x finer jumps, preserves multi-cycle actions!)
  2. Rollout-corrected DAgger secant targets (50% on-policy student state, 50% exact ODE state)
  3. Temporal Velocity (1st-diff) + Acceleration (2nd-diff) loss at k=0 to eliminate MSE high-frequency damping
  4. Online 1-step Teacher CFG PCM-8 with 25% constraints + 30% Qwen3-0.6B EN/KO embeddings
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
import torch.nn.functional as F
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


def velocity_accel_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Temporal first- and second-difference MSE (weighted part-wise for root 0:5 and body 5:)."""
    p, t = pred.float(), target.float()
    dp, dt = p[:, 1:] - p[:, :-1], t[:, 1:] - t[:, :-1]
    ddp, ddt = dp[:, 1:] - dp[:, :-1], dt[:, 1:] - dt[:, :-1]
    l_vel = F.mse_loss(dp[..., :5], dt[..., :5]) + 0.5 * F.mse_loss(dp[..., 5:], dt[..., 5:])
    l_acc = F.mse_loss(ddp[..., :5], ddt[..., :5]) + 0.5 * F.mse_loss(ddp[..., 5:], ddt[..., 5:])
    return l_vel, l_acc


def compute_vel_ratio(pred_norm: torch.Tensor, ref_norm: torch.Tensor, motion_rep) -> float:
    with torch.no_grad():
        pj_p = motion_rep.inverse(pred_norm.float(), is_normalized=True, return_numpy=False)["posed_joints"]
        pj_r = motion_rep.inverse(ref_norm.float(), is_normalized=True, return_numpy=False)["posed_joints"]
        vp = torch.linalg.norm(pj_p[:, 1:] - pj_p[:, :-1], dim=-1).mean().item()
        vr = torch.linalg.norm(pj_r[:, 1:] - pj_r[:, :-1], dim=-1).mean().item()
        return vp / max(vr, 1e-6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="kimodo_soma_8step_v2_s1")
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--base_bs", type=int, default=28, help="Batch size at T=120")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=250)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--cfg_weight", type=float, default=2.0)
    parser.add_argument("--pcm_weight", type=float, default=0.5)
    parser.add_argument("--vel_weight", type=float, default=0.35, help="Temporal velocity loss at k=0")
    parser.add_argument("--acc_weight", type=float, default=0.08, help="Temporal accel loss at k=0")
    parser.add_argument("--constraint_prob", type=float, default=0.25)
    parser.add_argument("--student_emb_prob", type=float, default=0.30)
    parser.add_argument("--val_every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026081)
    parser.add_argument("--traj_dir", type=str, default=None)
    parser.add_argument("--init_ckpt", type=str, default=None, help="Optional checkpoint to resume/extend from (e.g. for T=30..300 length extension)")
    parser.add_argument("--boost_extreme_lengths", action="store_true", help="Boost sampling probability for T<=30 and T>=240 buckets")
    parser.add_argument("--student_enc_dir", type=str, default=None)
    parser.add_argument("--emb_cache_20k", type=str, default=None)
    parser.add_argument("--split_mask_npz", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    proj = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    data_dir = proj / "data" / "processed"
    traj_dir = Path(args.traj_dir) if args.traj_dir else (proj / "data" / "diffusion_teacher_8step")
    enc_dir = Path(args.student_enc_dir) if args.student_enc_dir else (proj / "runs" / "qwen3_06b_soma_enko_clean")
    emb_cache_path = Path(args.emb_cache_20k) if args.emb_cache_20k else (traj_dir / "student_emb_cache_clean20k.npz")
    mask_path = Path(args.split_mask_npz) if args.split_mask_npz else (data_dir / "clean_split_mask.npz")

    run_dir = proj / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # 1. Load clean 50->8 trajectory pool & embeddings
    excl_ids = set(np.load(mask_path)["excluded_ids"].astype(int).tolist()) if mask_path.is_file() else None
    pool = BucketedTrajectoryPool(traj_dir, exclude_prompt_ids=excl_ids)
    if args.boost_extreme_lengths:
        w = np.array([2.5 if (b["T"] <= 30 or b["T"] >= 240) else 0.7 for b in pool.buckets], dtype=np.float64)
        pool.probs = w / w.sum()
        print(f"Boosted bucket probs for T={[b['T'] for b in pool.buckets]}: {[round(float(x), 3) for x in pool.probs]}", flush=True)
    soma_proj = torch.load(data_dir / "soma_proj.pt", map_location="cpu", weights_only=True)
    W_pinv = soma_proj["W_pinv"].float().cuda()
    teacher_2048 = np.load(data_dir / "teacher_soma_2048_fp16.npy", mmap_mode="r")

    c20 = np.load(emb_cache_path)
    c20_pids, c20_en, c20_ko = c20["prompt_ids"], c20["z_en"], c20["z_ko"]
    stu_en_map = {int(pid): c20_en[i] for i, pid in enumerate(c20_pids)}
    stu_ko_map = {int(pid): c20_ko[i] for i, pid in enumerate(c20_pids)}

    # 2. Load Teacher (frozen) + Student (FRESH copy of Official Kimodo-SOMA-RP-v1.2!) + EMA
    kimodo = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=DummyEnc())
    teacher = kimodo.denoiser.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = copy.deepcopy(teacher.model).float().cuda().train()
    if args.init_ckpt:
        init_m = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        student.load_state_dict(init_m["state_dict"], strict=True)
        print(f"Initialized Stage 1 student from {args.init_ckpt} (step={init_m.get('step')})", flush=True)
    for p in student.parameters():
        p.requires_grad = True
    ema_student = copy.deepcopy(student).float().eval()
    for p in ema_student.parameters():
        p.requires_grad = False

    diffusion = kimodo.diffusion
    sampler = kimodo.sampler
    motion_rep = kimodo.motion_rep
    D = motion_rep.motion_rep_dim

    # 8-step schedule & exact closed-form DDIM secant coefficients!
    use_ts_8, map_ts_8 = diffusion.space_timesteps(8)
    diffusion.calc_diffusion_vars(use_ts_8)
    ab_8 = diffusion.alphas_cumprod.clone()
    ab_prev_8 = diffusion.alphas_cumprod_prev.clone()
    a_8, b_8 = torch.sqrt(ab_8), torch.sqrt(1.0 - ab_8)
    a_prev_8, b_prev_8 = torch.sqrt(ab_prev_8), torch.sqrt(1.0 - ab_prev_8)
    sec_cx = {k: (b_prev_8[k] / b_8[k]).item() for k in range(7, 0, -1)}
    sec_c0 = {k: (a_prev_8[k] - (b_prev_8[k] * a_8[k] / b_8[k])).item() for k in range(7, 0, -1)}
    ts8_ints = [int(map_ts_8[k].item()) for k in range(8)]  # [0, 143, 285, 428, 571, 714, 856, 999]
    print(f"Fresh 8-step Stage 1 schedule: {ts8_ints}", flush=True)

    _, map_ts_50 = diffusion.space_timesteps(50)
    ab_base = diffusion.alphas_cumprod_base.clone()
    sa_base = torch.sqrt(ab_base)
    sb_base = torch.sqrt(1.0 - ab_base)

    def ddim_step_int(x_t: torch.Tensor, p0: torch.Tensor, t_i: int, s_i: int) -> torch.Tensor:
        eps = (x_t - sa_base[t_i] * p0) / sb_base[t_i].clamp(min=1e-6)
        return sa_base[s_i] * p0 + sb_base[s_i] * eps

    def ddim_step_vec(x_t: torch.Tensor, p0: torch.Tensor, t_v: torch.Tensor, s_v: torch.Tensor) -> torch.Tensor:
        a_t, b_t = sa_base[t_v][:, None, None], sb_base[t_v][:, None, None]
        eps = (x_t - a_t * p0) / b_t.clamp(min=1e-6)
        return sa_base[s_v][:, None, None] * p0 + sb_base[s_v][:, None, None] * eps

    # 3. Fixed 32 held-out clean validation set (T=120)
    val_ids = np.load(mask_path)["val_ids"].astype(int)[:32]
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

    # Also validate long T=240 (16 prompts) to verify zero length-extrapolation explosions!
    val_pm_240 = torch.ones((16, 240), dtype=torch.bool, device="cuda")
    val_tpm_240 = torch.ones((16, 1), dtype=torch.bool, device="cuda")
    val_fha_240 = torch.zeros(16, device="cuda")
    val_x_init_240 = torch.randn((16, 240, D), generator=torch.Generator(device="cuda").manual_seed(9998), device="cuda")

    with torch.no_grad():
        val_ref_50, _ = ddim_sample_batch(
            teacher, diffusion, sampler, val_x_init, val_pm, val_tf_t, val_tpm, val_fha,
            num_steps=50, cfg_weight=args.cfg_weight, cfg_type="regular", use_bf16=True,
        )
        val_ref_240, _ = ddim_sample_batch(
            teacher, diffusion, sampler, val_x_init_240, val_pm_240, val_tf_t[:16], val_tpm_240, val_fha_240,
            num_steps=50, cfg_weight=args.cfg_weight, cfg_type="regular", use_bf16=True,
        )

    def ema_wrap(cfg_w, x, x_pm, tf, tf_pm, ts, first_heading_angle=None, motion_mask=None, observed_motion=None, cfg_type="nocfg"):
        return ema_student(x, x_pm, tf, tf_pm, ts, first_heading_angle=first_heading_angle, motion_mask=motion_mask, observed_motion=observed_motion)

    @torch.no_grad()
    def run_val(step: int) -> dict[str, dict[str, float]]:
        ema_student.eval()
        res = {}
        for tag, tf_cur in [("8st_T", val_tf_t), ("8st_EN", val_tf_en), ("8st_KO", val_tf_ko)]:
            pred, _ = ddim_sample_batch(
                ema_wrap, diffusion, sampler, val_x_init, val_pm, tf_cur, val_tpm, val_fha,
                num_steps=8, cfg_weight=1.0, cfg_type="nocfg", use_bf16=True,
            )
            m = compute_motion_metrics(pred, val_ref_50, motion_rep)
            m["vel_ratio"] = compute_vel_ratio(pred, val_ref_50, motion_rep)
            m["jerk_ratio"] = m["jerk_mps3"] / max(m["ref_jerk_mps3"], 1e-6)
            res[tag] = m
            for k_n, v in m.items():
                writer.add_scalar(f"val_{tag}/{k_n}", v, step)
        pred_240, _ = ddim_sample_batch(
            ema_wrap, diffusion, sampler, val_x_init_240, val_pm_240, val_tf_t[:16], val_tpm_240, val_fha_240,
            num_steps=8, cfg_weight=1.0, cfg_type="nocfg", use_bf16=True,
        )
        m240 = compute_motion_metrics(pred_240, val_ref_240, motion_rep)
        m240["vel_ratio"] = compute_vel_ratio(pred_240, val_ref_240, motion_rep)
        m240["jerk_ratio"] = m240["jerk_mps3"] / max(m240["ref_jerk_mps3"], 1e-6)
        res["8st_240"] = m240
        print(f"\n=== Stage 1 (8-Step v2) Val @ step {step:,} ===", flush=True)
        for tag in ["8st_T", "8st_EN", "8st_KO", "8st_240"]:
            m = res[tag]
            print(
                f"  [{tag:<7s}] MPJPE={m['mpjpe_m']:.4f}m | Rel={m['mpjpe_rel_m']:.4f}m | Root={m['root_err_m']:.4f}m | "
                f"FootSk={m['foot_skate_mps']:.3f} | FC={m['foot_contact_acc']:.3f} | "
                f"Jerk={m['jerk_mps3']:.1f} ({m['jerk_ratio']:.2f}x) | Vel={m['vel_ratio']:.2f}x",
                flush=True,
            )
        print("", flush=True)
        return res

    # 4. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    def lr_lambda(s: int) -> float:
        if s < args.warmup_steps:
            return float(s + 1) / float(max(1, args.warmup_steps))
        prog = (s - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = float("inf")
    t_start = time.perf_counter()
    log = {"sec": 0.0, "vel": 0.0, "pcm": 0.0, "n": 0}
    print(f"Starting Fresh 8-Step Stage 1 Secant + Vel/Acc + PCM-8 for {args.steps:,} steps...", flush=True)

    for step in range(1, args.steps + 1):
        student.train()
        optimizer.zero_grad(set_to_none=True)

        T, traj_np, pids, headings = pool.sample_batch(rng, base_bs=args.base_bs)
        B = len(pids)
        z = np.array(teacher_2048[pids], dtype=np.float32)
        u = rng.random(B)
        for i in range(B):
            if u[i] < args.student_emb_prob:
                pid_i = int(pids[i])
                z[i] = (stu_en_map[pid_i] if u[i] < args.student_emb_prob * 0.5 else stu_ko_map[pid_i]).astype(np.float32)

        tf = (torch.from_numpy(z).cuda() @ W_pinv.T)[:, None, :]
        tpm = torch.ones((B, 1), dtype=torch.bool, device="cuda")
        pm = torch.ones((B, T), dtype=torch.bool, device="cuda")
        fha = torch.from_numpy(headings).cuda()

        # traj_np: (B, 9, T, D) = [x_999, x_856, x_714, x_571, x_428, x_285, x_143, x_0, x_clean]
        traj = torch.from_numpy(traj_np).cuda()
        # Index by k = 0..7 -> [x_0, x_143, x_285, x_428, x_571, x_714, x_856, x_999]
        x_states = [traj[:, 7 - k] for k in range(8)]
        x_clean = traj[:, 8]

        # 1) Exact 8-step Rollout-Corrected Secant Loss across k = 7..0!
        # Subsample 4 steps per iteration (ALWAYS including k=0 + 3 random steps in 1..7) after rolling full 8-step DAgger prefix
        # Actually with per-step backward we can supervise ALL 8 steps cheaply with constant memory!
        use_dagger = (step > 400) and (rng.random() < 0.5)
        x_cur = x_states[7]
        sec_acc = 0.0
        vel_val = 0.0
        for k in range(7, -1, -1):
            x_in = x_cur if use_dagger else x_states[k]
            ts_k = torch.full((B,), ts8_ints[k], device="cuda", dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_k = student(x_in, pm, tf, tpm, ts_k, first_heading_angle=fha)

            if k > 0:
                tgt_k = (x_states[k - 1] - sec_cx[k] * x_in) / sec_c0[k]
                l_k, _, _ = kimodo_motion_loss(pred_k, tgt_k)
                (0.125 * l_k).backward()
                sec_acc += l_k.item() * 0.125
                if use_dagger:
                    with torch.no_grad():
                        x_cur = ddim_step_int(x_in, pred_k.detach().float(), ts8_ints[k], ts8_ints[k - 1])
            else:
                # Final clean prediction k=0: motion MSE + temporal velocity/acceleration sharpness!
                l_k, _, _ = kimodo_motion_loss(pred_k, x_clean)
                l_vel, l_acc = velocity_accel_loss(pred_k, x_clean)
                (0.25 * l_k + args.vel_weight * l_vel + args.acc_weight * l_acc).backward()
                sec_acc += l_k.item() * 0.125
                vel_val = l_vel.item()

        # 2) Online 1-step Teacher CFG PCM-8 (with 25% constraints!)
        pcm_val = 0.0
        if args.pcm_weight > 0:
            idx_t = torch.randint(1, 50, (B,), device="cuda")
            t_b = map_ts_50[idx_t]
            s_b = map_ts_50[idx_t - 1]
            x_tb = sa_base[t_b][:, None, None] * x_clean + sb_base[t_b][:, None, None] * torch.randn_like(x_clean)
            do_cons = rng.random() < args.constraint_prob
            if do_cons:
                m_mask, obs_m = synthesize_random_constraint_mask(x_clean)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_p0 = teacher(
                        (args.cfg_weight, args.cfg_weight), x_tb, pm, tf, tpm, t_b,
                        first_heading_angle=fha, motion_mask=m_mask, observed_motion=obs_m, cfg_type="separated",
                    ).float()
                    x_sb = ddim_step_vec(x_tb, t_p0, t_b, s_b)
                    ema_p = ema_student(x_sb, pm, tf, tpm, s_b, first_heading_angle=fha, motion_mask=m_mask, observed_motion=obs_m).float()
                    pcm_tgt = torch.where((s_b == 0)[:, None, None], x_clean, ema_p)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    stu_p = student(x_tb, pm, tf, tpm, t_b, first_heading_angle=fha, motion_mask=m_mask, observed_motion=obs_m)
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_p0 = teacher(args.cfg_weight, x_tb, pm, tf, tpm, t_b, first_heading_angle=fha, cfg_type="regular").float()
                    x_sb = ddim_step_vec(x_tb, t_p0, t_b, s_b)
                    ema_p = ema_student(x_sb, pm, tf, tpm, s_b, first_heading_angle=fha).float()
                    pcm_tgt = torch.where((s_b == 0)[:, None, None], x_clean, ema_p)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    stu_p = student(x_tb, pm, tf, tpm, t_b, first_heading_angle=fha)

            l_pcm, _, _ = kimodo_motion_loss(stu_p, pcm_tgt)
            (args.pcm_weight * l_pcm).backward()
            pcm_val = l_pcm.item()

        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema_student, student, min(args.ema_decay, (1.0 + step) / (15.0 + step)))

        log["sec"] += sec_acc
        log["vel"] += vel_val
        log["pcm"] += pcm_val
        log["n"] += 1

        if step % 50 == 0:
            n = log["n"]
            el = time.perf_counter() - t_start
            sps = step / max(el, 1e-6)
            eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
            print(
                f"Step {step:4d}/{args.steps} | sec={log['sec']/n:.4f} | vel={log['vel']/n:.4f} | pcm={log['pcm']/n:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {sps:.2f} it/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            writer.add_scalar("train/secant_loss", log["sec"] / n, step)
            writer.add_scalar("train/vel_loss", log["vel"] / n, step)
            writer.add_scalar("train/pcm_loss", log["pcm"] / n, step)
            log = {"sec": 0.0, "vel": 0.0, "pcm": 0.0, "n": 0}

        if step % args.val_every == 0 or step == args.steps:
            vres = run_val(step)
            m8 = vres["8st_T"]
            m240 = vres["8st_240"]
            score = 0.6 * (m8["mpjpe_m"] + m8["mpjpe_rel_m"]) + 0.4 * (m240["mpjpe_m"] + m240["mpjpe_rel_m"]) + abs(m8["vel_ratio"] - 1.0) * 0.05
            if score < best_score:
                best_score = score
                best_p = run_dir / "denoiser_8step_ema.pt"
                torch.save(
                    {
                        "step": step,
                        "args": vars(args),
                        "val_metrics": vres,
                        "state_dict": {k: v.cpu() for k, v in ema_student.state_dict().items()},
                    },
                    best_p,
                )
                (run_dir / "best_val_metrics.json").write_text(json.dumps({"step": step, "score": score, **vres}, indent=2))
                print(f"  -> Saved NEW BEST 8-step Stage 1 EMA (score={score:.4f}) -> {best_p}", flush=True)

    writer.close()
    print(f"\nSTAGE 1 (8-STEP V2) COMPLETE in {(time.perf_counter()-t_start)/60:.1f} min! Best score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
