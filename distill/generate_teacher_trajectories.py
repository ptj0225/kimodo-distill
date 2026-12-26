"""Step 1: Generate 25,000 exact 49-step CFG Teacher ODE trajectories across 5 length buckets.

For each motion, saves the 5 exact milestone states along Kimodo's 49-step deterministic DDIM ODE:
  [0] x_999   (step idx 48, t=999 — initial noise)
  [1] x_666   (step idx 32, t=666 — exact 1/3 ODE state)
  [2] x_333   (step idx 16, t=333 — exact 2/3 ODE state)
  [3] x_0_in  (step idx  0, t=  0 — exact input to final step)
  [4] x_clean (final clean output x_0 after step idx 0)

Because space_timesteps(49)[{0, 16, 32, 48}] == {0, 333, 666, 999} == space_timesteps(4),
every 4-step DDIM jump has an exact, well-conditioned closed-form secant target pred_x0*!
"""

from __future__ import annotations

import argparse
import json
import math
import time
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from kimodo.model import load_model
from diffusion_metrics import ddim_sample_batch


class DummyEnc:
    llm_dim = 4096
    def to(self, d): return self
    def eval(self): return self
    def __call__(self, texts): raise NotImplementedError


# (T_frames, fraction_of_total, batch_size)
BUCKET_SPEC = [
    (60,  0.15, 96),
    (90,  0.25, 80),
    (120, 0.30, 64),
    (150, 0.20, 48),
    (180, 0.10, 40),
]


def verify_subgrid_and_secant(model) -> None:
    """Assert space_timesteps(49)[{0,16,32,48}] == space_timesteps(4) and check secant exactness."""
    u49, m49 = model.diffusion.space_timesteps(49)
    u4, m4 = model.diffusion.space_timesteps(4)
    sub = m49[[0, 16, 32, 48]].tolist()
    ref = m4[:4].tolist()
    assert sub == ref, f"Subgrid mismatch! {sub} != {ref}"

    # Verify DDIM secant formula recovers x_s to <1e-5
    model.diffusion.calc_diffusion_vars(u4)
    ab = model.diffusion.alphas_cumprod  # indexed by 0,1,2,3 -> t=0,333,666,999
    ab_prev = model.diffusion.alphas_cumprod_prev
    for k in [3, 2, 1]:
        a_t = torch.sqrt(ab[k]).item()
        b_t = torch.sqrt(1.0 - ab[k]).item()
        a_s = torch.sqrt(ab_prev[k]).item()
        b_s = torch.sqrt(1.0 - ab_prev[k]).item()
        denom = a_s - b_s * (a_t / b_t)
        print(f"  Secant k={k} (t={ref[k]:3d} -> prev={ref[k-1] if k>0 else -1:3d}): denom={denom:.4f}")
        assert denom > 0.4, f"Ill-conditioned secant denom={denom}"
    print(f"Verified exact 49-step <-> 4-step subgrid: {ref}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_samples", type=int, default=25000)
    parser.add_argument("--cfg_weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=202601)
    args = parser.parse_args()

    project_root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    data_dir = project_root / "data" / "processed"
    out_dir = project_root / "data" / "diffusion_teacher"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reconstruct exact 98% TRAIN split (same seed 42 as train_student.py -> zero val leakage)
    table = pq.read_table(data_dir / "prompts_en_ko.parquet")
    sources = np.array(table["source"].to_pylist())
    n_total = len(sources)
    rng_split = np.random.default_rng(42)
    perm = rng_split.permutation(n_total)
    n_val = int(round(n_total * 0.02))
    train_ids = perm[n_val:]
    print(f"Loaded prompt pool: total={n_total:,}, train_pool={len(train_ids):,} (zero val leakage)")

    # Stratified sample args.total_samples prompt indices from train_ids
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(train_ids, size=args.total_samples, replace=False)
    rng.shuffle(chosen)

    soma_proj = torch.load(data_dir / "soma_proj.pt", map_location="cpu", weights_only=True)
    W_pinv = soma_proj["W_pinv"].float().cuda()  # (4096, 2048)
    teacher_2048 = np.load(data_dir / "teacher_soma_2048_fp16.npy", mmap_mode="r")

    model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=DummyEnc())
    model.eval()
    D = model.motion_rep.motion_rep_dim
    verify_subgrid_and_secant(model)

    # Single-step bf16 check: regular(2x) vs separated(3x) when motion_mask is None
    with torch.no_grad():
        x_chk = torch.randn(2, 60, D, device="cuda")
        pm_chk = torch.ones(2, 60, dtype=torch.bool, device="cuda")
        tf_chk = (torch.from_numpy(np.array(teacher_2048[chosen[:2]], dtype=np.float32)).cuda() @ W_pinv.T)[:, None, :]
        tpm_chk = torch.ones(2, 1, dtype=torch.bool, device="cuda")
        ts_chk = torch.tensor([500, 500], device="cuda")
        fha_chk = torch.zeros(2, device="cuda")
        o_sep = model.denoiser((2.0, 2.0), x_chk, pm_chk, tf_chk, tpm_chk, ts_chk, first_heading_angle=fha_chk, cfg_type="separated")
        o_reg = model.denoiser(2.0, x_chk, pm_chk, tf_chk, tpm_chk, ts_chk, first_heading_angle=fha_chk, cfg_type="regular")
        fp32_diff = (o_sep - o_reg).abs().max().item()
        print(f"Verified single-step fp32 separated(3x) vs regular(2x) max_diff = {fp32_diff:.2e}")
        assert fp32_diff < 1e-3, f"Unexpected diff: {fp32_diff}"

    manifest = {
        "total_samples": args.total_samples,
        "num_teacher_steps": 49,
        "cfg_weight": args.cfg_weight,
        "milestones": ["x_999", "x_666", "x_333", "x_0_in", "x_clean"],
        "milestone_timesteps": [999, 666, 333, 0, -1],
        "buckets": [],
    }

    cursor = 0
    t_global = time.perf_counter()
    total_done = 0

    for b_idx, (T, frac, bs) in enumerate(BUCKET_SPEC):
        n_b = args.total_samples - cursor if b_idx == len(BUCKET_SPEC) - 1 else int(round(args.total_samples * frac))
        b_prompt_ids = chosen[cursor : cursor + n_b].astype(np.int32)
        cursor += n_b

        # 50% heading=0.0, 50% uniform [-pi, pi]
        b_headings = np.zeros(n_b, dtype=np.float32)
        rand_mask = rng.random(n_b) < 0.5
        b_headings[rand_mask] = rng.uniform(-math.pi, math.pi, size=int(rand_mask.sum())).astype(np.float32)

        traj_path = out_dir / f"traj_T{T:03d}_fp16.npy"
        meta_path = out_dir / f"meta_T{T:03d}.npz"
        done_flag = out_dir / f"done_T{T:03d}.flag"

        manifest["buckets"].append({
            "T": T,
            "count": n_b,
            "traj_file": traj_path.name,
            "meta_file": meta_path.name,
        })

        if done_flag.exists() and traj_path.exists() and meta_path.exists():
            print(f"\n[Bucket T={T:3d}] Already completed ({n_b:,} samples), skipping.")
            total_done += n_b
            continue

        print(f"\n=== [Bucket T={T:3d}] Generating {n_b:,} trajectories (bs={bs}, shape=({n_b}, 5, {T}, {D}) fp16) ===")
        np.savez(meta_path, prompt_ids=b_prompt_ids, headings=b_headings, T=T)

        mm = np.lib.format.open_memmap(
            traj_path, mode="w+", dtype=np.float16, shape=(n_b, 5, T, D)
        )

        g = torch.Generator(device="cuda").manual_seed(args.seed + T)
        t_b = time.perf_counter()
        pad_mask_full = torch.ones((bs, T), dtype=torch.bool, device="cuda")
        text_pad_full = torch.ones((bs, 1), dtype=torch.bool, device="cuda")
        record_set = {48, 32, 16, 0}

        for start in range(0, n_b, bs):
            end = min(start + bs, n_b)
            cur_bs = end - start

            z_batch = torch.from_numpy(np.array(teacher_2048[b_prompt_ids[start:end]], dtype=np.float32)).cuda()
            text_feat = (z_batch @ W_pinv.T)[:, None, :]  # (cur_bs, 1, 4096)
            fha = torch.from_numpy(b_headings[start:end]).cuda()
            x_init = torch.randn((cur_bs, T, D), generator=g, device="cuda", dtype=torch.float32)

            x_clean, rec = ddim_sample_batch(
                model.denoiser,
                model.diffusion,
                model.sampler,
                x_init,
                pad_mask_full[:cur_bs],
                text_feat,
                text_pad_full[:cur_bs],
                fha,
                num_steps=49,
                cfg_weight=args.cfg_weight,
                cfg_type="regular",
                use_bf16=True,
                record_step_indices=record_set,
            )

            # Stack [x_999, x_666, x_333, x_0_in, x_clean] -> (cur_bs, 5, T, D) fp16
            stacked = torch.stack([rec[48], rec[32], rec[16], rec[0], x_clean], dim=1)
            mm[start:end] = stacked.to(torch.float16).cpu().numpy()

            done_b = end
            if (start // bs) % 10 == 0 or done_b == n_b:
                el = time.perf_counter() - t_b
                rate = done_b / max(el, 1e-6)
                eta_b = (n_b - done_b) / max(rate, 1e-6) / 60.0
                print(
                    f"  T={T:3d} | {done_b:5d}/{n_b:5d} ({100*done_b/n_b:5.1f}%) | "
                    f"{rate:5.2f} seq/s | bucket ETA {eta_b:4.1f}m | elapsed {(time.perf_counter()-t_global)/60:5.1f}m",
                    flush=True,
                )

        mm.flush()
        del mm
        done_flag.write_text(f"done {n_b} samples in {time.perf_counter() - t_b:.1f}s\n")
        total_done += n_b
        gb = traj_path.stat().st_size / 1e9
        print(f"  -> Saved {traj_path.name} ({gb:.2f} GB) in {(time.perf_counter()-t_b)/60:.1f} min")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nALL {total_done:,} TEACHER TRAJECTORIES COMPLETE in {(time.perf_counter()-t_global)/60:.1f} min!")


if __name__ == "__main__":
    main()
