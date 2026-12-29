# SPDX-License-Identifier: Apache-2.0
"""Stage 0 (8-Step v2): Generate 20,000 zero-leakage exact 50-step CFG Teacher ODE trajectories
recording all 9 exact 8-step subgrid milestones:
  [0] x_999 (step 49, t=999)
  [1] x_856 (step 42, t=856)
  [2] x_714 (step 35, t=714)
  [3] x_571 (step 28, t=571)
  [4] x_428 (step 21, t=428)
  [5] x_285 (step 14, t=285)
  [6] x_143 (step  7, t=143)
  [7] x_0   (step  0, t=  0)
  [8] x_clean (final clean output after step 0)

Also precomputes Qwen3-0.6B EN+KO embeddings for these 20,000 clean prompts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from diffusion_metrics import ddim_sample_batch
from kimodo.model import load_model
from student_model import DistilledSOMAEncoder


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

SUBGRID_INDICES = [49, 42, 35, 28, 21, 14, 7, 0]  # descending t: 999 -> 0


def verify_8step_subgrid(model) -> list[int]:
    u50, m50 = model.diffusion.space_timesteps(50)
    u8, m8 = model.diffusion.space_timesteps(8)
    sub = [int(m50[i].item()) for i in reversed(SUBGRID_INDICES)]  # ascending 0..999
    ref = [int(m8[k].item()) for k in range(8)]
    assert sub == ref, f"Subgrid mismatch! {sub} != {ref}"

    model.diffusion.calc_diffusion_vars(u8)
    ab = model.diffusion.alphas_cumprod
    ab_prev = model.diffusion.alphas_cumprod_prev
    for k in range(7, 0, -1):
        a_t, b_t = torch.sqrt(ab[k]).item(), torch.sqrt(1.0 - ab[k]).item()
        a_s, b_s = torch.sqrt(ab_prev[k]).item(), torch.sqrt(1.0 - ab_prev[k]).item()
        denom = a_s - b_s * (a_t / b_t)
        assert denom > 0.2, f"Ill-conditioned secant denom={denom} at k={k}"
    print(f"Verified exact 50-step <-> 8-step subgrid: {ref}", flush=True)
    return ref


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_samples", type=int, default=20000)
    parser.add_argument("--cfg_weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=202608)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--student_enc_dir", type=str, default=None)
    args = parser.parse_args()

    proj = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    data_dir = proj / "data" / "processed"
    out_dir = Path(args.out_dir) if args.out_dir else (proj / "data" / "diffusion_teacher_8step")
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_dir = Path(args.student_enc_dir) if args.student_enc_dir else (proj / "runs" / "qwen3_06b_soma_enko_clean")

    # Strictly sample from 0.00% leakage clean train_ids!
    mask_npz = np.load(data_dir / "clean_split_mask.npz")
    train_ids = mask_npz["train_ids"].astype(np.int32)
    excluded_set = set(mask_npz["excluded_ids"].astype(int).tolist())
    print(f"Clean train pool: {len(train_ids):,} prompts (excluded={len(excluded_set):,}, 0.00% test_content leak)", flush=True)

    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(train_ids, size=args.total_samples, replace=False)
    rng.shuffle(chosen)
    assert not any(int(p) in excluded_set for p in chosen), "Leakage assertion failed!"

    # Precompute clean Qwen3-0.6B EN/KO embedding cache for chosen 20k prompts (fast ~10s)
    emb_cache_path = out_dir / "student_emb_cache_clean20k.npz"
    if not emb_cache_path.exists():
        print(f"Precomputing Qwen3-0.6B EN/KO embeddings for {len(chosen):,} clean prompts...", flush=True)
        table = pq.read_table(data_dir / "prompts_en_ko.parquet")
        en_all = table["text_en"].to_pylist()
        ko_all = table["text_ko"].to_pylist()
        ko_ok = table["ko_ok"].to_pylist()
        uniq_ids = np.unique(chosen)
        en_texts = [en_all[i] for i in uniq_ids]
        ko_texts = [ko_all[i] if ko_ok[i] else en_all[i] for i in uniq_ids]
        enc = DistilledSOMAEncoder(
            checkpoint_dir=enc_dir,
            device="cuda",
            dtype="bfloat16",
            cache_dir=os.environ.get("STUDENT_CACHE_DIR"),
        )
        z_en = enc.encode_2048(en_texts, batch_size=256).to(torch.float16).cpu().numpy()
        z_ko = enc.encode_2048(ko_texts, batch_size=256).to(torch.float16).cpu().numpy()
        np.savez(emb_cache_path, prompt_ids=uniq_ids.astype(np.int32), z_en=z_en, z_ko=z_ko)
        del enc
        torch.cuda.empty_cache()
        print(f"Saved clean 20k student embedding cache -> {emb_cache_path}", flush=True)

    soma_proj = torch.load(data_dir / "soma_proj.pt", map_location="cpu", weights_only=True)
    W_pinv = soma_proj["W_pinv"].float().cuda()
    teacher_2048 = np.load(data_dir / "teacher_soma_2048_fp16.npy", mmap_mode="r")

    model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=DummyEnc())
    model.eval()
    D = model.motion_rep.motion_rep_dim
    ref_ts = verify_8step_subgrid(model)

    manifest = {
        "total_samples": args.total_samples,
        "num_teacher_steps": 50,
        "num_student_steps": 8,
        "cfg_weight": args.cfg_weight,
        "milestone_timesteps": list(reversed(ref_ts)) + [-1],
        "zero_leakage": True,
        "buckets": [],
    }

    cursor = 0
    t_global = time.perf_counter()
    total_done = 0
    record_set = set(SUBGRID_INDICES)

    for b_idx, (T, frac, bs) in enumerate(BUCKET_SPEC):
        n_b = args.total_samples - cursor if b_idx == len(BUCKET_SPEC) - 1 else int(round(args.total_samples * frac))
        b_prompt_ids = chosen[cursor : cursor + n_b].astype(np.int32)
        cursor += n_b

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
            print(f"\n[Bucket T={T:3d}] Already completed ({n_b:,} samples), skipping.", flush=True)
            total_done += n_b
            continue

        print(f"\n=== [Bucket T={T:3d}] Generating {n_b:,} exact 50->8 trajectories (bs={bs}, shape=({n_b}, 9, {T}, {D})) ===", flush=True)
        np.savez(meta_path, prompt_ids=b_prompt_ids, headings=b_headings, T=T)
        mm = np.lib.format.open_memmap(traj_path, mode="w+", dtype=np.float16, shape=(n_b, 9, T, D))

        g = torch.Generator(device="cuda").manual_seed(args.seed + T)
        t_b = time.perf_counter()
        pad_mask_full = torch.ones((bs, T), dtype=torch.bool, device="cuda")
        text_pad_full = torch.ones((bs, 1), dtype=torch.bool, device="cuda")

        for start in range(0, n_b, bs):
            end = min(start + bs, n_b)
            cur_bs = end - start

            z_batch = torch.from_numpy(np.array(teacher_2048[b_prompt_ids[start:end]], dtype=np.float32)).cuda()
            text_feat = (z_batch @ W_pinv.T)[:, None, :]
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
                num_steps=50,
                cfg_weight=args.cfg_weight,
                cfg_type="regular",
                use_bf16=True,
                record_step_indices=record_set,
            )

            # Stack [x_999, x_856, x_714, x_571, x_428, x_285, x_143, x_0, x_clean] -> (cur_bs, 9, T, D)
            stacked = torch.stack([rec[idx] for idx in SUBGRID_INDICES] + [x_clean], dim=1)
            mm[start:end] = stacked.to(torch.float16).cpu().numpy()

            if (start // bs) % 10 == 0 or end == n_b:
                el = time.perf_counter() - t_b
                rate = end / max(el, 1e-6)
                eta_b = (n_b - end) / max(rate, 1e-6) / 60.0
                print(
                    f"  T={T:3d} | {end:5d}/{n_b:5d} ({100*end/n_b:5.1f}%) | "
                    f"{rate:5.2f} seq/s | bucket ETA {eta_b:4.1f}m | elapsed {(time.perf_counter()-t_global)/60:5.1f}m",
                    flush=True,
                )

        mm.flush()
        del mm
        done_flag.write_text(f"done {n_b} samples in {time.perf_counter() - t_b:.1f}s\n")
        total_done += n_b
        print(f"  -> Saved {traj_path.name} ({traj_path.stat().st_size/1e9:.2f} GB) in {(time.perf_counter()-t_b)/60:.1f} min", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nALL {total_done:,} EXACT 50->8 TEACHER TRAJECTORIES COMPLETE in {(time.perf_counter()-t_global)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
