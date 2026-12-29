# SPDX-License-Identifier: Apache-2.0
"""Stage 0b: Extend clean 8-step 50->8 Teacher ODE trajectory pool to full Official Benchmark
length range T in [30, 60, 90, 120, 150, 180, 240, 300] (0.00% test_content leakage).

Adds 5,000 exact 50->8 trajectories (T=30: 1,500, T=240: 2,000, T=300: 1,500) to the existing
20,000 trajectories in data/diffusion_teacher_8step/, updates manifest.json, and builds
student_emb_cache_clean25k.npz covering all 25,000 clean prompts.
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
from generate_teacher_trajectories_8step import DummyEnc, SUBGRID_INDICES, verify_8step_subgrid

EXTRA_BUCKETS = [
    (30,  1500, 128),
    (240, 2000, 32),
    (300, 1500, 24),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg_weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2026089)
    parser.add_argument("--out_dir", type=str, default="data/diffusion_teacher_8step")
    parser.add_argument("--student_enc_dir", type=str, default="runs/qwen3_06b_soma_enko_clean")
    args = parser.parse_args()

    proj = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    data_dir = proj / "data" / "processed"
    out_dir = Path(args.out_dir)
    enc_dir = Path(args.student_enc_dir)

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    existing_Ts = {int(b["T"]) for b in manifest["buckets"]}

    # Gather already-used prompt IDs so we draw fresh non-overlapping clean train IDs
    used_pids: set[int] = set()
    for b in manifest["buckets"]:
        meta = np.load(out_dir / b["meta_file"])
        used_pids.update(meta["prompt_ids"].astype(int).tolist())

    mask_npz = np.load(data_dir / "clean_split_mask.npz")
    train_ids = mask_npz["train_ids"].astype(np.int32)
    excluded_set = set(mask_npz["excluded_ids"].astype(int).tolist())
    avail_ids = np.array([p for p in train_ids if int(p) not in used_pids], dtype=np.int32)
    print(f"Existing buckets: {sorted(existing_Ts)} ({len(used_pids):,} prompts) | Fresh clean pool: {len(avail_ids):,}", flush=True)

    need_total = sum(cnt for _, cnt, _ in EXTRA_BUCKETS)
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(avail_ids, size=need_total, replace=False)
    rng.shuffle(chosen)
    assert not any(int(p) in excluded_set for p in chosen), "Leakage assertion failed!"

    soma_proj = torch.load(data_dir / "soma_proj.pt", map_location="cpu", weights_only=True)
    W_pinv = soma_proj["W_pinv"].float().cuda()
    teacher_2048 = np.load(data_dir / "teacher_soma_2048_fp16.npy", mmap_mode="r")

    model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=DummyEnc())
    model.eval()
    D = model.motion_rep.motion_rep_dim
    verify_8step_subgrid(model)

    record_set = set(SUBGRID_INDICES)
    cursor = 0
    t_global = time.perf_counter()

    for T, n_b, bs in EXTRA_BUCKETS:
        b_pids = chosen[cursor : cursor + n_b].astype(np.int32)
        cursor += n_b

        b_headings = np.zeros(n_b, dtype=np.float32)
        rand_mask = rng.random(n_b) < 0.5
        b_headings[rand_mask] = rng.uniform(-math.pi, math.pi, size=int(rand_mask.sum())).astype(np.float32)

        traj_path = out_dir / f"traj_T{T:03d}_fp16.npy"
        meta_path = out_dir / f"meta_T{T:03d}.npz"
        done_flag = out_dir / f"done_T{T:03d}.flag"

        if T not in existing_Ts:
            manifest["buckets"].append({
                "T": T,
                "count": n_b,
                "traj_file": traj_path.name,
                "meta_file": meta_path.name,
            })
            existing_Ts.add(T)

        if done_flag.exists() and traj_path.exists() and meta_path.exists():
            print(f"[Bucket T={T:3d}] Already completed ({n_b:,}), skipping.", flush=True)
            continue

        print(f"\n=== [Bucket T={T:3d}] Generating {n_b:,} exact 50->8 trajectories (bs={bs}, shape=({n_b}, 9, {T}, {D})) ===", flush=True)
        np.savez(meta_path, prompt_ids=b_pids, headings=b_headings, T=T)
        mm = np.lib.format.open_memmap(traj_path, mode="w+", dtype=np.float16, shape=(n_b, 9, T, D))

        g = torch.Generator(device="cuda").manual_seed(args.seed + T)
        t_b = time.perf_counter()
        pad_mask_full = torch.ones((bs, T), dtype=torch.bool, device="cuda")
        text_pad_full = torch.ones((bs, 1), dtype=torch.bool, device="cuda")

        for start in range(0, n_b, bs):
            end = min(start + bs, n_b)
            B = end - start
            z = torch.from_numpy(np.array(teacher_2048[b_pids[start:end]], dtype=np.float32)).cuda()
            tf = (z @ W_pinv.T)[:, None, :]
            fha = torch.from_numpy(b_headings[start:end]).cuda()
            x_init = torch.randn((B, T, D), generator=g, device="cuda", dtype=torch.float32)

            x_clean, rec = ddim_sample_batch(
                model.denoiser,
                model.diffusion,
                model.sampler,
                x_init,
                pad_mask_full[:B],
                tf,
                text_pad_full[:B],
                fha,
                num_steps=50,
                cfg_weight=args.cfg_weight,
                cfg_type="regular",
                use_bf16=True,
                record_step_indices=record_set,
            )
            stacked = torch.stack([rec[idx] for idx in SUBGRID_INDICES] + [x_clean], dim=1)
            mm[start:end] = stacked.to(torch.float16).cpu().numpy()

            if (start // bs) % 10 == 0 or end == n_b:
                el = time.perf_counter() - t_b
                rate = end / max(el, 1e-6)
                eta_m = (n_b - end) / max(rate, 1e-6) / 60.0
                print(
                    f"  T={T:3d} | {end:5d}/{n_b:5d} ({100.0*end/n_b:5.1f}%) | "
                    f"{rate:5.2f} seq/s | bucket ETA {eta_m:4.1f}m | elapsed {(time.perf_counter()-t_global)/60:5.1f}m",
                    flush=True,
                )

        mm.flush()
        del mm
        done_flag.write_text(f"done {n_b} samples T={T}\n")
        print(f"  -> Saved {traj_path.name} ({traj_path.stat().st_size/1e9:.2f} GB) in {(time.perf_counter()-t_b)/60:.1f} min", flush=True)

    # Sort manifest buckets by T and save
    manifest["buckets"] = sorted(manifest["buckets"], key=lambda b: int(b["T"]))
    manifest["total_samples"] = sum(int(b["count"]) for b in manifest["buckets"])
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nUpdated manifest.json -> {manifest['total_samples']:,} total trajectories across T={[b['T'] for b in manifest['buckets']]}", flush=True)

    # Build clean 25k student embedding cache covering ALL buckets
    cache_25k = out_dir / "student_emb_cache_clean25k.npz"
    all_pids = []
    for b in manifest["buckets"]:
        all_pids.append(np.load(out_dir / b["meta_file"])["prompt_ids"].astype(np.int32))
    uniq_ids = np.unique(np.concatenate(all_pids))
    assert not any(int(p) in excluded_set for p in uniq_ids), "Leakage assertion failed!"

    print(f"Precomputing Qwen3-0.6B EN/KO embeddings for {len(uniq_ids):,} clean prompts -> {cache_25k.name}...", flush=True)
    table = pq.read_table(data_dir / "prompts_en_ko.parquet")
    en_all, ko_all, ko_ok = table["text_en"].to_pylist(), table["text_ko"].to_pylist(), table["ko_ok"].to_pylist()
    en_texts = [en_all[i] for i in uniq_ids]
    ko_texts = [ko_all[i] if ko_ok[i] else en_all[i] for i in uniq_ids]

    del model
    torch.cuda.empty_cache()
    enc = DistilledSOMAEncoder(checkpoint_dir=enc_dir, device="cuda", dtype="bfloat16", cache_dir=os.environ.get("STUDENT_CACHE_DIR"))
    z_en = enc.encode_2048(en_texts, batch_size=256).to(torch.float16).cpu().numpy()
    z_ko = enc.encode_2048(ko_texts, batch_size=256).to(torch.float16).cpu().numpy()
    np.savez(cache_25k, prompt_ids=uniq_ids.astype(np.int32), z_en=z_en, z_ko=z_ko)
    print(f"DONE! Extended 8-step clean pool to {manifest['total_samples']:,} trajectories in {(time.perf_counter()-t_global)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
