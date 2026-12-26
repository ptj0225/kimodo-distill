"""Official Kimodo Benchmark Step (2) for Kimodo-SOMA-RP-v1.2-Lite (Distilled Qwen3-0.6B EN/KO + 4-Step nocfg).

Mirrors kimodo/benchmark/generate_eval.py 100% (exact meta.json parsing, constraints loading, seeding,
disable_tf32, SOMA77 NPZ output format) while:
  - Loading our drop-in DistilledSOMAEncoder (Qwen3-0.6B) + distilled 4-step nocfg denoiser
  - Overriding diffusion_steps to 4 (or --diffusion_steps) with cfg_type="nocfg"
  - Symlinking gt_motion.npz / constraints.json / meta.json to save ~26 GB duplicate disk I/O
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from kimodo.constraints import load_constraints_lst
from kimodo.meta import parse_prompts_from_meta
from kimodo.model import load_model
from kimodo.tools import disable_tf32, load_json, seed_everything
from student_model import DistilledSOMAEncoder


def discover_example_folders(root: Path) -> list[tuple[Path, Path]]:
    root = root.resolve()
    out: list[tuple[Path, Path]] = []
    for meta_path in root.rglob("meta.json"):
        src_dir = meta_path.parent
        rel = src_dir.relative_to(root)
        out.append((src_dir, rel))
    return sorted(out, key=lambda x: str(x[1]))


def link_or_copy_source_files(src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "constraints.json", "gt_motion.npz"):
        src_file = src_dir / name
        dst_file = out_dir / name
        if src_file.is_file() and not dst_file.exists():
            if name == "gt_motion.npz":
                os.symlink(src_file.resolve(), dst_file)
            else:
                shutil.copy2(src_file, dst_file)


class EvalExampleDataset(Dataset):
    def __init__(self, examples: list[tuple[Path, Path]], generated_root: Path, fps: float):
        self.examples = examples
        self.generated_root = generated_root
        self.fps = fps

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        src_dir, rel_path = self.examples[idx]
        out_dir = self.generated_root / rel_path
        meta = load_json(str(src_dir / "meta.json"))
        texts, durations_sec = parse_prompts_from_meta(meta)
        num_frames = [int(float(d) * self.fps) for d in durations_sec]
        cpath = src_dir / "constraints.json"
        return {
            "rel_path": rel_path,
            "src_dir": str(src_dir),
            "out_dir": str(out_dir),
            "meta": meta,
            "text": texts[0],
            "num_frame": num_frames[0],
            "constraints_path": str(cpath) if cpath.is_file() else None,
        }


def collate_examples(batch: list[dict]) -> dict[str, Any]:
    return {k: [b[k] for b in batch] for k in batch[0].keys()}


def group_by_parent(examples: list[tuple[Path, Path]]) -> list[list[tuple[Path, Path]]]:
    from itertools import groupby

    def parent_key(item: tuple[Path, Path]) -> Path:
        rel = item[1]
        return rel.parent if len(rel.parts) > 1 else Path(".")

    sorted_ex = sorted(examples, key=parent_key)
    return [list(g) for _, g in groupby(sorted_ex, key=parent_key)]


def _slice_output_at(output: dict[str, Any], index: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in output.items():
        if isinstance(v, dict):
            out[k] = _slice_output_at(v, index)
        elif isinstance(v, np.ndarray) and v.ndim > 0:
            out[k] = v[index]
        else:
            out[k] = v
    return out


def _crop_output(output: dict[str, Any], num_frames: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in output.items():
        if isinstance(v, dict):
            out[k] = _crop_output(v, num_frames)
        elif isinstance(v, np.ndarray) and v.ndim >= 1:
            out[k] = v[:num_frames]
        else:
            out[k] = v
    return out


def main() -> None:
    disable_tf32()
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=str, required=True, help="Built testsuite root folder")
    parser.add_argument("--output", type=str, required=True, help="Output folder for generated motions")
    parser.add_argument(
        "--denoiser_ckpt",
        type=str,
        default="runs/kimodo_soma_4step_dmd2/denoiser_4step_dmd2_ema.pt",
    )
    parser.add_argument(
        "--text_encoder_dir",
        type=str,
        default="runs/qwen3_06b_soma_enko",
    )
    parser.add_argument("--diffusion_steps", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--bf16", action="store_true", help="Run denoiser forward in bf16 autocast (default fp32 per official protocol)")
    parser.add_argument("--prompt_map_json", type=str, default=None, help="Optional JSON mapping EN prompt -> translated prompt (e.g. KO) for inference while preserving original EN meta.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    prompt_map: dict[str, str] | None = None
    if args.prompt_map_json:
        import json
        prompt_map = json.loads(Path(args.prompt_map_json).read_text(encoding="utf-8"))
        print(f"Loaded prompt_map_json with {len(prompt_map):,} translated prompts from {args.prompt_map_json}", flush=True)

    device = "cuda:0"
    testsuite_root = Path(args.benchmark).resolve()
    generated_root = Path(args.output).resolve()

    examples = discover_example_folders(testsuite_root)
    print(f"Discovered {len(examples):,} benchmark cases under {testsuite_root}", flush=True)

    # Load Distilled Qwen3-0.6B EN/KO text encoder + Kimodo-SOMA-RP-v1.2 with distilled 4-step denoiser
    stu_enc = DistilledSOMAEncoder(
        checkpoint_dir=Path(args.text_encoder_dir),
        device=device,
        dtype="bfloat16",
        cache_dir=os.environ.get("STUDENT_CACHE_DIR"),
    )
    model = load_model("Kimodo-SOMA-RP-v1.2", device=device, text_encoder=stu_enc)
    meta_ckpt = torch.load(args.denoiser_ckpt, map_location="cpu", weights_only=True)
    model.denoiser.model.load_state_dict(meta_ckpt["state_dict"], strict=True)
    model.denoiser.cfg_type_default = "nocfg"
    model.eval()
    print(
        f"Loaded Kimodo-SOMA-RP-v1.2-Lite | denoiser={Path(args.denoiser_ckpt).name} (step={meta_ckpt.get('step')}) "
        f"| steps={args.diffusion_steps} | bf16={args.bf16}",
        flush=True,
    )

    groups = group_by_parent(examples)
    total_examples = len(examples)
    total_gen = 0
    total_skip = 0
    t0 = time.perf_counter()

    for g_idx, group in enumerate(groups):
        rel0 = group[0][1]
        folder_label = str(rel0.parent) if rel0.parent != Path(".") else testsuite_root.name
        ds = EvalExampleDataset(group, generated_root, fps=model.fps)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_examples)

        for batch in loader:
            rel_paths = batch["rel_path"]
            src_dirs = batch["src_dir"]
            out_dirs = batch["out_dir"]
            metas = batch["meta"]
            batch_texts = batch["text"]
            batch_num_frames = batch["num_frame"]
            constraints_paths = batch["constraints_path"]

            if args.overwrite:
                sel = list(range(len(rel_paths)))
            else:
                sel = []
                for i, od in enumerate(out_dirs):
                    if (Path(od) / "motion.npz").is_file():
                        total_skip += 1
                    else:
                        sel.append(i)
            if not sel:
                continue

            src_dirs = [src_dirs[i] for i in sel]
            out_dirs = [out_dirs[i] for i in sel]
            metas = [metas[i] for i in sel]
            batch_texts = [batch_texts[i] for i in sel]
            if prompt_map is not None:
                batch_texts = [prompt_map[t] for t in batch_texts]
            batch_num_frames = [batch_num_frames[i] for i in sel]
            constraints_paths = [constraints_paths[i] for i in sel]

            device_t = torch.device(device)
            batch_constraints_lst = [
                load_constraints_lst(cp, model.skeleton, device=device_t) if cp else []
                for cp in constraints_paths
            ]
            for sd, od in zip(src_dirs, out_dirs):
                link_or_copy_source_files(Path(sd), Path(od))

            seed = metas[0].get("seed", None)
            if seed is not None:
                seed_everything(seed)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                output = model(
                    batch_texts,
                    batch_num_frames,
                    constraint_lst=batch_constraints_lst,
                    num_denoising_steps=args.diffusion_steps,
                    cfg_weight=1.0,
                    cfg_type="nocfg",
                    multi_prompt=False,
                    post_processing=False,
                    return_numpy=True,
                    progress_bar=lambda x: x,
                )

            # Save only keys required by official evaluate_folder.py & embed_folder.py (saves ~50% disk!)
            keep_keys = ("posed_joints", "foot_contacts", "root_positions", "local_rot_mats")
            slim_out = {k: output[k] for k in keep_keys if k in output}
            for b in range(len(batch_texts)):
                sample_out = _crop_output(_slice_output_at(slim_out, b), batch_num_frames[b])
                np.savez(Path(out_dirs[b]) / "motion.npz", **sample_out)
                total_gen += 1

        if (g_idx + 1) % 5 == 0 or (g_idx + 1) == len(groups):
            el = time.perf_counter() - t0
            done = total_gen + total_skip
            rate = total_gen / max(el, 1e-6)
            eta = (total_examples - done) / max(rate, 1e-6) / 60.0 if rate > 0 else 0.0
            print(
                f"[{g_idx+1:2d}/{len(groups)}] {folder_label:<55s} | done={done:,}/{total_examples:,} "
                f"(gen={total_gen:,}, skip={total_skip:,}) | {rate:.1f} mot/s | ETA {eta:.1f}m",
                flush=True,
            )

    print(f"\nGeneration complete: {total_gen:,} generated, {total_skip:,} skipped in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
