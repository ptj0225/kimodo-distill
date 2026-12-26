"""Official Kimodo Benchmark Step (3) — Exact TMR-SOMA-RP-v1 Embedding with Deduplicated Text & Shared GT Cache.

Produces bit-for-bit identical motion_embedding.npy, gt_motion_embedding.npy, and text_embedding.npy
to official kimodo/benchmark/embed_folder.py, while:
  1. Skipping text_embedding.npy for empty-prompt folders (constraints_notext) — matches evaluate_folder.py!
  2. Deduplicating identical text strings (encodes each unique text once at bs=1 with official TMR LLM2Vec,
     then copies the exact vector to all folders sharing that text) -> ~4-6x speedup, zero numerical drift!
  3. Caching gt_motion_embedding.npy in the master testsuite folder (if --gt_cache_root is set) so
     evaluating multiple models (e.g. DMD2 & Stage 1) reuses GT embeddings with zero recomputation!
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from kimodo.meta import parse_prompts_from_meta
from kimodo.model.load_model import load_model
from kimodo.tools import disable_tf32, load_json


def discover_motion_folders(root: Path) -> list[Path]:
    root = root.resolve()
    out: list[Path] = []
    for meta_path in root.rglob("meta.json"):
        d = meta_path.parent
        if (d / "motion.npz").is_file() or (d / "gt_motion.npz").is_file():
            out.append(d)
    return sorted(out)


def _load_posed_joints(npz_path: Path, device: str) -> torch.Tensor:
    data = np.load(npz_path)
    pj = data["posed_joints"]
    if pj.ndim == 4 and pj.shape[0] == 1:
        pj = pj[0]
    return torch.from_numpy(pj).float().to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gt_cache_root", type=Path, default=None, help="Master testsuite root to reuse gt_motion_embedding.npy & text_embedding.npy")
    parser.add_argument("--model", default="tmr-soma-rp")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    disable_tf32()
    device = "cuda"
    folder = args.folder.resolve()
    gt_cache_root = args.gt_cache_root.resolve() if args.gt_cache_root else None

    dirs = discover_motion_folders(folder)
    print(f"Discovered {len(dirs):,} folders under {folder}", flush=True)

    # Pre-scan metadata to find unique non-empty texts
    t0 = time.perf_counter()
    folder_texts: list[str] = []
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for d in dirs:
        meta = load_json(d / "meta.json")
        texts, _ = parse_prompts_from_meta(meta)
        t = (texts[0] if texts else "").strip()
        folder_texts.append(t)
        if t and t not in text_to_idx:
            text_to_idx[t] = len(unique_texts)
            unique_texts.append(t)
    print(f"Unique non-empty texts: {len(unique_texts):,} across {len(dirs):,} folders (scan {time.perf_counter()-t0:.1f}s)", flush=True)

    # Load official TMR-SOMA-RP-v1
    model = load_model(modelname=args.model, device=device, default_family="TMR", text_encoder_fp32=False)

    # 1. Embed all unique texts (or load from shared text cache!)
    text_cache_npz = (gt_cache_root / "_tmr_text_cache.npz") if gt_cache_root else None
    text_emb_map: dict[str, np.ndarray] = {}
    if text_cache_npz is not None and text_cache_npz.is_file() and not args.overwrite:
        d_tc = np.load(text_cache_npz, allow_pickle=True)
        for k_txt, v_emb in zip(d_tc["texts"].tolist(), d_tc["embs"]):
            text_emb_map[k_txt] = v_emb
        print(f"Loaded {len(text_emb_map):,} cached TMR text embeddings from {text_cache_npz}", flush=True)

    missing_texts = [t for t in unique_texts if t not in text_emb_map]
    if missing_texts:
        t1 = time.perf_counter()
        print(f"Encoding {len(missing_texts):,} unique texts with official TMR LLM2Vec (bs=1 exact)...", flush=True)
        for i, txt in enumerate(missing_texts):
            with torch.inference_mode():
                emb = model.encode_raw_text([txt], unit_vector=True).cpu().numpy()
            text_emb_map[txt] = emb
            if (i + 1) % 1000 == 0 or (i + 1) == len(missing_texts):
                el = time.perf_counter() - t1
                rate = (i + 1) / max(el, 1e-6)
                eta = (len(missing_texts) - i - 1) / max(rate, 1e-6) / 60.0
                print(f"  Text {i+1:,}/{len(missing_texts):,} | {rate:.1f} txt/s | ETA {eta:.1f}m", flush=True)
        if text_cache_npz is not None:
            keys = list(text_emb_map.keys())
            vals = np.stack([text_emb_map[k] for k in keys], axis=0)
            np.savez(text_cache_npz, texts=np.array(keys, dtype=object), embs=vals)
            print(f"Saved shared TMR text cache -> {text_cache_npz}", flush=True)

    # Free LLM2Vec text encoder from VRAM once text embedding is done!
    if hasattr(model, "text_encoder"):
        model.text_encoder = None
        torch.cuda.empty_cache()

    # 2. Embed motion.npz & gt_motion.npz (only for folders that actually have non-empty text,
    #    matching evaluate_folder.py line 185: `if (text_this or "").strip() and embs is not None`)
    t2 = time.perf_counter()
    n_mot = 0
    n_gt = 0
    n_txt_written = 0
    for idx, (d, txt) in enumerate(zip(dirs, folder_texts)):
        if not txt:
            continue

        # Write text_embedding.npy
        te_path = d / "text_embedding.npy"
        if args.overwrite or not te_path.is_file():
            np.save(te_path, text_emb_map[txt])
            n_txt_written += 1

        # Embed motion.npz
        mp = d / "motion.npz"
        me_path = d / "motion_embedding.npy"
        if mp.is_file() and (args.overwrite or not me_path.is_file()):
            pj = _load_posed_joints(mp, device)
            with torch.inference_mode():
                emb = model.encode_motion(pj, unit_vector=True)
            np.save(me_path, emb.cpu().numpy())
            n_mot += 1

        # Embed or reuse gt_motion.npz
        gp = d / "gt_motion.npz"
        ge_path = d / "gt_motion_embedding.npy"
        if gp.is_file() and (args.overwrite or not ge_path.is_file()):
            shared_ge = None
            if gt_cache_root is not None:
                rel = d.relative_to(folder)
                shared_ge = gt_cache_root / rel / "gt_motion_embedding.npy"
            if shared_ge is not None and shared_ge.is_file() and not args.overwrite:
                os.symlink(shared_ge.resolve(), ge_path)
            else:
                pj = _load_posed_joints(gp, device)
                with torch.inference_mode():
                    emb = model.encode_motion(pj, unit_vector=True).cpu().numpy()
                if shared_ge is not None:
                    np.save(shared_ge, emb)
                    os.symlink(shared_ge.resolve(), ge_path)
                else:
                    np.save(ge_path, emb)
                n_gt += 1

        if (idx + 1) % 2000 == 0 or (idx + 1) == len(dirs):
            el = time.perf_counter() - t2
            print(
                f"  Motion embed {idx+1:,}/{len(dirs):,} | mot={n_mot:,}, gt={n_gt:,}, txt={n_txt_written:,} | {el/60:.1f}m",
                flush=True,
            )

    print(f"\nTMR embedding complete in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
