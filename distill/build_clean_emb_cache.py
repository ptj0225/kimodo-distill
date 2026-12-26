"""Fast length-sorted embedding cache builder for clean 137k train prompts (EN + KO)."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from student_model import DistilledSOMAEncoder


def encode_sorted(enc: DistilledSOMAEncoder, texts: list[str], batch_size: int = 512) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    out_sorted = enc.encode_2048(sorted_texts, batch_size=batch_size).to(torch.float16).cpu().numpy()
    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--student_enc_dir", type=str, required=True)
    p.add_argument("--split_mask_npz", type=str, required=True)
    p.add_argument("--out_npz", type=str, required=True)
    args = p.parse_args()

    proj = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    t0 = time.perf_counter()
    sm = np.load(args.split_mask_npz)
    train_ids = sm["train_ids"].astype(np.int32)

    tbl = pq.read_table(proj / "data/processed/prompts_en_ko.parquet")
    en_all = tbl["text_en"].to_pylist()
    ko_all = tbl["text_ko"].to_pylist()
    ko_ok_all = tbl["ko_ok"].to_pylist()

    en_list = [en_all[i] for i in train_ids]
    ko_list = [ko_all[i] if ko_ok_all[i] else en_all[i] for i in train_ids]

    enc = DistilledSOMAEncoder(
        checkpoint_dir=Path(args.student_enc_dir),
        device="cuda",
        dtype="bfloat16",
        cache_dir=os.environ.get("STUDENT_CACHE_DIR"),
    )
    print(f"Length-sorted encoding {len(train_ids):,} clean train prompts (EN + KO)...", flush=True)
    z_en = encode_sorted(enc, en_list, batch_size=512)
    z_ko = encode_sorted(enc, ko_list, batch_size=512)
    np.savez(args.out_npz, prompt_ids=train_ids, z_en=z_en, z_ko=z_ko)
    print(f"Saved {args.out_npz} ({Path(args.out_npz).stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
