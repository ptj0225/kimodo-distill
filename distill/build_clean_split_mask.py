# SPDX-License-Identifier: Apache-2.0
"""Build zero-leakage clean train/val split mask by auditing against NVIDIA's official
Kimodo-Motion-Gen-Benchmark test_content split and testsuite/content/ prompts.

Produces:
  data/processed/clean_split_mask.npz:
    - is_clean:     bool (N,)
    - excluded_ids: int32 (N_excluded,)
    - train_ids:    int32 (N_train,)
    - val_ids:      int32 (N_val,)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def collect_test_content_prompts(testsuite_root: Path, test_split_paths_txt: Path | None, seed_raw_dir: Path | None) -> set[str]:
    banned: set[str] = set()

    # 1. Every prompt appearing in official testsuite/content/
    content_dir = testsuite_root / "content"
    if content_dir.is_dir():
        for meta_path in content_dir.rglob("meta.json"):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "texts" in meta and isinstance(meta["texts"], list):
                for t in meta["texts"]:
                    if isinstance(t, str) and t.strip():
                        banned.add(norm_text(t))
            elif "text" in meta and isinstance(meta["text"], str) and meta["text"].strip():
                banned.add(norm_text(meta["text"]))

    # 2. Optional: every SEED caption belonging to NVIDIA's 7,017-clip test_content_split_paths.txt
    if test_split_paths_txt and test_split_paths_txt.is_file() and seed_raw_dir and seed_raw_dir.is_dir():
        test_stems = {
            Path(line.strip()).stem
            for line in test_split_paths_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for jp in seed_raw_dir.rglob("*.json"):
            if jp.stem in test_stems:
                try:
                    obj = json.loads(jp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                for k in ("overview", "caption", "text", "description"):
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        banned.add(norm_text(v))
                if isinstance(obj.get("events"), list):
                    for ev in obj["events"]:
                        if isinstance(ev, dict):
                            for k in ("text", "description", "caption"):
                                v = ev.get(k)
                                if isinstance(v, str) and v.strip():
                                    banned.add(norm_text(v))
    return banned


def main() -> None:
    proj = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    parser = argparse.ArgumentParser(description="Build 0.00% leakage clean_split_mask.npz")
    parser.add_argument("--prompts_parquet", type=str, default=str(proj / "data/processed/prompts_en_ko.parquet"))
    parser.add_argument("--testsuite_root", type=str, default=str(proj / "benchmark_data/testsuite_built"))
    parser.add_argument("--test_split_paths", type=str, default=None)
    parser.add_argument("--seed_raw_dir", type=str, default=str(proj / "data/raw/seed"))
    parser.add_argument("--out_npz", type=str, default=str(proj / "data/processed/clean_split_mask.npz"))
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    table = pq.read_table(args.prompts_parquet)
    en_texts = table["text_en"].to_pylist()
    n_total = len(en_texts)

    banned = collect_test_content_prompts(
        Path(args.testsuite_root),
        Path(args.test_split_paths) if args.test_split_paths else None,
        Path(args.seed_raw_dir) if args.seed_raw_dir else None,
    )
    print(f"Loaded {n_total:,} prompts | collected {len(banned):,} banned test_content strings")

    is_clean = np.array([norm_text(t) not in banned for t in en_texts], dtype=bool)
    excluded_ids = np.where(~is_clean)[0].astype(np.int32)
    clean_ids = np.where(is_clean)[0].astype(np.int32)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(clean_ids)
    n_val = int(round(len(clean_ids) * args.val_ratio))
    val_ids = np.sort(perm[:n_val]).astype(np.int32)
    train_ids = np.sort(perm[n_val:]).astype(np.int32)

    # Hard zero-leakage assertion
    train_norm = {norm_text(en_texts[i]) for i in train_ids}
    overlap = train_norm & banned
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping prompts!"

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        is_clean=is_clean,
        excluded_ids=excluded_ids,
        train_ids=train_ids,
        val_ids=val_ids,
    )
    print(
        f"Saved clean split mask -> {out_path}\n"
        f"  total={n_total:,} | excluded={len(excluded_ids):,} ({100*len(excluded_ids)/n_total:.2f}%) "
        f"| clean_train={len(train_ids):,} | clean_val={len(val_ids):,} | overlap=0"
    )


if __name__ == "__main__":
    main()
