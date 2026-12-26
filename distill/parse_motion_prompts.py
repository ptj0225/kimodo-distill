"""Parse, sanitize, deduplicate, and count unique English motion prompts."""

import json
import os
import zipfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from kimodo.sanitize import sanitize_text

DATA_DIR = Path(os.environ.get("DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = DATA_DIR / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def iter_seed_timeline():
    path = RAW_DIR / "seed_timeline" / "timelines.jsonl"
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ov = obj.get("overview_description")
            if isinstance(ov, str) and ov.strip():
                yield "seed_overview", ov.strip()
            for ev in obj.get("events", []) or []:
                desc = ev.get("description") if isinstance(ev, dict) else None
                if isinstance(desc, str) and desc.strip():
                    yield "seed_event", desc.strip()


def iter_humanml3d():
    zpath = RAW_DIR / "humanml3d" / "texts.zip"
    if not zpath.exists():
        return
    with zipfile.ZipFile(zpath, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".txt") or "__MACOSX" in name:
                continue
            data = zf.read(name).decode("utf-8", errors="ignore")
            for line in data.splitlines():
                line = line.strip()
                if not line:
                    continue
                # HumanML3D format: "<caption text>#<pos/tokens>#<start>#<end>"
                caption = line.split("#", 1)[0].strip()
                if caption:
                    yield "humanml3d", caption


def iter_motionx_semantic():
    sem_dir = RAW_DIR / "motionx_pp" / "text" / "semantic_label"
    if not sem_dir.exists():
        return
    for zpath in sorted(sem_dir.glob("*.zip")):
        subset = zpath.stem
        with zipfile.ZipFile(zpath, "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".txt") or "__MACOSX" in name:
                    continue
                data = zf.read(name).decode("utf-8", errors="ignore")
                for line in data.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    # Some files may use '#' separators or plain sentences
                    caption = line.split("#", 1)[0].strip() if "#" in line else line
                    if caption:
                        yield f"motionx_{subset}", caption


def main():
    raw_counts = Counter()
    per_source_unique: dict[str, set[str]] = {}
    samples: dict[str, list[str]] = {}

    # Map sanitized prompt -> first source
    global_prompts: dict[str, str] = {}

    for it in (iter_seed_timeline(), iter_humanml3d(), iter_motionx_semantic()):
        for src, raw_text in it:
            raw_counts[src] += 1
            clean = sanitize_text(raw_text)
            if not clean or len(clean) < 3:
                continue
            s = per_source_unique.setdefault(src, set())
            if clean not in s:
                s.add(clean)
                if len(samples.setdefault(src, [])) < 3:
                    samples[src].append(clean)
            if clean not in global_prompts:
                global_prompts[clean] = src

    print("=== Per-Source Prompt Counts (After Kimodo sanitize_text) ===")
    total_raw = 0
    for src in sorted(raw_counts):
        rc = raw_counts[src]
        uc = len(per_source_unique.get(src, ()))
        total_raw += rc
        print(f"  {src:22s} | raw={rc:9,d} | unique={uc:8,d}")

    # Group rollups
    seed_u = per_source_unique.get("seed_overview", set()) | per_source_unique.get("seed_event", set())
    hml_u = per_source_unique.get("humanml3d", set())
    mx_u = set()
    for k, v in per_source_unique.items():
        if k.startswith("motionx_"):
            mx_u |= v

    print("\n=== Grouped Rollups ===")
    print(f"  SEED-Timeline (overview+event) unique : {len(seed_u):,d}")
    print(f"  HumanML3D unique                      : {len(hml_u):,d}")
    print(f"  Motion-X++ semantic_label unique      : {len(mx_u):,d}")
    print(f"  -----------------------------------------------")
    print(f"  TOTAL RAW                             : {total_raw:,d}")
    print(f"  TOTAL COMBINED UNIQUE (deduped)       : {len(global_prompts):,d}")

    word_lens = [len(p.split()) for p in global_prompts]
    word_lens.sort()
    n = len(word_lens)
    if n:
        print(
            f"\n=== Word Length Distribution (N={n:,d}) ===\n"
            f"  min={word_lens[0]}, p10={word_lens[n//10]}, median={word_lens[n//2]}, "
            f"p90={word_lens[int(n*0.9)]}, p99={word_lens[int(n*0.99)]}, max={word_lens[-1]}"
        )
        short_1_3 = sum(1 for w in word_lens if w <= 3)
        long_gt_60 = sum(1 for w in word_lens if w > 60)
        print(f"  <=3 words: {short_1_3:,d} | >60 words: {long_gt_60:,d}")

    print("\n=== Sample Prompts per Source ===")
    for src in sorted(samples):
        print(f"  [{src}]")
        for s in samples[src][:2]:
            print(f"    - {s[:140]}")

    out_path = OUT_DIR / "prompts_en_motion.parquet"
    texts = list(global_prompts.keys())
    sources = [global_prompts[t] for t in texts]
    table = pa.table({"text_en": texts, "source": sources})
    pq.write_table(table, out_path)
    print(f"\nSaved {len(texts):,d} unique prompts -> {out_path}")


if __name__ == "__main__":
    main()
