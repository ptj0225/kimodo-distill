"""Download motion-caption text files only (no heavy motion arrays) into data/raw/."""

import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

DATA_RAW = Path(os.environ.get("DATA_DIR", str(Path(__file__).resolve().parent.parent / "data"))) / "raw"
DATA_RAW.mkdir(parents=True, exist_ok=True)


def main():
    print("[1/3] Downloading nvidia/SEED-Timeline-Annotations (timelines.jsonl)...")
    seed_dir = DATA_RAW / "seed_timeline"
    seed_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id="nvidia/SEED-Timeline-Annotations",
        filename="timelines.jsonl",
        repo_type="dataset",
        local_dir=str(seed_dir),
    )

    print("[2/3] Downloading lavinal712/HumanML3D (texts.zip + splits)...")
    hml_dir = DATA_RAW / "humanml3d"
    hml_dir.mkdir(parents=True, exist_ok=True)
    for fn in ["texts.zip", "train.txt", "val.txt", "test.txt"]:
        try:
            hf_hub_download(
                repo_id="lavinal712/HumanML3D",
                filename=fn,
                repo_type="dataset",
                local_dir=str(hml_dir),
            )
        except Exception as e:
            print(f"  skip {fn}: {e}")

    print("[3/3] Downloading YuhongZhang/Motion-Xplusplus (text/semantic_label/*)...")
    mx_dir = DATA_RAW / "motionx_pp"
    mx_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="YuhongZhang/Motion-Xplusplus",
        repo_type="dataset",
        allow_patterns=["text/semantic_label/*.zip"],
        local_dir=str(mx_dir),
    )

    print("DOWNLOAD_DONE")


if __name__ == "__main__":
    main()
