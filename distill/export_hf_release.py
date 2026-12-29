# SPDX-License-Identifier: Apache-2.0
"""Export clean Kimodo-SOMA-RP-v1.2-Lite-KO checkpoints to a self-contained Hugging Face release folder.

Exports:
- model.safetensors          (4-step nocfg denoiser, FP32, exact 408-key schema of nvidia/Kimodo-SOMA-RP-v1.2)
- config.yaml                (official Kimodo config with cfg_type: nocfg)
- stats/motion/              (official SOMA motion normalization stats)
- text_encoder/              (pure safetensors bilingual EN/KO Qwen3-0.6B encoder + W_pinv + config + tokenizer)
- LICENSE & NOTICE           (NVIDIA Open Model License Agreement + required Section 3.1 attribution notice)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from transformers import AutoConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Kimodo-SOMA-RP-v1.2-Lite-KO HF release folder")
    parser.add_argument(
        "--denoiser_ckpt",
        type=str,
        required=True,
        help="Path to clean Stage 3 EMA denoiser checkpoint (.pt)",
    )
    parser.add_argument(
        "--text_encoder_dir",
        type=str,
        required=True,
        help="Path to clean distilled text encoder run directory containing student_soma.pt",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Destination Hugging Face release directory",
    )
    parser.add_argument(
        "--base_model_id",
        type=str,
        default="nvidia/Kimodo-SOMA-RP-v1.2",
        help="Official NVIDIA base model ID for config/stats/LICENSE",
    )
    parser.add_argument(
        "--qwen_cache_dir",
        type=str,
        default=None,
        help="Optional cache dir where Qwen/Qwen3-Embedding-0.6B config is cached",
    )
    parser.add_argument(
        "--denoising_steps",
        type=int,
        default=8,
        help="Distilled DDIM denoising steps metadata (default: 8)",
    )
    parser.add_argument(
        "--assets_dir",
        type=str,
        default=None,
        help="Optional directory with demo showcase GIFs/PNGs to copy into release/assets/",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_src = Path(args.text_encoder_dir).resolve()
    enc_dst = out_dir / "text_encoder"
    enc_dst.mkdir(parents=True, exist_ok=True)

    # 1. Resolve official NVIDIA base model snapshot
    base_snap = Path(snapshot_download(args.base_model_id, local_files_only=True))
    print(f"[1/5] Base snapshot: {base_snap}")

    # Copy LICENSE and write required NOTICE per NVIDIA Open Model License Section 3.1
    shutil.copy2(base_snap / "LICENSE", out_dir / "LICENSE")
    notice_text = (
        "Licensed by NVIDIA Corporation under the NVIDIA Open Model License\n\n"
        "This Derivative Model (Kimodo-SOMA-RP-v1.2-Lite-KO) is distilled from:\n"
        "- nvidia/Kimodo-SOMA-RP-v1.2 (NVIDIA Open Model License Agreement)\n"
        "- Qwen/Qwen3-Embedding-0.6B (Apache License 2.0)\n"
    )
    (out_dir / "NOTICE").write_text(notice_text, encoding="utf-8")

    # Copy stats/motion/
    stats_dst = out_dir / "stats" / "motion"
    if stats_dst.exists():
        shutil.rmtree(stats_dst)
    shutil.copytree(base_snap / "stats" / "motion", stats_dst)

    # Write config.yaml with cfg_type: nocfg
    cfg = OmegaConf.load(base_snap / "config.yaml")
    cfg.cfg_type = "nocfg"
    OmegaConf.save(cfg, out_dir / "config.yaml")
    print("[2/5] Copied LICENSE, NOTICE, stats/motion/, and wrote config.yaml (cfg_type: nocfg)")

    # 2. Export 4-step denoiser to model.safetensors and assert 100% key match
    ref_sd = load_file(str(base_snap / "model.safetensors"), device="cpu")
    ckpt = torch.load(args.denoiser_ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    assert set(sd.keys()) == set(ref_sd.keys()), "Denoiser state_dict keys do not match official model!"
    clean_sd = {k: v.detach().float().contiguous().clone() for k, v in sd.items()}
    save_file(
        clean_sd,
        str(out_dir / "model.safetensors"),
        metadata={
            "format": "pt",
            "model": "Kimodo-SOMA-RP-v1.2-Lite-KO",
            "base_model": args.base_model_id,
            "denoising_steps": str(args.denoising_steps),
            "cfg_type": "nocfg",
        },
    )
    denoiser_mb = (out_dir / "model.safetensors").stat().st_size / 1e6
    print(f"[3/5] Exported model.safetensors ({len(clean_sd)} tensors, {denoiser_mb:.2f} MB)")

    # 3. Export distilled bilingual EN/KO text encoder to pure safetensors + configs + tokenizer
    meta = torch.load(enc_src / "student_soma.pt", map_location="cpu", weights_only=True)
    backbone_name = meta["backbone_name"]
    qwen_cfg = AutoConfig.from_pretrained(
        backbone_name,
        cache_dir=args.qwen_cache_dir,
        local_files_only=True,
    )
    qwen_cfg.save_pretrained(str(enc_dst))

    head_cfg = {
        "backbone_name": backbone_name,
        "out_dim": int(meta.get("out_dim", 2048)),
        "mlp_hidden": int(meta.get("mlp_hidden", 2048)),
        "max_length": 128,
        "llm_dim": 4096,
    }
    (enc_dst / "soma_head_config.json").write_text(
        json.dumps(head_cfg, indent=2) + "\n", encoding="utf-8"
    )

    enc_tensors = {}
    for k, v in meta["state_dict"].items():
        if k.startswith("backbone."):
            enc_tensors[k] = v.detach().to(torch.bfloat16).contiguous().clone()
        else:
            enc_tensors[k] = v.detach().float().contiguous().clone()
    enc_tensors["W_pinv"] = meta["W_pinv"].detach().float().contiguous().clone()

    save_file(
        enc_tensors,
        str(enc_dst / "model.safetensors"),
        metadata={
            "format": "pt",
            "backbone": backbone_name,
            "target_subspace": "Kimodo-SOMA-RP-v1.2-2048d",
            "languages": "en,ko",
        },
    )

    for tok_file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src_f = enc_src / tok_file
        if src_f.is_file():
            shutil.copy2(src_f, enc_dst / tok_file)

    enc_mb = (enc_dst / "model.safetensors").stat().st_size / 1e6
    print(f"[4/5] Exported text_encoder/model.safetensors ({len(enc_tensors)} tensors, {enc_mb:.2f} MB)")

    # 4. Copy optional demo assets
    if args.assets_dir:
        src_assets = Path(args.assets_dir)
        dst_assets = out_dir / "assets"
        dst_assets.mkdir(parents=True, exist_ok=True)
        for name in (
            "creative_showcase_grid.png",
            "creative_1_kick_ko.gif",
            "creative_2_wave_jump_ko.gif",
            "creative_4_spin_bow_ko.gif",
            "creative_5_sneak_sprint_en.gif",
            "creative_6_celebrate_en.gif",
        ):
            p = src_assets / name
            if p.is_file():
                shutil.copy2(p, dst_assets / name)
        print(f"[5/5] Copied demo assets to {dst_assets}")
    else:
        print("[5/5] No assets_dir specified; skipped demo assets.")

    print(f"\nExport complete -> {out_dir}")


if __name__ == "__main__":
    main()
