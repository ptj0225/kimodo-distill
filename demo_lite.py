# SPDX-License-Identifier: Apache-2.0
"""Launch NVIDIA Kimodo's official interactive 3D SOMA web demo powered by Kimodo-SOMA-RP-v1.2-Lite-KO.

Features:
  - Full interactive 3D Viser web UI (timeline, multi-prompt, Full-Body / 2D Root / End-Effector constraints)
  - Native Korean & English prompts via Qwen3-Embedding-0.6B (~1.37 GB VRAM, no 8B text-encoder server needed!)
  - Real-time 8-step nocfg generation (~88 ms BF16 / ~120 ms FP32 on a single GPU)

Install demo UI dependency once:
    pip install "kimodo[demo] @ git+https://github.com/nv-tlabs/kimodo.git"
    pip install safetensors transformers huggingface_hub

Run:
    python demo_lite.py
    # Then open http://localhost:7860 in your browser!
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    default_dir = Path(__file__).resolve().parent
    default_repo = str(default_dir) if (default_dir / "config.yaml").is_file() else "attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO"

    parser = argparse.ArgumentParser(description="Interactive 3D Web Demo for Kimodo-SOMA-RP-v1.2-Lite-KO")
    parser.add_argument(
        "--model",
        type=str,
        default=default_repo,
        help="Local release folder or Hugging Face repo ID (default: auto-detect local folder or HF repo)",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Web server host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="Web server port (default: 7860)")
    parser.add_argument("--steps", type=int, default=8, help="Distilled DDIM denoising steps (default: 8)")
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16"],
        help="Denoiser precision (default: bfloat16 for ~88 ms real-time generation)",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device (default: cuda if available else cpu)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Configure Viser server address before importing kimodo.demo
    os.environ["SERVER_NAME"] = args.host
    os.environ["SERVER_PORT"] = str(args.port)

    # Ensure local kimodo_lite.py is importable
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    try:
        import viser  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Missing interactive 3D viewer dependency (`viser`). Install it with:\n"
            '  pip install "kimodo[demo] @ git+https://github.com/nv-tlabs/kimodo.git"\n'
        ) from exc

    from kimodo.demo import app as demo_app
    from kimodo.demo import generation as demo_gen
    from kimodo.demo import ui as demo_ui
    from kimodo_lite import load_kimodo_lite

    # 1. Patch model loader to serve Kimodo-SOMA-RP-v1.2-Lite-KO directly (no external LLM2Vec server needed)
    def _load_lite_for_demo(modelname=None, device=None, text_encoder=None, **kwargs):
        print(f"Loading Kimodo-SOMA-RP-v1.2-Lite-KO ({args.steps} NFE, {args.dtype}) from: {args.model}")
        return load_kimodo_lite(
            repo_or_dir=args.model,
            device=args.device or device,
            denoiser_dtype=args.dtype,
        )

    demo_app.load_model = _load_lite_for_demo

    # 2. Patch UI initialization so sliders default to 8 steps & CFG disabled (nocfg)
    _orig_create_gui = demo_ui.create_gui

    def _create_gui_lite(*g_args, **g_kwargs):
        result = _orig_create_gui(*g_args, **g_kwargs)
        gui_elements = result[0]
        if hasattr(gui_elements, "gui_diffusion_steps_slider"):
            gui_elements.gui_diffusion_steps_slider.value = args.steps
        if hasattr(gui_elements, "gui_cfg_checkbox"):
            gui_elements.gui_cfg_checkbox.value = False
        return result

    demo_ui.create_gui = _create_gui_lite

    # 3. Patch generate() so distilled nocfg & 8-step inference are always applied cleanly
    #    (even when loading official NVIDIA example presets whose meta.json specifies 100 steps)
    _orig_generate = demo_gen.generate

    def _generate_lite(*g_args, **g_kwargs):
        steps = g_kwargs.get("diffusion_steps", args.steps)
        if steps is None or steps >= 50:
            g_kwargs["diffusion_steps"] = args.steps
        g_kwargs["cfg_type"] = "nocfg"
        return _orig_generate(*g_args, **g_kwargs)

    demo_gen.generate = _generate_lite

    print("=" * 68)
    print(f" Kimodo-SOMA-RP-v1.2-Lite-KO Interactive 3D Demo ({args.steps} NFE · {args.dtype})")
    print(f" Open in browser: http://localhost:{args.port}")
    print(" Supports both English and Korean prompts + 3D interactive constraints!")
    print("=" * 68)

    demo = demo_app.Demo(default_model_name="Kimodo-SOMA-RP-v1.2")
    demo.run()


if __name__ == "__main__":
    main()
