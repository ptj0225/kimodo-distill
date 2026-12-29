# SPDX-License-Identifier: Apache-2.0
"""Render side-by-side Official Kimodo-SOMA-RP-v1.2 (100-step, 300 NFE, Llama-3-8B)
vs Kimodo-SOMA-RP-v1.2-Lite-KO (8-step v2+GAN, 8 NFE, Qwen3-0.6B) SOMA 3D body comparison GIFs & grid.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
RELEASE_DIR = PROJECT_ROOT / "release" / "Kimodo-SOMA-RP-v1.2-Lite-KO"
sys.path.insert(0, str(RELEASE_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "distill"))

import kimodo as _kimodo_pkg
_skin_spec = importlib.util.spec_from_file_location(
    "kimodo_soma_skin", Path(_kimodo_pkg.__file__).resolve().parent / "viz" / "soma_skin.py"
)
_skin_mod = importlib.util.module_from_spec(_skin_spec)
_skin_spec.loader.exec_module(_skin_mod)
SOMASkin = _skin_mod.SOMASkin

from kimodo.model import load_model
from kimodo_lite import load_kimodo_lite
from render_soma_showcase import SOMARenderer, load_font


# 6 clean showcase prompts: 3 EN (direct quality-parity vs speed comparison) + 3 KO (bilingual comparison)
# We pick the top 3 for the hero row: 2 EN (apples-to-apples quality) + 1 KO (bilingual), OR 2 KO + 1 EN!
# Actually 3 side-by-side GIFs in 1 row are slightly wider (2x width), so showing them stacked cleanly
# or 2 per row makes each split-screen GIF huge and razor sharp!
PROMPTS = [
    # (slug, lang, prompt, n_frames, lite_seed, off_seed)
    ("compare_1_jumping_jacks_en", "EN", "A person does jumping jacks energetically.", 120, 33, 33),
    ("compare_2_sprint_en", "EN", "A person sneaks forward on tiptoes and then sprints away quickly.", 135, 22, 22),
    ("compare_3_kick_ko", "KO", "사람이 한 발을 앞으로 내딛고 오른발로 힘차게 발차기를 한다.", 90, 55, 55),
    ("compare_4_wave_ko", "KO", "사람이 양팔을 높이 들어 반갑게 손을 흔든다.", 120, 7, 7),
    ("compare_5_squat_ko", "KO", "사람이 제자리에서 무릎을 굽혀 깊게 스쿼트를 한다.", 120, 11, 11),
    ("compare_6_punch_ko", "KO", "사람이 복싱 자세로 양 주먹을 번갈아 앞으로 힘차게 펀치한다.", 120, 42, 42),
]


def smooth_cam_xz(root_pos: np.ndarray, win: int = 15) -> np.ndarray:
    raw_xz = root_pos[:, [0, 2]].astype(np.float32)
    pad_xz = np.pad(raw_xz, ((win // 2, win // 2), (0, 0)), mode="edge")
    kernel = np.ones(win, dtype=np.float32) / win
    return np.stack(
        [np.convolve(pad_xz[:, 0], kernel, mode="valid"), np.convolve(pad_xz[:, 1], kernel, mode="valid")],
        axis=1,
    )


def run_model_batch(model, skin, prompts_spec, is_lite: bool):
    results = {}
    steps = 8 if is_lite else 100
    cfg_kwargs = {"cfg_type": "nocfg"} if is_lite else {}

    # Warmup
    _ = model(["warmup"], [90], num_denoising_steps=steps, post_processing=False, return_numpy=False, progress_bar=lambda x: x, **cfg_kwargs)
    torch.cuda.synchronize()

    for slug, lang, prompt, n_frames, lite_seed, off_seed in prompts_spec:
        seed = lite_seed if is_lite else off_seed
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Accurate raw latency measurement (no post-processing)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model([prompt], [n_frames], num_denoising_steps=steps, post_processing=False, return_numpy=False, progress_bar=lambda x: x, **cfg_kwargs)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Renderable motion with post_processing=True
        torch.manual_seed(seed)
        np.random.seed(seed)
        out = model([prompt], [n_frames], num_denoising_steps=steps, post_processing=True, return_numpy=False, progress_bar=lambda x: x, **cfg_kwargs)
        local_rot = out["local_rot_mats"][0].detach().to(model.skeleton.neutral_joints.device)
        posed_j = out["posed_joints"][0].detach().to(model.skeleton.neutral_joints.device)
        root_pos = out["root_positions"][0].detach().cpu().numpy()

        with torch.no_grad():
            verts = skin.skin(local_rot, posed_j, rot_is_global=False).cpu().numpy()
        floor_offset = float(np.percentile(verts[:, :, 1].min(axis=1), 5))
        verts[:, :, 1] -= floor_offset

        results[slug] = {
            "verts": verts,
            "root_pos": root_pos,
            "latency_ms": latency_ms,
        }
        tag = "LITE(8NFE)" if is_lite else "OFFICIAL(300NFE)"
        print(f"  [{tag}] {slug}: {latency_ms:.1f} ms", flush=True)

    return results


def compose_side_by_side_frame(
    img_off: Image.Image,
    img_lite: Image.Image,
    lang: str,
    prompt: str,
    off_ms: float,
    lite_ms: float,
    fi: int,
    n_frames: int,
) -> Image.Image:
    w, h = img_off.size
    div = 4
    top_h = 44
    sub_h = 28
    total_w = w * 2 + div
    total_h = top_h + sub_h + h

    canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    canvas.paste(img_off, (0, top_h + sub_h))
    canvas.paste(img_lite, (w + div, top_h + sub_h))
    draw = ImageDraw.Draw(canvas)

    # Divider line between left and right
    draw.rectangle([w, top_h, w + div - 1, total_h], fill=(30, 41, 59))

    f_badge = load_font(12, bold=True)
    f_prompt = load_font(14, bold=True)
    f_sub = load_font(12, bold=True)
    f_ts = load_font(11, bold=True)

    # Top prompt bar
    badge_col = (56, 189, 248) if lang == "KO" else (52, 211, 153)
    draw.rounded_rectangle([10, 10, 44, 32], radius=5, fill=badge_col)
    draw.text((17, 13), lang, fill=(15, 23, 42), font=f_badge)

    short_p = prompt if len(prompt) <= 68 else prompt[:67] + "…"
    draw.text((54, 12), short_p, fill=(248, 250, 252), font=f_prompt)

    # Time indicator right-aligned
    ts_txt = f"{fi/30:.1f}s / {n_frames/30:.1f}s"
    draw.text((total_w - 86, 14), ts_txt, fill=(148, 163, 184), font=f_ts)

    # Sub-headers for Left (Official) vs Right (Lite)
    draw.rectangle([0, top_h, w - 1, top_h + sub_h - 1], fill=(51, 65, 85))
    draw.rectangle([w + div, top_h, total_w - 1, top_h + sub_h - 1], fill=(3, 105, 161))

    speedup = off_ms / max(lite_ms, 1.0)
    off_label = f"Official Kimodo-v1.2  |  300 NFE · 8B  |  {off_ms/1000:.2f}s"
    lite_label = f"Kimodo-Lite (Ours)  |  8 NFE · 0.6B  |  {lite_ms:.0f} ms ({speedup:.0f}× faster)"
    draw.text((12, top_h + 6), off_label, fill=(226, 232, 240), font=f_sub)
    draw.text((w + div + 12, top_h + 6), lite_label, fill=(240, 249, 255), font=f_sub)

    return canvas


def main() -> None:
    out_dirs = [
        PROJECT_ROOT / "release" / "Kimodo-SOMA-RP-v1.2-Lite-KO" / "assets",
        PROJECT_ROOT / "release" / "kimodo-distill-repo" / "assets",
    ]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Generate with Kimodo-SOMA-RP-v1.2-Lite-KO first (2.3 GB VRAM)
    print(">>> [1/3] Running Kimodo-SOMA-RP-v1.2-Lite-KO (8 NFE, Qwen3-0.6B)...", flush=True)
    lite_model = load_kimodo_lite(RELEASE_DIR, device="cuda", local_files_only=True)
    skin = SOMASkin(lite_model.skeleton)
    faces = skin.faces.detach().cpu().numpy().astype(np.int32)
    lite_res = run_model_batch(lite_model, skin, PROMPTS, is_lite=True)
    del lite_model, skin
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Generate with Official Kimodo-SOMA-RP-v1.2 (300 NFE, Llama-3-8B)
    print(">>> [2/3] Running Official Kimodo-SOMA-RP-v1.2 (300 NFE, Llama-3-8B)...", flush=True)
    off_model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda")
    off_model.eval()
    skin_off = SOMASkin(off_model.skeleton)
    off_res = run_model_batch(off_model, skin_off, PROMPTS, is_lite=False)
    del off_model, skin_off
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Render side-by-side SOMA GIFs and summary grid
    print(">>> [3/3] Rendering side-by-side SOMA 3D body GIFs & grid...", flush=True)
    renderer = SOMARenderer(width=360, height=300, samples=4)

    off_color = (0.54, 0.59, 0.67)   # sleek cool slate-silver (Official)
    lite_ko_col = (0.24, 0.56, 0.85) # vivid cobalt-blue (Lite KO)
    lite_en_col = (0.18, 0.68, 0.62) # vivid emerald-teal (Lite EN)

    grid_cards = []
    for slug, lang, prompt, n_frames, _, _ in PROMPTS:
        l_data = lite_res[slug]
        o_data = off_res[slug]

        cam_l = smooth_cam_xz(l_data["root_pos"])
        cam_o = smooth_cam_xz(o_data["root_pos"])
        lite_col = lite_ko_col if lang == "KO" else lite_en_col

        gif_frames = []
        for fi in range(0, n_frames, 2):
            cx_o, cz_o = float(cam_o[fi, 0]), float(cam_o[fi, 1])
            im_o = renderer.render_frame(
                o_data["verts"][fi], faces, o_data["root_pos"][: fi + 1, [0, 2]],
                np.array([cx_o + 1.85, 1.82, cz_o + 3.05], np.float32),
                np.array([cx_o, 0.92, cz_o], np.float32),
                floor_y=0.0, body_color=off_color,
            )
            cx_l, cz_l = float(cam_l[fi, 0]), float(cam_l[fi, 1])
            im_l = renderer.render_frame(
                l_data["verts"][fi], faces, l_data["root_pos"][: fi + 1, [0, 2]],
                np.array([cx_l + 1.85, 1.82, cz_l + 3.05], np.float32),
                np.array([cx_l, 0.92, cz_l], np.float32),
                floor_y=0.0, body_color=lite_col,
            )
            comp = compose_side_by_side_frame(
                im_o, im_l, lang, prompt, o_data["latency_ms"], l_data["latency_ms"], fi, n_frames
            )
            gif_frames.append(comp)

        gif_name = f"{slug}.gif"
        primary_gif = out_dirs[0] / gif_name
        gif_frames[0].save(
            primary_gif,
            save_all=True,
            append_images=gif_frames[1:],
            duration=67,
            loop=0,
            optimize=True,
        )
        kb = primary_gif.stat().st_size / 1024
        for d in out_dirs[1:]:
            shutil.copy2(primary_gif, d / gif_name)

        # Save peak action frame (around 35-50% of clip) for the side-by-side overview card
        peak_i = len(gif_frames) // 2 if slug != "compare_1_jumping_jacks_en" else len(gif_frames) // 4
        grid_cards.append((slug, gif_frames[peak_i]))
        print(f"  Saved {gif_name} ({kb:.0f} KB)", flush=True)

    renderer.release()

    # Compose 3x2 side-by-side comparison overview grid (clean visual check + README More Demos)
    cw, ch = grid_cards[0][1].size
    pad = 10
    grid = Image.new("RGB", (2 * cw + 3 * pad, 3 * ch + 4 * pad), (241, 245, 249))
    for idx, (_, card) in enumerate(grid_cards):
        r, c = divmod(idx, 2)
        grid.paste(card, (pad + c * (cw + pad), pad + r * (ch + pad)))

    for d in out_dirs:
        grid.save(d / "side_by_side_overview.png", optimize=True)
    print(f"Saved side_by_side_overview.png ({grid.size[0]}x{grid.size[1]}) to all 3 folders!", flush=True)


if __name__ == "__main__":
    main()
