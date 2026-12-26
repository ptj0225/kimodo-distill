"""Generate fresh Korean-prompt test motions and render 3D skeleton GIFs & keyframe PNGs."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from kimodo.model import load_model
from student_model import DistilledSOMAEncoder

# Main SOMA-77 body edges: (parent_idx, child_idx, side)
# side: 'C' center/torso, 'L' left, 'R' right
BODY_EDGES = [
    # Spine & Head
    (0, 1, "C"), (1, 2, "C"), (2, 3, "C"),
    (3, 4, "C"), (4, 5, "C"), (5, 6, "C"), (6, 7, "C"),
    # Left Arm
    (3, 11, "L"), (11, 12, "L"), (12, 13, "L"), (13, 14, "L"),
    # Right Arm
    (3, 39, "R"), (39, 40, "R"), (40, 41, "R"), (41, 42, "R"),
    # Left Leg
    (0, 67, "L"), (67, 68, "L"), (68, 69, "L"), (69, 70, "L"), (70, 71, "L"),
    # Right Leg
    (0, 72, "R"), (72, 73, "R"), (73, 74, "R"), (74, 75, "R"), (75, 76, "R"),
]

MAIN_JOINTS = sorted({i for a, b, _ in BODY_EDGES for i in (a, b)})

COLORS = {
    "C": (232, 236, 244),
    "L": (56, 189, 248),   # Cyan (Left)
    "R": (251, 113, 133),  # Coral (Right)
}

BG_COLOR = (18, 22, 31)
GRID_COLOR = (38, 46, 62)
AXIS_COLOR = (58, 70, 94)
SHADOW_COLOR = (10, 12, 18)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def project_points(
    pts: np.ndarray,
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    width: int,
    height: int,
    fov_deg: float = 42.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Perspective projection (Y-up world -> 2D image coords + camera depth)."""
    forward = look_at - cam_pos
    forward = forward / (np.linalg.norm(forward) + 1e-8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right = right / (np.linalg.norm(right) + 1e-8)
    up = np.cross(right, forward)

    rel = pts - cam_pos[None, :]
    x_c = rel @ right
    y_c = rel @ up
    z_c = rel @ forward

    f = (0.5 * height) / np.tan(np.deg2rad(fov_deg * 0.5))
    z_safe = np.maximum(z_c, 0.1)
    u = (width * 0.5) + f * (x_c / z_safe)
    v = (height * 0.5) - f * (y_c / z_safe)
    return np.stack([u, v], axis=-1), z_c


def render_skeleton_panel(
    joints_seq: np.ndarray,
    frame_idx: int,
    width: int = 360,
    height: int = 380,
    title: str = "",
    subtitle: str = "",
    cam_azimuth_deg: float = 26.0,
    cam_elev_deg: float = 14.0,
    cam_dist: float = 3.4,
    center_xz: np.ndarray | None = None,
) -> Image.Image:
    """Render one 3D skeleton frame with floor grid, shadow, hip trail, and depth-sorted bones."""
    img = Image.new("RGB", (width, height), BG_COLOR)
    draw = ImageDraw.Draw(img)

    joints = joints_seq[frame_idx]  # (77, 3)
    if center_xz is None:
        all_hips = joints_seq[:, 0, :]
        cx = float(np.mean(all_hips[:, 0]))
        cz = float(np.mean(all_hips[:, 2]))
    else:
        cx, cz = float(center_xz[0]), float(center_xz[1])

    look_at = np.array([cx, 0.90, cz], dtype=np.float32)
    az = np.deg2rad(cam_azimuth_deg)
    el = np.deg2rad(cam_elev_deg)
    cam_pos = look_at + cam_dist * np.array(
        [np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)],
        dtype=np.float32,
    )

    # 1. Floor grid at y = 0
    grid_half = 2.0
    step = 0.5
    xs = np.arange(-grid_half, grid_half + 1e-4, step) + round(cx * 2) / 2
    zs = np.arange(-grid_half, grid_half + 1e-4, step) + round(cz * 2) / 2
    for gx in xs:
        p0 = np.array([[gx, 0.0, zs[0]], [gx, 0.0, zs[-1]]], dtype=np.float32)
        uv, zc = project_points(p0, cam_pos, look_at, width, height)
        if zc.min() > 0.2:
            draw.line([tuple(uv[0]), tuple(uv[1])], fill=GRID_COLOR, width=1)
    for gz in zs:
        p0 = np.array([[xs[0], 0.0, gz], [xs[-1], 0.0, gz]], dtype=np.float32)
        uv, zc = project_points(p0, cam_pos, look_at, width, height)
        if zc.min() > 0.2:
            draw.line([tuple(uv[0]), tuple(uv[1])], fill=GRID_COLOR, width=1)

    # 2. Hip trail projected on floor (up to current frame)
    hip_trail = joints_seq[: frame_idx + 1, 0, :].copy()
    hip_trail[:, 1] = 0.005
    if len(hip_trail) > 1:
        uv_tr, _ = project_points(hip_trail, cam_pos, look_at, width, height)
        pts_tr = [tuple(p) for p in uv_tr]
        draw.line(pts_tr, fill=(99, 102, 241), width=2)

    # 3. Ground shadow of skeleton
    shadow_pts = joints.copy()
    shadow_pts[:, 1] = 0.0
    uv_sh, _ = project_points(shadow_pts, cam_pos, look_at, width, height)
    for a, b, _ in BODY_EDGES:
        draw.line([tuple(uv_sh[a]), tuple(uv_sh[b])], fill=SHADOW_COLOR, width=4)

    # 4. Depth-sorted 3D bones
    uv, zc = project_points(joints, cam_pos, look_at, width, height)
    bone_items = []
    for a, b, side in BODY_EDGES:
        depth = 0.5 * (zc[a] + zc[b])
        bone_items.append((depth, a, b, side))
    bone_items.sort(key=lambda x: -x[0])  # far to near

    for _, a, b, side in bone_items:
        w = 5 if (a, b) in {(0, 1), (1, 2), (2, 3)} else 4
        draw.line([tuple(uv[a]), tuple(uv[b])], fill=COLORS[side], width=w)

    # Joint dots + Head circle
    for idx in MAIN_JOINTS:
        if idx in (6, 7):
            continue
        r = 3 if idx in (0, 3, 14, 42, 69, 74) else 2
        x, y = uv[idx]
        c = COLORS["L"] if idx in (11, 12, 13, 14, 67, 68, 69, 70, 71) else (
            COLORS["R"] if idx in (39, 40, 41, 42, 72, 73, 74, 75, 76) else COLORS["C"]
        )
        draw.ellipse((x - r, y - r, x + r, y + r), fill=c)

    # Head sphere centered between Head(6) and HeadEnd(7)
    head_center = 0.5 * (joints[6] + joints[7])
    uv_h, z_h = project_points(head_center[None, :], cam_pos, look_at, width, height)
    hx, hy = uv_h[0]
    hr = max(6.0, 26.0 / max(float(z_h[0]), 1.0))
    draw.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(232, 236, 244), outline=(148, 163, 184), width=2)

    # 5. Header overlay
    font_title = load_font(15)
    font_sub = load_font(12)
    if title:
        draw.text((12, 10), title, fill=(248, 250, 252), font=font_title)
    if subtitle:
        draw.text((12, 32), subtitle, fill=(148, 163, 184), font=font_sub)

    # Timestamp & legend in bottom corners
    t_sec = frame_idx / 30.0
    draw.text((12, height - 24), f"t = {t_sec:.2f}s (f{frame_idx:03d})", fill=(148, 163, 184), font=font_sub)
    draw.text((width - 102, height - 24), "●L", fill=COLORS["L"], font=font_sub)
    draw.text((width - 68, height - 24), "●R", fill=COLORS["R"], font=font_sub)
    return img


def make_comparison_gif_and_strip(
    motions: list[tuple[str, str, np.ndarray]],
    out_gif: Path,
    out_strip: Path,
    banner_text: str,
    panel_w: int = 340,
    panel_h: int = 360,
    stride: int = 2,
) -> None:
    """Render side-by-side animated GIF + 5-keyframe summary PNG."""
    num_frames = min(m[2].shape[0] for m in motions)
    n_cols = len(motions)
    banner_h = 42
    font_banner = load_font(16)

    # Shared camera distance based on max spatial extent
    max_span = 0.0
    centers = []
    for _, _, seq in motions:
        hips = seq[:, 0, :]
        span = max(float(hips[:, 0].max() - hips[:, 0].min()), float(hips[:, 2].max() - hips[:, 2].min()))
        max_span = max(max_span, span)
        centers.append(np.array([hips[:, 0].mean(), hips[:, 2].mean()], dtype=np.float32))
    cam_dist = max(3.2, 2.7 + 0.85 * max_span)

    # Animated GIF frames
    gif_frames = []
    for f in range(0, num_frames, stride):
        canvas = Image.new("RGB", (panel_w * n_cols, panel_h + banner_h), (12, 15, 22))
        cdraw = ImageDraw.Draw(canvas)
        cdraw.text((14, 11), banner_text, fill=(241, 245, 249), font=font_banner)
        for col, (title, sub, seq) in enumerate(motions):
            panel = render_skeleton_panel(
                seq, f, width=panel_w, height=panel_h,
                title=title, subtitle=sub, cam_dist=cam_dist, center_xz=centers[col],
            )
            canvas.paste(panel, (col * panel_w, banner_h))
            if col > 0:
                cdraw.line([(col * panel_w, banner_h), (col * panel_w, panel_h + banner_h)], fill=(45, 55, 72), width=2)
        gif_frames.append(canvas)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 * stride / 30),  # 15fps when stride=2
        loop=0,
        optimize=True,
    )

    # Keyframe strip PNG: rows = motions, cols = 5 evenly spaced frames
    key_frames = np.linspace(0, num_frames - 1, 5, dtype=int).tolist()
    kw, kh = 240, 250
    label_w = 175
    strip = Image.new("RGB", (label_w + kw * len(key_frames), banner_h + kh * n_cols), (12, 15, 22))
    sdraw = ImageDraw.Draw(strip)
    sdraw.text((14, 11), banner_text, fill=(241, 245, 249), font=font_banner)
    font_row = load_font(14)
    font_sub = load_font(11)

    for row, (title, sub, seq) in enumerate(motions):
        y0 = banner_h + row * kh
        sdraw.rectangle((0, y0, label_w, y0 + kh), fill=(18, 22, 31))
        sdraw.text((12, y0 + 85), title, fill=(248, 250, 252), font=font_row)
        sdraw.text((12, y0 + 110), sub, fill=(148, 163, 184), font=font_sub)
        for ci, kf in enumerate(key_frames):
            panel = render_skeleton_panel(
                seq, kf, width=kw, height=kh,
                title="", subtitle="", cam_dist=cam_dist, center_xz=centers[row],
            )
            strip.paste(panel, (label_w + ci * kw, y0))
        if row > 0:
            sdraw.line([(0, y0), (strip.width, y0)], fill=(45, 55, 72), width=2)
    strip.save(out_strip)


def main() -> None:
    project_root = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    ckpt_dir = project_root / "runs" / "qwen3_06b_soma_enko"
    eval_dir = ckpt_dir / "eval_motions"
    render_dir = ckpt_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = project_root / "outputs" / "renders"

    # 1. Render side-by-side Teacher vs Student-EN vs Student-KO comparisons from eval_motions
    comparisons = [
        (
            "sample_1",
            "Left Hand Wave (왼손 흔들기) — Same Seed 50-step DDIM",
            "A person raises their left hand and waves.",
            "사람이 왼손을 들어 흔든다.",
            "compare_wave_left",
        ),
        (
            "sample_3",
            "Jump & Land (점프 후 착지) — Same Seed 50-step DDIM",
            "A person jumps in the air and lands smoothly.",
            "사람이 공중으로 점프했다가 부드럽게 착지한다.",
            "compare_jump",
        ),
    ]

    outputs = []
    for prefix, banner, en_txt, ko_txt, out_name in comparisons:
        t_en = np.load(eval_dir / f"{prefix}_teacher_en.npz")["posed_joints"]
        s_en = np.load(eval_dir / f"{prefix}_student_en.npz")["posed_joints"]
        s_ko = np.load(eval_dir / f"{prefix}_student_ko.npz")["posed_joints"]
        gif_p = render_dir / f"{out_name}.gif"
        png_p = render_dir / f"{out_name}.png"
        make_comparison_gif_and_strip(
            [
                ("Teacher (8B · EN)", "LLM2Vec-Llama-3-8B", t_en),
                ("Student (0.6B · EN)", "Qwen3-0.6B Distilled", s_en),
                ("Student (0.6B · KO)", ko_txt, s_ko),
            ],
            gif_p, png_p, banner,
        )
        outputs.extend([gif_p, png_p])
        print(f"Rendered {out_name}: {gif_p.name} ({gif_p.stat().st_size/1024:.0f} KB)")

    # 2. Generate 2 brand-new Korean-prompt motions live with DistilledSOMAEncoder!
    print("\n=== Generating 2 brand-new Korean prompts with DistilledSOMAEncoder (Qwen3-0.6B) ===")
    t0 = time.perf_counter()
    enc = DistilledSOMAEncoder(
        checkpoint_dir=ckpt_dir,
        device="cuda",
        dtype="bfloat16",
        cache_dir=os.environ.get("STUDENT_CACHE_DIR"),
    )
    model = load_model(modelname="Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=enc)
    load_sec = time.perf_counter() - t0
    print(f"Loaded DistilledSOMAEncoder + Kimodo-SOMA in {load_sec:.2f}s | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    fresh_prompts = [
        ("한 사람이 앞으로 걸어가다가 힘차게 발차기를 한다.", "발차기 (Kick)"),
        ("한 사람이 양팔을 높이 들고 신나게 춤을 춘다.", "신나는 춤 (Happy Dance)"),
    ]
    fresh_motions = []
    for idx, (prompt, short_label) in enumerate(fresh_prompts):
        torch.manual_seed(100 + idx)
        torch.cuda.manual_seed_all(100 + idx)
        tg = time.perf_counter()
        out = model(prompt, num_frames=120, num_denoising_steps=50, return_numpy=True)
        dt = time.perf_counter() - tg
        print(f"  Generated [{idx}] '{prompt}' (120f / 4.0s) in {dt:.2f}s")
        np.savez_compressed(render_dir / f"fresh_ko_{idx}.npz", **out)
        fresh_motions.append((f"Student KO — {short_label}", prompt, out["posed_joints"]))

    gif_fresh = render_dir / "fresh_ko_demo.gif"
    png_fresh = render_dir / "fresh_ko_demo.png"
    make_comparison_gif_and_strip(
        fresh_motions,
        gif_fresh,
        png_fresh,
        "Live Korean Prompt -> Kimodo-SOMA-RP-v1.2 (Distilled Qwen3-0.6B, 120f / 4.0s)",
        panel_w=420,
        panel_h=400,
        stride=2,
    )
    outputs.extend([gif_fresh, png_fresh])
    print(f"Rendered fresh_ko_demo: {gif_fresh.name} ({gif_fresh.stat().st_size/1024:.0f} KB)")

    # Copy renders into artifact directory so they can be embedded cleanly
    for p in outputs:
        shutil.copy2(p, artifact_dir / p.name)
    print(f"Copied {len(outputs)} visual files to artifact dir: {artifact_dir}")


if __name__ == "__main__":
    main()
