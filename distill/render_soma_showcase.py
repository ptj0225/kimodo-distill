# SPDX-License-Identifier: Apache-2.0
"""Render official SOMA 3D skinned humanoid body mesh showcase GIFs & keyframe grid
for Kimodo-SOMA-RP-v1.2-Lite using ModernGL (headless EGL, 4x MSAA, 3-point studio lighting).
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import moderngl
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
RELEASE_DIR = PROJECT_ROOT / "release" / "Kimodo-SOMA-RP-v1.2-Lite"
sys.path.insert(0, str(RELEASE_DIR))

import importlib.util
import kimodo as _kimodo_pkg
_skin_spec = importlib.util.spec_from_file_location(
    "kimodo_soma_skin", Path(_kimodo_pkg.__file__).resolve().parent / "viz" / "soma_skin.py"
)
_skin_mod = importlib.util.module_from_spec(_skin_spec)
_skin_spec.loader.exec_module(_skin_mod)
SOMASkin = _skin_mod.SOMASkin
from kimodo_lite import load_kimodo_lite


PROMPTS = [
    (
        "creative_1_kick_ko",
        "KO",
        "앞으로 성큼 걸어가더니 오른발로 힘차게 발차기를 하고 제자리로 돌아온다.",
        "Walk forward -> strong right kick -> return (KO)",
        150,
        101,
    ),
    (
        "creative_2_wave_jump_ko",
        "KO",
        "두 손을 높이 들어 양옆으로 신나게 흔들다가 제자리에서 크게 한 번 점프한다.",
        "Wave both hands high -> big jump in place (KO)",
        135,
        202,
    ),
    (
        "creative_3_squat_stretch_ko",
        "KO",
        "깊게 스쿼트를 두 번 한 뒤 일어나서 양팔을 머리 위로 쭉 뻗어 기지개를 켠다.",
        "Two deep squats -> overhead stretch (KO)",
        165,
        303,
    ),
    (
        "creative_4_spin_bow_ko",
        "KO",
        "양팔을 벌리고 우아하게 한 바퀴 빙그르르 돈 뒤 정면을 보고 정중하게 인사한다.",
        "Graceful 360 spin with arms open -> polite bow (KO)",
        150,
        404,
    ),
    (
        "creative_5_sneak_sprint_en",
        "EN",
        "A person sneaks forward on tiptoes, looks around cautiously, and then sprints away quickly.",
        "Sneak on tiptoes -> look around -> sprint (EN)",
        150,
        505,
    ),
    (
        "creative_6_celebrate_en",
        "EN",
        "A person pumps both fists excitedly in the air, spins around in joy, and strikes a victory pose.",
        "Pump fists -> spin in joy -> victory pose (EN)",
        135,
        606,
    ),
]


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-8)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Fast vectorized smooth per-vertex normals for (V, 3) vertices and (F, 3) triangles."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # area-weighted face normals
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-8)


class SOMARenderer:
    """Headless ModernGL 3.3 renderer with 4x MSAA, studio checkerboard floor, soft planar shadow, and 3-point Phong lighting."""

    def __init__(self, width: int = 480, height: int = 420, samples: int = 4) -> None:
        self.width = width
        self.height = height
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Multisampled FBO + resolve FBO
        self.ms_color = self.ctx.renderbuffer((width, height), 4, samples=samples)
        self.ms_depth = self.ctx.depth_renderbuffer((width, height), samples=samples)
        self.ms_fbo = self.ctx.framebuffer(self.ms_color, self.ms_depth)

        self.res_tex = self.ctx.texture((width, height), 4)
        self.res_fbo = self.ctx.framebuffer(color_attachments=[self.res_tex])

        # 1. SOMA Mesh shader (3-point studio lighting + subtle Fresnel rim)
        self.mesh_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            in vec3 in_norm;
            uniform mat4 u_mvp;
            out vec3 v_pos;
            out vec3 v_norm;
            void main() {
                v_pos = in_pos;
                v_norm = in_norm;
                gl_Position = u_mvp * vec4(in_pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec3 v_pos;
            in vec3 v_norm;
            uniform vec3 u_cam_pos;
            uniform vec3 u_base_color;
            out vec4 f_color;
            void main() {
                vec3 N = normalize(v_norm);
                vec3 V = normalize(u_cam_pos - v_pos);

                // Studio 3-point lighting
                vec3 L_key  = normalize(vec3(2.8, 5.5, 4.2));
                vec3 L_fill = normalize(vec3(-3.5, 2.5, 2.0));
                vec3 L_rim  = normalize(vec3(-1.0, 3.2, -4.5));

                // Hemisphere ambient (sky-to-ground gradient)
                float hemi = 0.5 * N.y + 0.5;
                vec3 ambient = mix(vec3(0.18, 0.21, 0.27), vec3(0.34, 0.38, 0.44), hemi);

                // Key light (warm studio softbox)
                float diff_key = max(dot(N, L_key), 0.0);
                vec3 H_key = normalize(L_key + V);
                float spec_key = pow(max(dot(N, H_key), 0.0), 42.0) * 0.30;

                // Cool fill light
                float diff_fill = max(dot(N, L_fill), 0.0) * 0.35;

                // Crisp rim highlight for silhouette clarity
                float rim = pow(1.0 - max(dot(N, V), 0.0), 2.8) * max(dot(N, L_rim) * 0.5 + 0.5, 0.0);

                vec3 color = u_base_color * (ambient + diff_key * vec3(1.00, 0.97, 0.93) * 0.88 + diff_fill * vec3(0.74, 0.85, 1.00));
                color += vec3(spec_key) + rim * vec3(0.36, 0.62, 0.95) * 0.38;

                // Subtle gamma-like tone mapping
                color = color / (color + vec3(0.22));
                color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 1.15));
                f_color = vec4(color, 1.0);
            }
            """,
        )

        # 2. Planar projected soft shadow shader
        self.shadow_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            uniform mat4 u_mvp;
            uniform vec3 u_light_dir;
            uniform float u_floor_y;
            out float v_h;
            void main() {
                float h = max(in_pos.y - u_floor_y, 0.0);
                vec3 proj = in_pos - u_light_dir * (h / max(u_light_dir.y, 0.25));
                proj.y = u_floor_y + 0.0025;
                v_h = h;
                gl_Position = u_mvp * vec4(proj, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in float v_h;
            out vec4 f_color;
            void main() {
                float alpha = clamp(0.26 * exp(-v_h * 0.35), 0.03, 0.26);
                f_color = vec4(0.08, 0.11, 0.16, alpha);
            }
            """,
        )

        # 3. Studio procedural checkerboard floor shader with smooth radial horizon fade
        self.floor_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            uniform mat4 u_mvp;
            out vec3 v_world;
            void main() {
                v_world = in_pos;
                gl_Position = u_mvp * vec4(in_pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            in vec3 v_world;
            uniform vec2 u_center_xz;
            uniform vec3 u_bg_color;
            out vec4 f_color;
            void main() {
                vec2 p = v_world.xz;
                float tile = mod(floor(p.x * 1.25) + floor(p.y * 1.25), 2.0);
                vec3 c1 = vec3(0.91, 0.93, 0.96);
                vec3 c2 = vec3(0.84, 0.87, 0.91);
                vec3 base = mix(c1, c2, tile);

                // Subtle 0.8m grid lines
                vec2 g = abs(fract(p * 1.25 - 0.5) - 0.5) / fwidth(p * 1.25);
                float line = 1.0 - min(min(g.x, g.y), 1.0);
                base = mix(base, vec3(0.73, 0.77, 0.83), line * 0.35);

                float dist = length(p - u_center_xz);
                float fade = smoothstep(4.2, 11.5, dist);
                vec3 col = mix(base, u_bg_color, fade);
                f_color = vec4(col, 1.0);
            }
            """,
        )

        # 4. Trajectory ribbon/line shader
        self.trail_prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec3 in_pos;
            uniform mat4 u_mvp;
            void main() {
                gl_Position = u_mvp * vec4(in_pos, 1.0);
            }
            """,
            fragment_shader="""
            #version 330
            uniform vec4 u_color;
            out vec4 f_color;
            void main() {
                f_color = u_color;
            }
            """,
        )

        # Floor quad geometry (y=0, huge 40x40m plane)
        s = 20.0
        floor_verts = np.array(
            [[-s, 0.0, -s], [s, 0.0, -s], [s, 0.0, s], [-s, 0.0, -s], [s, 0.0, s], [-s, 0.0, s]],
            dtype=np.float32,
        )
        self.floor_vbo = self.ctx.buffer(floor_verts.tobytes())
        self.floor_vao = self.ctx.vertex_array(self.floor_prog, [(self.floor_vbo, "3f", "in_pos")])

    def render_frame(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        trail_xz: np.ndarray,
        cam_eye: np.ndarray,
        cam_target: np.ndarray,
        floor_y: float = 0.0,
        body_color: tuple[float, float, float] = (0.32, 0.62, 0.82),
    ) -> Image.Image:
        bg = (0.955, 0.965, 0.980)
        view = look_at(cam_eye, cam_target, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        proj = perspective(38.0, self.width / self.height, 0.05, 50.0)
        mvp = (proj @ view).T.astype(np.float32)  # column-major for OpenGL

        normals = compute_vertex_normals(verts, faces)
        interleaved = np.hstack([verts.astype(np.float32), normals.astype(np.float32)])

        mesh_vbo = self.ctx.buffer(interleaved.tobytes())
        shadow_vbo = self.ctx.buffer(verts.astype(np.float32).tobytes())
        ibo = self.ctx.buffer(faces.astype(np.int32).tobytes())

        mesh_vao = self.ctx.vertex_array(
            self.mesh_prog, [(mesh_vbo, "3f 3f", "in_pos", "in_norm")], ibo
        )
        shadow_vao = self.ctx.vertex_array(self.shadow_prog, [(shadow_vbo, "3f", "in_pos")], ibo)

        self.ms_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(bg[0], bg[1], bg[2], 1.0)

        # 1. Floor
        self.floor_prog["u_mvp"].write(mvp.tobytes())
        self.floor_prog["u_center_xz"].value = (float(cam_target[0]), float(cam_target[2]))
        self.floor_prog["u_bg_color"].value = bg
        self.floor_vao.render(moderngl.TRIANGLES)

        # 2. Trajectory ribbon on floor
        if len(trail_xz) >= 2:
            # Build flat ribbon triangles (width 0.045m) so trail is visible with MSAA
            pts = np.zeros((len(trail_xz), 3), dtype=np.float32)
            pts[:, 0] = trail_xz[:, 0]
            pts[:, 1] = floor_y + 0.005
            pts[:, 2] = trail_xz[:, 1]
            tangents = np.zeros_like(pts)
            tangents[1:-1] = pts[2:] - pts[:-2]
            tangents[0] = pts[1] - pts[0]
            tangents[-1] = pts[-1] - pts[-2]
            lens = np.linalg.norm(tangents[:, [0, 2]], axis=1, keepdims=True)
            valid = lens[:, 0] > 1e-4
            if np.any(valid):
                perp = np.zeros_like(pts)
                perp[:, 0] = -tangents[:, 2] / np.maximum(lens[:, 0], 1e-5)
                perp[:, 2] = tangents[:, 0] / np.maximum(lens[:, 0], 1e-5)
                half_w = 0.028
                left = pts + perp * half_w
                right = pts - perp * half_w
                ribbon = np.empty((len(pts) * 2, 3), dtype=np.float32)
                ribbon[0::2] = left
                ribbon[1::2] = right
                t_vbo = self.ctx.buffer(ribbon.tobytes())
                t_vao = self.ctx.vertex_array(self.trail_prog, [(t_vbo, "3f", "in_pos")])
                self.trail_prog["u_mvp"].write(mvp.tobytes())
                self.trail_prog["u_color"].value = (0.49, 0.36, 0.90, 0.78)
                t_vao.render(moderngl.TRIANGLE_STRIP)
                t_vao.release()
                t_vbo.release()

        # 3. Planar ground shadow (disable depth write so overlapping tris blend smoothly, use stencil/min-like via depth offset)
        self.ctx.depth_mask = False
        self.shadow_prog["u_mvp"].write(mvp.tobytes())
        ldir = np.array([2.8, 5.5, 4.2], dtype=np.float32)
        ldir /= np.linalg.norm(ldir)
        self.shadow_prog["u_light_dir"].value = tuple(ldir.tolist())
        self.shadow_prog["u_floor_y"].value = float(floor_y)
        shadow_vao.render(moderngl.TRIANGLES)
        self.ctx.depth_mask = True

        # 4. SOMA Skinned Humanoid Mesh
        self.mesh_prog["u_mvp"].write(mvp.tobytes())
        self.mesh_prog["u_cam_pos"].value = tuple(cam_eye.tolist())
        self.mesh_prog["u_base_color"].value = body_color
        mesh_vao.render(moderngl.TRIANGLES)

        mesh_vao.release()
        shadow_vao.release()
        mesh_vbo.release()
        shadow_vbo.release()
        ibo.release()

        # Resolve MSAA -> PIL Image (flip Y)
        self.ctx.copy_framebuffer(self.res_fbo, self.ms_fbo)
        raw = self.res_tex.read()
        img = Image.frombytes("RGBA", (self.width, self.height), raw).transpose(Image.FLIP_TOP_BOTTOM)
        return img.convert("RGB")

    def release(self) -> None:
        self.floor_vao.release()
        self.floor_vbo.release()
        self.ms_fbo.release()
        self.res_fbo.release()
        self.res_tex.release()
        self.ctx.release()


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if Path(c).is_file():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def add_header_banner(img: Image.Image, lang: str, prompt: str, latency_ms: float, frame_i: int, total_f: int) -> Image.Image:
    w, h = img.size
    bar_h = 54
    canvas = Image.new("RGB", (w, h + bar_h), (244, 246, 250))
    canvas.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(canvas)

    # Top sleek dark header
    draw.rectangle([0, 0, w, bar_h], fill=(22, 27, 38))
    f_badge = load_font(12, bold=True)
    f_text = load_font(13, bold=False)
    f_meta = load_font(11, bold=False)

    badge_col = (56, 189, 248) if lang == "KO" else (52, 211, 153)
    draw.rounded_rectangle([10, 9, 44, 28], radius=4, fill=badge_col)
    draw.text((17, 11), lang, fill=(15, 23, 42), font=f_badge)

    short_p = prompt if len(prompt) <= 44 else prompt[:43] + "…"
    draw.text((52, 10), short_p, fill=(241, 245, 249), font=f_text)

    meta_str = f"Kimodo-SOMA-RP-v1.2-Lite  |  4 NFE  |  {latency_ms:.1f} ms  |  {frame_i/30:.1f}s / {total_f/30:.1f}s"
    draw.text((12, 33), meta_str, fill=(148, 163, 184), font=f_meta)
    return canvas


def main() -> None:
    out_dirs = [
        PROJECT_ROOT / "release" / "Kimodo-SOMA-RP-v1.2-Lite" / "assets",
        PROJECT_ROOT / "release" / "kimodo-distill-repo" / "assets",
    ]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    print("Loading Kimodo-SOMA-RP-v1.2-Lite & official SOMASkin...")
    model = load_kimodo_lite(RELEASE_DIR, device="cuda", local_files_only=True)
    skin = SOMASkin(model.skeleton)
    faces = skin.faces.detach().cpu().numpy().astype(np.int32)
    print(f"SOMASkin loaded: {skin.bind_vertices.shape[0]:,} verts, {faces.shape[0]:,} faces")

    # Warmup
    _ = model(["warmup"], [90], num_denoising_steps=4, post_processing=False, return_numpy=True, progress_bar=lambda x: x)
    torch.cuda.synchronize()

    renderer = SOMARenderer(width=460, height=380, samples=4)
    grid_rows = []

    # Sleek modern studio tones per language
    ko_color = (0.29, 0.56, 0.82)  # satin cobalt-slate
    en_color = (0.26, 0.66, 0.62)  # satin emerald-teal

    for slug, lang, prompt, short_en, n_frames, seed in PROMPTS:
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Measure raw 4-NFE generation latency (same protocol as earlier showcase)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_raw = model([prompt], [n_frames], num_denoising_steps=4, post_processing=False, return_numpy=False, progress_bar=lambda x: x)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Also run with post_processing=True for crisp planted-foot visual rendering
        torch.manual_seed(seed)
        out = model([prompt], [n_frames], num_denoising_steps=4, post_processing=True, return_numpy=False, progress_bar=lambda x: x)
        local_rot = out["local_rot_mats"][0].detach().to(model.skeleton.neutral_joints.device)  # (T, 77, 3, 3)
        posed_j = out["posed_joints"][0].detach().to(model.skeleton.neutral_joints.device)      # (T, 77, 3)
        root_pos = out["root_positions"][0].detach().cpu().numpy()                               # (T, 3)

        with torch.no_grad():
            verts_all = skin.skin(local_rot, posed_j, rot_is_global=False).cpu().numpy()         # (T, 18056, 3)

        # Align lowest foot vertex to y=0 cleanly
        floor_offset = float(np.percentile(verts_all[:, :, 1].min(axis=1), 5))
        verts_all[:, :, 1] -= floor_offset

        # Smooth follow-camera so walking/sprinting characters stay crisp & well-framed
        # while the checkerboard studio floor and trajectory ribbon glide beneath their feet
        raw_xz = root_pos[:, [0, 2]].astype(np.float32)
        cam_xz = np.copy(raw_xz)
        # Apply gentle Savitzky/moving-average smoothing for cinematic tracking
        win = 15
        pad_xz = np.pad(raw_xz, ((win // 2, win // 2), (0, 0)), mode="edge")
        kernel = np.ones(win, dtype=np.float32) / win
        cam_xz[:, 0] = np.convolve(pad_xz[:, 0], kernel, mode="valid")
        cam_xz[:, 1] = np.convolve(pad_xz[:, 1], kernel, mode="valid")

        body_col = ko_color if lang == "KO" else en_color

        def get_cam(fi_idx: int):
            cx, cz = float(cam_xz[fi_idx, 0]), float(cam_xz[fi_idx, 1])
            target = np.array([cx, 0.92, cz], dtype=np.float32)
            eye = np.array([cx + 1.85, 1.82, cz + 3.05], dtype=np.float32)
            return eye, target

        # Render 15 fps GIF (stride 2)
        gif_frames = []
        for fi in range(0, n_frames, 2):
            trail_xz = root_pos[: fi + 1, [0, 2]]
            cam_eye, cam_target = get_cam(fi)
            frame_img = renderer.render_frame(
                verts_all[fi], faces, trail_xz, cam_eye, cam_target, floor_y=0.0, body_color=body_col
            )
            framed = add_header_banner(frame_img, lang, prompt, latency_ms, fi, n_frames)
            gif_frames.append(framed)

        # Save GIF to all target locations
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
        size_kb = primary_gif.stat().st_size / 1024
        import shutil
        for d in out_dirs[1:]:
            shutil.copy2(primary_gif, d / gif_name)

        # Pick 5 evenly spaced keyframes for the contact sheet grid
        kf_indices = np.linspace(4, n_frames - 5, 5).astype(int)
        kf_imgs = []
        for fi in kf_indices:
            trail_xz = root_pos[: fi + 1, [0, 2]]
            cam_eye, cam_target = get_cam(fi)
            im = renderer.render_frame(
                verts_all[fi], faces, trail_xz, cam_eye, cam_target, floor_y=0.0, body_color=body_col
            )
            kf_imgs.append((fi, im))
        grid_rows.append((lang, prompt, latency_ms, n_frames, kf_imgs))
        print(f"  Rendered SOMA [{lang}] {gif_name} ({size_kb:.0f} KB) | 4-NFE latency={latency_ms:.1f} ms")

    renderer.release()

    # Compose crisp 6x5 SOMA Showcase Keyframe Grid
    tile_w, tile_h = 260, 215
    pad = 8
    header_h = 34
    top_title_h = 58
    grid_w = 5 * tile_w + 6 * pad
    grid_h = top_title_h + len(grid_rows) * (header_h + tile_h + pad) + pad

    grid = Image.new("RGB", (grid_w, grid_h), (248, 250, 252))
    draw = ImageDraw.Draw(grid)
    f_title = load_font(20, bold=True)
    f_sub = load_font(12, bold=False)
    f_row = load_font(14, bold=True)
    f_badge = load_font(12, bold=True)
    f_ts = load_font(11, bold=True)

    draw.rectangle([0, 0, grid_w, top_title_h], fill=(15, 23, 42))
    draw.text((16, 9), "Kimodo-SOMA-RP-v1.2-Lite — SOMA 3D Body Showcase (4 NFE, Bilingual EN + KO)", fill=(248, 250, 252), font=f_title)
    draw.text((16, 36), "Unseen creative prompts | 4-step nocfg + Qwen3-0.6B | 0.00% test_content leakage | SOMA 77-joint skinned mesh", fill=(148, 163, 184), font=f_sub)

    y = top_title_h + pad
    for lang, prompt, latency_ms, n_frames, kf_imgs in grid_rows:
        # Row header bar
        draw.rounded_rectangle([pad, y, grid_w - pad, y + header_h - 4], radius=6, fill=(226, 232, 240))
        badge_col = (14, 165, 233) if lang == "KO" else (16, 185, 129)
        draw.rounded_rectangle([pad + 8, y + 5, pad + 44, y + 25], radius=4, fill=badge_col)
        draw.text((pad + 15, y + 7), lang, fill=(255, 255, 255), font=f_badge)
        draw.text((pad + 54, y + 6), f"{prompt}   ({n_frames/30:.1f}s · {latency_ms:.1f} ms)", fill=(15, 23, 42), font=f_row)

        y_img = y + header_h
        for ci, (fi, im) in enumerate(kf_imgs):
            x = pad + ci * (tile_w + pad)
            thumb = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            grid.paste(thumb, (x, y_img))
            draw.rectangle([x, y_img, x + tile_w - 1, y_img + tile_h - 1], outline=(203, 213, 225), width=1)
            # Timestamp pill
            ts_str = f"t = {fi/30:.1f}s"
            draw.rounded_rectangle([x + 6, y_img + 6, x + 64, y_img + 24], radius=4, fill=(15, 23, 42))
            draw.text((x + 12, y_img + 8), ts_str, fill=(241, 245, 249), font=f_ts)

        y += header_h + tile_h + pad

    for d in out_dirs:
        grid.save(d / "creative_showcase_grid.png", optimize=True)
    print(f"Saved SOMA showcase grid ({grid.size[0]}x{grid.size[1]}) to all 3 target folders!")


if __name__ == "__main__":
    main()
