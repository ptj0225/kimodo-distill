# SPDX-License-Identifier: Apache-2.0
"""Generate clean, easy-to-read benchmark & ablation charts for Kimodo-SOMA-RP-v1.2-Lite-KO."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.facecolor": "#F8FAFC",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def plot_benchmark_overview(out_paths: list[Path]) -> None:
    """Clean 3-panel hero summary: Official Kimodo (100-step 8B) vs Lite (8-step 0.6B)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})
    fig.patch.set_facecolor("#FFFFFF")

    c_off = "#64748B"  # Slate gray — Official
    c_lite = "#0EA5E9" # Sky blue — Lite
    c_bf16 = "#06B6D4" # Cyan — Lite BF16

    # --- Panel 1: Speed (Latency per 4s clip) ---
    ax = axes[0]
    labels_s = ["Official\n(300 NFE)", "Lite FP32\n(8 NFE)", "Lite BF16\n(8 NFE)"]
    lat_ms = [3280.0, 120.1, 106.8]
    bars = ax.bar(labels_s, lat_ms, width=0.52, color=[c_off, c_lite, c_bf16], edgecolor="white", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(30, 9500)
    ax.set_ylabel("Generation Time (ms, log) ↓")
    ax.set_title("1. Speed (37.5× Fewer Steps)", pad=10)
    ax.grid(axis="y", which="major", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val, tag in zip(bars, lat_ms, ["1×", "27× faster", "31× faster"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val * 1.18,
            f"{val:,.0f} ms\n({tag})",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A",
        )

    # --- Panel 2: Memory (GPU VRAM) ---
    ax = axes[1]
    cats = ["Text Encoder", "Total Peak\nVRAM"]
    xm = np.arange(len(cats))
    wm = 0.34
    off_v = [15.21, 17.20]
    lite_v = [1.37, 2.27]

    b1 = ax.bar(xm - wm / 2, off_v, width=wm, label="Official (Llama3-8B)", color=c_off, edgecolor="white", zorder=3)
    b2 = ax.bar(xm + wm / 2, lite_v, width=wm, label="Lite (Qwen3-0.6B)", color=c_lite, edgecolor="white", zorder=3)

    for bar, val in zip(b1, off_v):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f} GB", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#334155")
    for bar, val, ratio in zip(b2, lite_v, ["11×↓", "7.6×↓"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.2f} GB\n({ratio})", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0369A1")

    ax.set_xticks(xm)
    ax.set_xticklabels(cats, fontweight="bold")
    ax.set_ylim(0, 22.0)
    ax.set_ylabel("GPU VRAM (GB) ↓")
    ax.set_title("2. Memory Footprint", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.8)

    # --- Panel 3: Text-Following Accuracy (Official EN Benchmark, 0% Leakage) ---
    ax = axes[2]
    splits = ["Overview", "Single Action", "Multi Action"]
    x = np.arange(len(splits))
    w = 0.32

    off_r3 = [79.83, 72.19, 81.75]
    lite_r3 = [80.59, 73.39, 80.35]
    gt_r3 = [89.20, 86.37, 88.21]

    r1 = ax.bar(x - w / 2, off_r3, width=w, label="Official (300 NFE, 8B)", color=c_off, edgecolor="white", zorder=3)
    r2 = ax.bar(x + w / 2, lite_r3, width=w, label="Lite (8 NFE, 0.6B)", color=c_lite, edgecolor="white", zorder=3)

    for xi, gv in zip(x, gt_r3):
        ax.plot([xi - 0.36, xi + 0.36], [gv, gv], color="#10B981", linestyle="--", linewidth=1.6, zorder=4)
    ax.plot([], [], color="#10B981", linestyle="--", linewidth=1.6, label="Ground Truth")

    for bars, col in [(r1, "#334155"), (r2, "#0369A1")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.65, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontweight="bold")
    ax.set_ylim(60, 96)
    ax.set_ylabel("Text-Following R@3 (%) ↑")
    ax.set_title("3. Motion Accuracy (Official Benchmark)", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.suptitle("Kimodo-SOMA-RP-v1.2-Lite-KO vs. Official Kimodo-SOMA-RP-v1.2", fontsize=14, fontweight="bold", color="#0F172A", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for p in out_paths:
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_distillation_stages(out_paths: list[Path]) -> None:
    """Clean 2-panel ablation chart (EN only): Constrained Error & Foot Stability."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    fig.patch.set_facecolor("#FFFFFF")

    # --- Panel A: Spatial Control Error (cm ↓) ---
    ax = axes[0]
    metrics = ["Full-Body", "Hands / Feet", "2D Root Path"]
    x = np.arange(len(metrics))
    w = 0.25

    s2_dmd2 = [20.11, 20.99, 18.69]
    s3_lite = [4.29, 4.34, 5.32]
    official = [2.97, 3.22, 4.66]

    b1 = ax.bar(x - w, s2_dmd2, width=w, label="Before Polish (Stage 2 DMD2)", color="#F97316", edgecolor="white", zorder=3)
    b2 = ax.bar(x, s3_lite, width=w, label="Final Lite (Stage 3 Polish, 8 NFE)", color="#0EA5E9", edgecolor="white", zorder=3)
    b3 = ax.bar(x + w, official, width=w, label="Official (300 NFE)", color="#64748B", edgecolor="white", zorder=3)

    for bars, col in [(b1, "#9A3412"), (b2, "#0369A1"), (b3, "#334155")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f} cm", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.set_ylim(0, 27.0)
    ax.set_ylabel("Constraint Position Error (cm) ↓")
    ax.set_title("A. Spatial Constraint Error (With-Text)", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.6)

    # --- Panel B: Foot Skate (cm/s ↓) ---
    ax = axes[1]
    models = ["Ground Truth", "Official\n(300 NFE)", "Before Polish\n(Stage 2)", "Final Lite\n(8 NFE)"]
    xm = np.arange(len(models))
    skate_ov = [1.85, 3.33, 5.74, 4.09]
    cols = ["#10B981", "#64748B", "#F97316", "#0EA5E9"]

    bars = ax.bar(xm, skate_ov, width=0.52, color=cols, edgecolor="white", zorder=3)
    for bar, val in zip(bars, skate_ov):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f} cm/s", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1E293B")

    ax.set_xticks(xm)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0, 6.9)
    ax.set_ylabel("Foot Skate Velocity (cm/s, raw no post-proc) ↓")
    ax.set_title("B. Foot Stability (Stage 3 Foot-Skate Polish)", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Distillation Polish Impact — Spatial Control & Foot Stability", fontsize=13.5, fontweight="bold", color="#0F172A", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for p in out_paths:
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_style()
    dirs = [
        PROJECT_ROOT / "release" / "Kimodo-SOMA-RP-v1.2-Lite-KO" / "assets",
        PROJECT_ROOT / "release" / "kimodo-distill-repo" / "assets",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    plot_benchmark_overview([d / "benchmark_overview.png" for d in dirs])
    plot_distillation_stages([d / "distillation_stages.png" for d in dirs])
    print("Saved simplified charts!")


if __name__ == "__main__":
    main()
