# SPDX-License-Identifier: Apache-2.0
"""Generate publication-quality benchmark & ablation charts for Kimodo-SOMA-RP-v1.2-Lite."""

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
            "font.size": 10.5,
            "axes.titlesize": 12,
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
    """Hero 3-panel chart: (A) Official Content R@3 EN & KO, (B) Speed/NFE Compression, (C) VRAM Footprint."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Colors
    c_off = "#64748B"   # Slate (Official 100st 8B)
    c_en = "#0EA5E9"    # Vivid Sky Blue (Lite EN)
    c_ko = "#8B5CF6"    # Vivid Violet (Lite KO-Only)
    c_gt = "#10B981"    # Emerald (GT ref)

    # --- Panel A: Official Content Text-Following R@3 (%) ---
    ax = axes[0]
    splits = ["Overview\n(n=917)", "Timeline Single\n(n=917)", "Timeline Multi\n(n=789)"]
    x = np.arange(len(splits))
    w = 0.25

    gt_vals = [89.20, 86.37, 88.21]
    off_vals = [79.83, 72.19, 81.75]
    lite_en = [80.59, 75.25, 79.47]
    lite_ko = [79.06, 71.86, 78.96]

    b1 = ax.bar(x - w, off_vals, width=w, label="Official 100-step 8B (EN, 300 NFE)", color=c_off, edgecolor="white", linewidth=0.8, zorder=3)
    b2 = ax.bar(x, lite_en, width=w, label="Lite 4-step 0.6B (EN, 4 NFE)", color=c_en, edgecolor="white", linewidth=0.8, zorder=3)
    b3 = ax.bar(x + w, lite_ko, width=w, label="Lite 4-step 0.6B (KO-Only*, 4 NFE)", color=c_ko, edgecolor="white", linewidth=0.8, zorder=3)

    # GT reference markers
    for xi, gv in zip(x, gt_vals):
        ax.plot([xi - 0.38, xi + 0.38], [gv, gv], color=c_gt, linestyle="--", linewidth=1.6, zorder=4)
    ax.plot([], [], color=c_gt, linestyle="--", linewidth=1.6, label="Ground Truth Ceiling")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontweight="bold")
    ax.set_ylim(60, 95)
    ax.set_ylabel("TMR Retrieval R@3 (%) ↑")
    ax.set_title("A. Official Text-Following (0.00% Leakage)", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8.2)

    # --- Panel B: End-to-End Inference Latency (log scale) ---
    ax = axes[1]
    labels_b = ["Official\n300 NFE\n(Llama3-8B)", "Lite FP32\n4 NFE\n(Qwen3-0.6B)", "Lite BF16\n4 NFE\n(Qwen3-0.6B)"]
    lat_ms = [3280.0, 70.3, 55.4]
    cols_b = [c_off, c_en, "#06B6D4"]
    bars_b = ax.bar(labels_b, lat_ms, width=0.52, color=cols_b, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(20, 8000)
    ax.set_ylabel("Latency per 4s Clip (ms, log) ↓")
    ax.set_title("B. Inference Speed (75× Fewer NFE)", pad=10)
    ax.grid(axis="y", which="major", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    speed_tags = ["1.0×", "46.7× faster", "59.2× faster"]
    for bar, val, tag in zip(bars_b, lat_ms, speed_tags):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:,.0f} ms\n({tag})", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")

    # --- Panel C: GPU Memory (Peak VRAM) ---
    ax = axes[2]
    cats = ["Text Encoder", "Full Pipeline\nPeak VRAM"]
    xc = np.arange(len(cats))
    wc = 0.32
    off_vram = [15.21, 17.20]
    lite_vram = [1.37, 2.27]

    bc1 = ax.bar(xc - wc / 2, off_vram, width=wc, label="Official (Llama3-8B)", color=c_off, edgecolor="white", zorder=3)
    bc2 = ax.bar(xc + wc / 2, lite_vram, width=wc, label="Lite (Qwen3-0.6B, BF16)", color=c_en, edgecolor="white", zorder=3)

    for bar, val in zip(bc1, off_vram):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.2f} GB", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")
    for bar, val, ratio in zip(bc2, lite_vram, ["11.1×↓", "7.6×↓"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.2f} GB\n({ratio})", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0369A1")

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontweight="bold")
    ax.set_ylim(0, 21.5)
    ax.set_ylabel("GPU VRAM (GB) ↓")
    ax.set_title("C. Memory Compression", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Kimodo-SOMA-RP-v1.2-Lite — Official 22,474-Case Benchmark & Efficiency Summary", fontsize=14, fontweight="bold", color="#0F172A", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for p in out_paths:
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_distillation_stages(out_paths: list[Path]) -> None:
    """2-panel technical ablation chart: (A) Constrained Error Reduction (Stage 2 -> Stage 3), (B) Foot Skate & Contact Quality."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9))
    fig.patch.set_facecolor("#FFFFFF")

    # --- Panel A: Constrained Motion Error (cm ↓) on Content Split ---
    ax = axes[0]
    metrics = ["With-Text\nFull-Body", "With-Text\nEnd-Effector", "With-Text\n2D Root", "No-Text\nFull-Body", "No-Text\nEnd-Effector", "No-Text\n2D Root"]
    x = np.arange(len(metrics))
    w = 0.26

    s2_dmd2 = [20.11, 20.99, 18.69, 20.22, 20.90, 19.76]
    s3_lite = [7.18, 6.22, 7.57, 6.77, 6.93, 7.94]
    official = [2.97, 3.22, 4.66, 2.99, 3.15, 4.50]

    b1 = ax.bar(x - w, s2_dmd2, width=w, label="Stage 2 DMD2 (Before Polish, 4 NFE)", color="#F97316", edgecolor="white", zorder=3)
    b2 = ax.bar(x, s3_lite, width=w, label="Final Clean Lite (Stage 3 Polish, 4 NFE)", color="#0EA5E9", edgecolor="white", zorder=3)
    b3 = ax.bar(x + w, official, width=w, label="Official 100-step 8B (300 NFE)", color="#64748B", edgecolor="white", zorder=3)

    for bars, col in [(b1, "#9A3412"), (b2, "#0369A1"), (b3, "#334155")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 27.5)
    ax.set_ylabel("Position Error (cm) ↓")
    ax.set_title("A. Stage 3 Constrained Polish Impact (Content Split)", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, bbox_to_anchor=(0.5, 0.99))

    # --- Panel B: Foot Skate (cm/s ↓) & Foot Contact Score (↑) ---
    ax = axes[1]
    models = ["Ground Truth", "Official 100st\n(300 NFE)", "Stage 2 DMD2\n(4 NFE)", "Final Lite EN\n(4 NFE)", "Final Lite KO\n(4 NFE)"]
    xm = np.arange(len(models))
    skate_ov = [1.849, 3.331, 5.736, 4.377, 4.268]
    skate_mu = [1.711, 2.965, 5.251, 3.703, 3.645]
    contact_ov = [1.000, 0.982, 0.965, 0.969, 0.969]

    wm = 0.32
    bs1 = ax.bar(xm - wm / 2, skate_ov, width=wm, label="Overview Skate (cm/s ↓)", color="#3B82F6", edgecolor="white", zorder=3)
    bs2 = ax.bar(xm + wm / 2, skate_mu, width=wm, label="Multi-Event Skate (cm/s ↓)", color="#06B6D4", edgecolor="white", zorder=3)

    for bars in (bs1, bs2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B")

    ax.set_xticks(xm)
    ax.set_xticklabels(models, fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, 8.0)
    ax.set_ylabel("Foot Skate Velocity (cm/s, raw no post-proc) ↓")
    ax.set_title("B. Physical Motion Quality — Foot Skate & Contact", pad=10)
    ax.grid(axis="y", linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(xm, contact_ov, color="#EF4444", marker="o", linewidth=2.2, markersize=6.5, label="Foot Contact Score ↑", zorder=5)
    for idx_c, (xi, cv) in enumerate(zip(xm, contact_ov)):
        dy = -0.0055 if idx_c >= 3 else 0.0042
        va = "top" if idx_c >= 3 else "bottom"
        ax2.text(
            xi, cv + dy, f"{cv:.3f}",
            ha="center", va=va, fontsize=8.2, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=6,
        )
    ax2.set_ylim(0.92, 1.035)
    ax2.set_ylabel("Foot Contact Score ↑", color="#B91C1C")
    ax2.tick_params(axis="y", colors="#B91C1C")
    ax2.spines["top"].set_visible(False)

    # Combined legend cleanly in upper right
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2)

    fig.suptitle("3-Stage Distillation Ablation — Constrained Control & 3D Foot-Skate Polish", fontsize=13.5, fontweight="bold", color="#0F172A", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    for p in out_paths:
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_style()
    dirs = [
        PROJECT_ROOT / "release" / "Kimodo-SOMA-RP-v1.2-Lite" / "assets",
        PROJECT_ROOT / "release" / "kimodo-distill-repo" / "assets",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    plot_benchmark_overview([d / "benchmark_overview.png" for d in dirs])
    plot_distillation_stages([d / "distillation_stages.png" for d in dirs])
    print("Saved benchmark_overview.png and distillation_stages.png to all 3 folders!")


if __name__ == "__main__":
    main()
