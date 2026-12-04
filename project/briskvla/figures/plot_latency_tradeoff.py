"""Two-panel Accuracy vs. Latency Trade-off and Measured RTX 3080 Latency & Speedup figure.

Follows the figures4papers house style (``scientific-figure-making/references/api.md``
and ``design-theory.md``), consistent with ``project/briskvla/figures/make_figures.py``.

Regenerate from the briskvla repo root:

    uv run --with matplotlib python project/briskvla/figures/plot_latency_tradeoff.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent

# figures4papers semantic palette
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

TEACHER_DARK = "#272727"
NEUTRAL_MID = "#767676"

# Full RTX 3080 Laptop latency table (ms per 50-action chunk, batch 1)
RTX3080_LATENCY_TABLE = {
    "Teacher (SmolVLA)": {"layers": "0-15", "backbone": 16, "params": "98.2M", "K1": 113.2, "K10": 409.6},
    "8L early": {"layers": "0-7", "backbone": 16, "params": "49.1M", "K1": 98.3, "K10": 254.7},
    "8L spread": {"layers": "0,1,4,5,8,9,12,13", "backbone": 16, "params": "49.1M", "K1": 101.0, "K10": 253.5},
    "8L late": {"layers": "8-15", "backbone": 16, "params": "49.1M", "K1": 100.6, "K10": 256.5},
    "8L alternating": {"layers": "0,3,4,7,8,11,12,15", "backbone": 16, "params": "49.1M", "K1": 100.2, "K10": 252.7},
    "8L partial fuse": {"layers": "0,1,2,3,8,11,12,15", "backbone": 16, "params": "66.8M", "K1": 100.7, "K10": 254.4},
    "8L early fused": {"layers": "0-7", "backbone": 16, "params": "84.5M", "K1": 100.5, "K10": 254.8},
    "8L spread fused": {"layers": "0,1,4,5,8,9,12,13", "backbone": 16, "params": "84.5M", "K1": 100.0, "K10": 252.9},
    "8L alternating fused": {"layers": "0,3,4,7,8,11,12,15", "backbone": 16, "params": "84.5M", "K1": 100.8, "K10": 255.3},
    "8L early + backbone cut": {"layers": "0-7", "backbone": 8, "params": "49.1M", "K1": 83.0, "K10": 237.0},
    "8L early fused + backbone cut": {"layers": "0-7", "backbone": 8, "params": "84.5M", "K1": 83.1, "K10": 235.8},
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 13
    axes_linewidth: float = 1.8
    use_tex: bool = False
    font_family: tuple[str, ...] = ("Inter", "Liberation Sans", "Arial", "Helvetica", "DejaVu Sans")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    style = style or FigureStyle()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(style.font_family),
            "font.size": style.font_size,
            "axes.labelsize": style.font_size,
            "axes.titlesize": style.font_size + 1,
            "xtick.labelsize": style.font_size - 1.5,
            "ytick.labelsize": style.font_size - 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": style.axes_linewidth,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "legend.frameon": False,
            "legend.fontsize": style.font_size - 2.5,
            "text.usetex": style.use_tex,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def finalize_figure(
    fig,
    out_path: Path | str,
    formats: list[str] | None = None,
    dpi: int = 300,
    close: bool = True,
    pad: float = 0.12,
    tight_pad: float = 1.2,
) -> list[Path]:
    path = Path(out_path)
    if formats is None:
        formats = [path.suffix.lower().lstrip(".")] if path.suffix else ["png", "pdf"]
    stem = path.with_suffix("") if path.suffix else path
    stem.parent.mkdir(parents=True, exist_ok=True)
    if tight_pad is not None:
        fig.tight_layout(pad=tight_pad)
    saved = []
    for fmt in formats:
        dest = stem.with_suffix("." + fmt.lower())
        fig.savefig(
            dest,
            dpi=dpi,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=pad,
        )
        saved.append(dest)
    if close:
        plt.close(fig)
    for dest in saved:
        print(f"wrote {dest}")
    return saved


def _plot_tradeoff_panel(ax: plt.Axes) -> None:
    """Left panel: Accuracy vs. Latency Trade-off (K = 10 & K = 1)."""
    teacher_k10_lat = RTX3080_LATENCY_TABLE["Teacher (SmolVLA)"]["K10"]
    teacher_k1_lat = RTX3080_LATENCY_TABLE["Teacher (SmolVLA)"]["K1"]
    early_cut_k10_lat = RTX3080_LATENCY_TABLE["8L early + backbone cut"]["K10"]
    early_cut_k1_lat = RTX3080_LATENCY_TABLE["8L early + backbone cut"]["K1"]
    fused_cut_k10_lat = RTX3080_LATENCY_TABLE["8L early fused + backbone cut"]["K10"]
    fused_cut_k1_lat = RTX3080_LATENCY_TABLE["8L early fused + backbone cut"]["K1"]

    # Teacher K=10 reference line
    ax.axhline(82.0, color=NEUTRAL_MID, linestyle="--", linewidth=1.2, alpha=0.65, zorder=1)

    # Background student points: (latency_ms, success_pct, k_steps, category)
    # Categories: "fused" -> red_strong, "distilled" -> violet, "shallow" -> teal
    background_points = [
        # K = 10
        (fused_cut_k10_lat, 79.0, 10, "shallow"),
        (early_cut_k10_lat, 78.2, 10, "distilled"),
        (RTX3080_LATENCY_TABLE["8L spread"]["K10"], 77.8, 10, "distilled"),
        (RTX3080_LATENCY_TABLE["8L alternating fused"]["K10"], 76.3, 10, "fused"),
        (RTX3080_LATENCY_TABLE["8L spread"]["K10"], 72.0, 10, "shallow"),
        (RTX3080_LATENCY_TABLE["8L alternating"]["K10"], 71.3, 10, "distilled"),
        (RTX3080_LATENCY_TABLE["8L late"]["K10"], 70.8, 10, "distilled"),
        (RTX3080_LATENCY_TABLE["8L late"]["K10"], 63.0, 10, "shallow"),
        # K = 1
        (fused_cut_k1_lat, 74.5, 1, "shallow"),
        (fused_cut_k1_lat, 73.25, 1, "fused"),
        (RTX3080_LATENCY_TABLE["8L spread"]["K1"], 71.8, 1, "shallow"),
        (RTX3080_LATENCY_TABLE["8L spread"]["K1"], 69.8, 1, "distilled"),
        (RTX3080_LATENCY_TABLE["8L alternating"]["K1"], 69.5, 1, "shallow"),
        (RTX3080_LATENCY_TABLE["8L late"]["K1"], 62.0, 1, "distilled"),
        (RTX3080_LATENCY_TABLE["8L late"]["K1"], 59.0, 1, "shallow"),
    ]

    cat_colors = {
        "fused": PALETTE["red_strong"],
        "distilled": PALETTE["violet"],
        "shallow": PALETTE["teal"],
    }
    k_markers = {10: "o", 1: "^"}

    for lat, acc, k, cat in background_points:
        ax.scatter(
            lat,
            acc,
            s=58,
            marker=k_markers[k],
            color=cat_colors[cat],
            alpha=0.42,
            edgecolors="white",
            linewidths=0.6,
            zorder=2,
        )

    # Highlighted student points (full opacity, larger markers)
    highlights = [
        (fused_cut_k10_lat, 79.75, 10, PALETTE["red_strong"], 115),
        (early_cut_k10_lat, 75.8, 10, PALETTE["teal"], 95),
        (early_cut_k1_lat, 76.5, 1, PALETTE["teal"], 115),
    ]
    for lat, acc, k, color, size in highlights:
        ax.scatter(
            lat,
            acc,
            s=size,
            marker=k_markers[k],
            color=color,
            alpha=1.0,
            edgecolors=TEACHER_DARK,
            linewidths=0.9,
            zorder=4,
        )

    # Teacher stars
    ax.scatter(
        [teacher_k1_lat, teacher_k10_lat],
        [80.0, 82.0],
        s=190,
        marker="*",
        color=TEACHER_DARK,
        edgecolors=TEACHER_DARK,
        linewidths=0.6,
        zorder=5,
    )

    # Annotations
    ax.annotate(
        f"Teacher 16L (K=1)\n{teacher_k1_lat:.1f} ms · 80.0% ({teacher_k10_lat / teacher_k1_lat:.1f}×)",
        xy=(teacher_k1_lat, 80.0),
        xytext=(158, 84.3),
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=TEACHER_DARK,
        arrowprops=dict(arrowstyle="->", color=TEACHER_DARK, lw=1.2, shrinkA=4, shrinkB=6),
        zorder=6,
    )

    ax.annotate(
        f"Teacher 16L (K=10)\n{teacher_k10_lat:.1f} ms · 82.0%",
        xy=(teacher_k10_lat, 82.0),
        xytext=(348, 84.5),
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=TEACHER_DARK,
        arrowprops=dict(arrowstyle="->", color=TEACHER_DARK, lw=1.2, shrinkA=4, shrinkB=6),
        zorder=6,
    )

    ax.annotate(
        f"Distilled 8L Early Fused + Backbone Cut\n(K=10) {fused_cut_k10_lat:.1f} ms · 79.8% ({teacher_k10_lat / fused_cut_k10_lat:.2f}×)",
        xy=(fused_cut_k10_lat, 79.75),
        xytext=(334, 73.0),
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["red_strong"],
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#FDF2F2",
            edgecolor=PALETTE["red_2"],
            linewidth=1.1,
        ),
        arrowprops=dict(
            arrowstyle="->",
            color=PALETTE["red_strong"],
            lw=1.3,
            connectionstyle="arc3,rad=0.20",
            shrinkA=4,
            shrinkB=7,
        ),
        zorder=6,
    )

    ax.annotate(
        f"Shallow 8L Early + Backbone Cut\n(K=1) {early_cut_k1_lat:.1f} ms · 76.5% ({teacher_k10_lat / early_cut_k1_lat:.1f}×)",
        xy=(early_cut_k1_lat, 76.5),
        xytext=(168, 66.2),
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#EFF7F8",
            edgecolor=PALETTE["teal"],
            linewidth=1.1,
        ),
        arrowprops=dict(
            arrowstyle="->",
            color=PALETTE["teal"],
            lw=1.3,
            connectionstyle="arc3,rad=-0.18",
            shrinkA=4,
            shrinkB=7,
        ),
        zorder=6,
    )

    # Bottom cluster annotations
    ax.text(
        98,
        56.6,
        "K = 1 cluster\n(83–113 ms)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color=NEUTRAL_MID,
        fontweight="medium",
    )
    ax.text(
        247,
        56.6,
        "8L K = 10 cluster\n(236–257 ms)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color=NEUTRAL_MID,
        fontweight="medium",
    )

    # Legend in lower-right
    legend_handles = [
        Line2D([0], [0], marker="*", color="w", label="Teacher (16L)", markerfacecolor=TEACHER_DARK, markeredgecolor=TEACHER_DARK, markersize=10),
        Line2D([0], [0], marker="o", color="w", label="FFN Fused 8L", markerfacecolor=PALETTE["red_strong"], markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Distilled 8L", markerfacecolor=PALETTE["violet"], markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Shallow 8L", markerfacecolor=PALETTE["teal"], markersize=7),
        Line2D([0], [0], marker="o", color="w", label="K=10 (circle)", markerfacecolor=NEUTRAL_MID, markersize=6.5),
        Line2D([0], [0], marker="^", color="w", label="K=1 (triangle)", markerfacecolor=NEUTRAL_MID, markersize=6.5),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["neutral"],
        framealpha=0.95,
        fontsize=8.6,
        handletextpad=0.45,
        borderpad=0.5,
        labelspacing=0.32,
    )
    leg.get_frame().set_linewidth(0.9)

    ax.set_xlim(55, 455)
    ax.set_ylim(55.5, 87.5)
    ax.set_xticks([100, 150, 200, 250, 300, 350, 400, 450])
    ax.set_yticks([60, 65, 70, 75, 80, 85])
    ax.grid(True, linestyle="-", linewidth=0.6, color=PALETTE["neutral"], alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Latency per 50-action chunk (ms, RTX 3080 Laptop, batch 1)  ← faster", labelpad=8)
    ax.set_ylabel("LIBERO 4-Suite Avg Success (%)  ↑", labelpad=8)
    ax.set_title("Accuracy vs. Latency Trade-off (K = 10 & K = 1)", fontweight="bold", pad=12)


def _plot_latency_bars_panel(ax: plt.Axes) -> None:
    """Right panel: Measured RTX 3080 Latency & Speedup."""
    teacher_base = RTX3080_LATENCY_TABLE["Teacher (SmolVLA)"]["K10"]

    # Ordered bottom-to-top for ax.barh, with an explicit vertical gap between K=1 and K=10
    bars_spec = [
        # Bottom group (K = 1)
        ("8L Early Fused + Cut (K=1)", RTX3080_LATENCY_TABLE["8L early fused + backbone cut"]["K1"], PALETTE["red_strong"], 0.0),
        ("8L Early + Cut (K=1)", RTX3080_LATENCY_TABLE["8L early + backbone cut"]["K1"], PALETTE["teal"], 1.0),
        ("8L Early (K=1)", RTX3080_LATENCY_TABLE["8L early"]["K1"], PALETTE["blue_secondary"], 2.0),
        ("Teacher 16L (K=1)", RTX3080_LATENCY_TABLE["Teacher (SmolVLA)"]["K1"], TEACHER_DARK, 3.0),
        # Top group (K = 10)
        ("8L Early Fused + Cut (K=10)", RTX3080_LATENCY_TABLE["8L early fused + backbone cut"]["K10"], PALETTE["red_strong"], 4.4),
        ("8L Early Fused (K=10)", RTX3080_LATENCY_TABLE["8L early fused"]["K10"], PALETTE["red_2"], 5.4),
        ("8L Early (K=10)", RTX3080_LATENCY_TABLE["8L early"]["K10"], PALETTE["blue_secondary"], 6.4),
        ("Teacher 16L (K=10)", RTX3080_LATENCY_TABLE["Teacher (SmolVLA)"]["K10"], TEACHER_DARK, 7.4),
    ]

    ys = [row[3] for row in bars_spec]
    vals = [row[1] for row in bars_spec]
    colors = [row[2] for row in bars_spec]
    labels = [row[0] for row in bars_spec]

    ax.barh(
        ys,
        vals,
        height=0.66,
        color=colors,
        edgecolor="black",
        linewidth=1.0,
        zorder=3,
    )

    # Divider line between K=10 and K=1 groups
    ax.axhline(3.7, color=PALETTE["neutral"], linestyle="--", linewidth=1.1, zorder=1)

    for label, val, color, y in bars_spec:
        speedup = teacher_base / val
        text_color = PALETTE["red_strong"] if color == PALETTE["red_2"] else color
        ax.text(
            val + 8.0,
            y,
            f"{val:.1f} ms ({speedup:.2f}×)",
            ha="left",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color=text_color,
            zorder=4,
        )

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlim(0, 565)
    ax.set_ylim(-0.6, 8.1)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.grid(True, axis="x", linestyle="-", linewidth=0.6, color=PALETTE["neutral"], alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Latency (ms per chunk)  ← faster", labelpad=8)
    ax.set_title("Measured RTX 3080 Latency & Speedup", fontweight="bold", pad=12)


def main() -> None:
    apply_publication_style(FigureStyle(font_size=12.5, axes_linewidth=1.8))
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(16.0, 6.2),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.44},
    )
    _plot_tradeoff_panel(ax_left)
    _plot_latency_bars_panel(ax_right)
    finalize_figure(
        fig,
        FIG_DIR / "fig_latency_tradeoff",
        formats=["png", "pdf"],
        dpi=300,
        pad=0.14,
        tight_pad=None,
    )


if __name__ == "__main__":
    main()
