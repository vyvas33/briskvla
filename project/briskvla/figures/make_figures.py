"""Poster figures for BriskVLA, using the figures4papers house style.

figures4papers (https://github.com/ChenLiu-1996/figures4papers) does not ship an
importable plotting package. The helpers below follow
``scientific-figure-making/references/api.md``: ``PALETTE``, ``FigureStyle``,
``apply_publication_style``, ``create_subplots``, ``make_grouped_bar``,
``annotate_bars``, and ``finalize_figure``. There is no diagram primitive in that
API, so the layer figure is drawn with the same style and export path.

Regenerate from the briskvla repo:

    uv run --extra briskvla --with matplotlib python project/briskvla/figures/make_figures.py

Every plotted number is copied from the repo. Do not replace these arrays with
rounded slide values.

LIBERO success (%): ``README.md`` "Results: 8-Layer Models on LIBERO", confirmed
in ``project/briskvla/README.md``. Distilled early / spread / late are the
``same_depth`` runs. The ``uniform`` spread and alternating rows are a different
experiment and are not plotted.

Latency (ms, medians): ``HANDOFF.md`` Table A′ (RTX 3080 Laptop, SM clock locked
at 1410 MHz, batch 1). These are the measurements behind the slide's rounded
417 / 108 / 258 ms. The 5080 numbers in the project README are denoising-only
and are not mixed into this chart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent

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
# Design-theory neutral for a reference bar. Too dark to be ``PALETTE["neutral"]``.
TEACHER = "#4D4D4D"
DEFAULT_COLORS = [
    PALETTE["blue_main"],
    PALETTE["green_3"],
    PALETTE["red_strong"],
    PALETTE["teal"],
    PALETTE["violet"],
    PALETTE["neutral"],
]

SUITES = ["Spatial", "Object", "Goal", "Long", "Average"]

# README.md table. Last entry is the published average, not a recomputed mean.
LIBERO = {
    10: {
        "Teacher 16L": [79, 91, 89, 69, 82.0],
        "Student early": [79, 87, 83, 64, 78.2],
        "Student spread": [78, 79, 79, 75, 77.8],
        "Shallow early": [75, 87, 74, 67, 75.8],
        "Shallow spread": [62, 79, 78, 69, 72.0],
    },
    3: {
        "Teacher 16L": [76, 90, 89, 71, 81.5],
        "Student early": [68, 42, 52, 52, 53.5],
        "Student spread": [55, 64, 71, 49, 59.8],
        "Shallow early": [85, 79, 78, 74, 79.0],
        "Shallow spread": [66, 84, 77, 71, 74.5],
    },
}
# Placement averages only (same README rows, plus late, which the suite chart omits).
PLACEMENT_AVG = {
    10: {"Distilled student": [78.2, 77.8, 70.8], "Shallow (no distillation)": [75.8, 72.0, 63.0]},
    3: {"Distilled student": [53.5, 59.8, 58.3], "Shallow (no distillation)": [79.0, 74.5, 62.8]},
}
TEACHER_AVG = {10: 82.0, 3: 81.5}

# HANDOFF.md Table A′. Keys are denoising steps K.
LATENCY_3080 = {
    "Teacher 16L": {10: 416.59, 3: 178.00, 1: 107.65},
    "8L spread": {10: 256.37, 3: 131.75, 1: 93.15},
}
# Same table, not drawn as extra series (within 3 ms of spread at K=10).
LATENCY_3080_OTHER_K10 = {"8L early": 257.93, "8L late": 258.87}

SPREAD = [0, 1, 4, 5, 8, 9, 12, 13]
EARLY = list(range(8))
LATE = list(range(8, 16))
ALTERNATING = [0, 3, 4, 7, 8, 11, 12, 15]

SUCCESS_COLORS = [
    TEACHER,
    PALETTE["blue_main"],
    PALETTE["blue_secondary"],
    PALETTE["teal"],
    PALETTE["green_3"],
]
PLACEMENT_COLORS = [PALETTE["blue_main"], PALETTE["teal"]]


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.5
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
            "axes.titlesize": style.font_size,
            "xtick.labelsize": style.font_size - 1,
            "ytick.labelsize": style.font_size - 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": style.axes_linewidth,
            "xtick.major.width": 1.6,
            "ytick.major.width": 1.6,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "legend.frameon": False,
            "legend.fontsize": style.font_size - 2,
            "text.usetex": style.use_tex,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def create_subplots(nrows: int = 1, ncols: int = 1, figsize=None, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, np.atleast_1d(axes).ravel()


def _as_1d(values, n: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"{name} must be 1D with length {n}, got shape {arr.shape}")
    return arr


def annotate_bars(ax, bars, fmt: str = "{:.2f}", fontsize: int = 10, padding: int = 3) -> None:
    for bar in bars:
        height = bar.get_height()
        if not np.isfinite(height):
            continue
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, padding),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def make_grouped_bar(
    ax,
    categories,
    series,
    labels,
    ylabel: str = "Value",
    colors=None,
    annotate: bool = False,
    bar_linewidth: float = 1.2,
):
    categories = list(categories)
    arrays = [_as_1d(values, len(categories), f"series[{i}]") for i, values in enumerate(series)]
    if len(labels) != len(arrays):
        raise ValueError("labels and series must have the same length")
    palette = list(colors) if colors is not None else list(DEFAULT_COLORS)
    n = len(arrays)
    width = 0.82 / n
    x = np.arange(len(categories))
    last = None
    for i, (vals, lab) in enumerate(zip(arrays, labels, strict=True)):
        offset = (i - (n - 1) / 2) * width
        last = ax.bar(
            x + offset,
            vals,
            width * 0.92,
            label=lab,
            color=palette[i % len(palette)],
            edgecolor="black",
            linewidth=bar_linewidth,
            zorder=3,
        )
        if annotate:
            annotate_bars(ax, last, fmt="{:.1f}", fontsize=max(8, plt.rcParams["font.size"] - 6))
    ax.set_xticks(x, categories)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    return last


def finalize_figure(fig, out_path, formats=None, dpi: int = 300, close: bool = True, pad: float = 0.05, **kwargs):
    supported = {"pdf", "svg", "eps", "png", "jpg", "jpeg", "tif", "tiff"}
    path = Path(out_path)
    if formats is None:
        formats = [path.suffix.lower().lstrip(".")] if path.suffix else ["pdf", "svg", "eps"]
    unknown = [fmt for fmt in formats if fmt.lower() not in supported]
    if unknown:
        raise ValueError(f"unsupported formats: {unknown}")
    stem = path.with_suffix("") if path.suffix else path
    stem.parent.mkdir(parents=True, exist_ok=True)
    if kwargs.get("tight", True):
        fig.tight_layout(pad=kwargs.get("tight_pad", 1.15))
    saved = []
    for fmt in formats:
        dest = stem.with_suffix("." + fmt.lower())
        fig.savefig(
            dest,
            dpi=dpi,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=max(pad, 0.12),
        )
        saved.append(dest)
    if close:
        plt.close(fig)
    for dest in saved:
        print(f"wrote {dest}")
    return saved


def _luminance(rgba) -> float:
    def linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in rgba[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _fmt_success(value: float) -> str:
    rounded = round(value)
    if math.isclose(value, rounded, abs_tol=0.05):
        return f"{int(rounded)}"
    return f"{value:.1f}"


def _label_inside_bars(ax, fontsize: int = 13) -> None:
    """Horizontal value labels inside the top of each bar."""
    for container in ax.containers:
        for bar in container:
            height = bar.get_height()
            if not np.isfinite(height) or height < 12:
                continue
            color = "black" if _luminance(bar.get_facecolor()) > 0.20 else "white"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height - 1.8,
                _fmt_success(height),
                ha="center",
                va="top",
                fontsize=fontsize,
                color=color,
                zorder=4,
            )


def _footnote(fig, text: str, fontsize: int = 11) -> None:
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=fontsize, color="#4D4D4D")


def plot_latency() -> None:
    apply_publication_style(FigureStyle(font_size=20, axes_linewidth=2.6))
    fig, axes = create_subplots(1, 1, figsize=(11.2, 6.4))
    ax = axes[0]
    ks = [10, 3, 1]
    labels = ["Teacher 16L", "8L spread"]
    series = [[LATENCY_3080[name][k] for k in ks] for name in labels]
    make_grouped_bar(
        ax,
        ["10 steps", "3 steps", "1 step"],
        series,
        ["SmolVLA teacher, 16 expert layers", "8 expert layers, spread"],
        ylabel="Latency per action chunk (ms)",
        colors=[TEACHER, PALETTE["blue_main"]],
        bar_linewidth=1.4,
    )
    for container in ax.containers:
        annotate_bars(ax, container, fmt="{:.1f}", fontsize=15, padding=4)
    ax.set_ylim(0, 500)
    ax.set_xlim(-0.6, 2.6)
    ax.legend(loc="upper right", fontsize=14)
    ax.set_title("Fewer denoising steps vs fewer expert layers", pad=12)
    _footnote(
        fig,
        "RTX 3080 Laptop, SM clock locked at 1410 MHz, batch 1, medians (HANDOFF.md Table A′).\n"
        "Early and late 8-layer models at 10 steps are 257.9 ms and 258.9 ms. "
        "The slide’s 417 / 108 / 258 ms are these medians rounded.\n"
        "FFN-fused latency was not measured on this GPU, so it is omitted.",
        fontsize=11,
    )
    finalize_figure(fig, FIG_DIR / "fig_poster_latency", formats=["png", "pdf"], dpi=300, tight_pad=1.0)


def plot_libero() -> None:
    """One panel per suite so five model bars stay wide enough for horizontal labels.

    This is the ImmunoStruct small-multiple bar layout (color = method, shared legend).
    A single grouped axis made the bars too narrow for readable numbers.
    """
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.0))
    names = list(LIBERO[10])
    fig, axes = create_subplots(2, 5, figsize=(20.0, 8.0), sharey=True)
    for col, suite in enumerate(SUITES):
        for row, k in enumerate((10, 3)):
            ax = axes[row * 5 + col]
            vals = [LIBERO[k][name][col] for name in names]
            bars = ax.bar(
                np.arange(len(names)),
                vals,
                color=SUCCESS_COLORS,
                edgecolor="black",
                linewidth=0.9,
                width=0.84,
                zorder=3,
            )
            ax.set_xlim(-0.55, len(names) - 0.45)
            ax.set_xticks([])
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            for bar, value in zip(bars, vals, strict=True):
                # Inside the bar so a label cannot spill into the next suite panel.
                ink = "black" if _luminance(bar.get_facecolor()) > 0.20 else "white"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value - 2.0,
                    _fmt_success(value),
                    ha="center",
                    va="top",
                    fontsize=12,
                    color=ink,
                    zorder=4,
                )
            if col == 0:
                ax.set_ylabel(f"K = {k}\nLIBERO success (%)")
            if row == 0:
                ax.set_title(suite, fontsize=16, fontweight="bold" if suite == "Average" else "medium", pad=8)
    handles = [
        Patch(facecolor=color, edgecolor="black", label=name) for color, name in zip(SUCCESS_COLORS, names, strict=True)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), fontsize=14)
    _footnote(
        fig,
        "README.md, 100 episodes per suite, seed 1000, n_action_steps = 10. "
        "Bar order matches the legend. Distilled students are the same_depth runs. "
        "Late averages are in the placement figure. Alternating, FFN fusion, and K = 1 are omitted.",
        fontsize=11,
    )
    finalize_figure(fig, FIG_DIR / "fig_poster_libero", formats=["png", "pdf"], dpi=300, tight_pad=1.05)


def plot_placement_success() -> None:
    apply_publication_style(FigureStyle(font_size=18, axes_linewidth=2.4))
    fig, axes = create_subplots(1, 2, figsize=(12.4, 6.2))
    categories = ["Early", "Spread", "Late"]
    for ax, k in zip(axes, (10, 3), strict=True):
        block = PLACEMENT_AVG[k]
        make_grouped_bar(
            ax,
            categories,
            list(block.values()),
            list(block.keys()),
            ylabel="Average LIBERO success (%)" if k == 10 else "",
            colors=PLACEMENT_COLORS,
            bar_linewidth=1.2,
        )
        _label_inside_bars(ax, fontsize=13)
        ax.axhline(TEACHER_AVG[k], color=TEACHER, linestyle="--", linewidth=2.0, zorder=2)
        ax.set_ylim(0, 100)
        ax.set_title(f"K = {k}", pad=8)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    teacher_line = Line2D([0], [0], color=TEACHER, linestyle="--", linewidth=2.0, label="Teacher 16L")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles + [teacher_line],
        labels + [f"Teacher 16L ({TEACHER_AVG[10]:.1f} at K=10, {TEACHER_AVG[3]:.1f} at K=3)"],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.05),
        fontsize=14,
    )
    _footnote(
        fig,
        "Published averages from README.md (400 episodes). "
        "Early is layers 0–7, spread is 0, 1, 4, 5, 8, 9, 12, 13, late is 8–15. "
        "At K = 3 the shallow early model (79.0) stays near the teacher; distilled students do not.",
        fontsize=11,
    )
    finalize_figure(fig, FIG_DIR / "fig_poster_placement_success", formats=["png", "pdf"], dpi=300, tight_pad=1.1)


def plot_layer_placement() -> None:
    """Which 8 of the 16 expert depths are kept. No f4p flow primitive, so this is a styled grid."""
    apply_publication_style(FigureStyle(font_size=13, axes_linewidth=2.0))
    fig, ax = plt.subplots(figsize=(14.6, 7.4))
    joint = PALETTE["blue_main"]
    cross = PALETTE["teal"]
    backbone_face = "#E6EEF6"
    empty_edge = PALETTE["neutral"]
    arrow_c = "#A67C00"  # darkened highlight gold so the K/V cue stays visible on white

    cell_w, cell_h = 0.78, 0.62
    pitch = 1.0
    rows = [
        ("Backbone (frozen)", "layers 0–15 always run", None),
        ("Teacher expert", "one expert layer at every depth", list(range(16))),
        ("Spread", "0, 1, 4, 5, 8, 9, 12, 13", SPREAD),
        ("Early", "0–7", EARLY),
        ("Late", "8–15", LATE),
        ("Alternating", "0, 3, 4, 7, 8, 11, 12, 15", ALTERNATING),
    ]
    top = 6.15
    row_gap = 1.05

    def cell_xy(depth: int, row: int) -> tuple[float, float]:
        return depth * pitch, top - row * row_gap

    for depth in range(16):
        x, _ = cell_xy(depth, 0)
        kind = "J" if depth % 2 == 0 else "C"
        ax.text(x + cell_w / 2, top + cell_h + 0.42, str(depth), ha="center", va="bottom", fontsize=12, color=TEACHER)
        ax.text(
            x + cell_w / 2,
            top + cell_h + 0.16,
            kind,
            ha="center",
            va="bottom",
            fontsize=11,
            color=joint if kind == "J" else cross,
            fontweight="bold",
        )

    for row, (name, detail, kept) in enumerate(rows):
        y = top - row * row_gap
        ax.text( -0.28, y + cell_h / 2 + 0.08, name, ha="right", va="center", fontsize=13, fontweight="bold")
        ax.text(-0.28, y + cell_h / 2 - 0.22, detail, ha="right", va="center", fontsize=10, color="#4D4D4D")
        for depth in range(16):
            x, yb = cell_xy(depth, row)
            even = depth % 2 == 0
            if kept is None:
                ax.add_patch(
                    Rectangle((x, yb), cell_w, cell_h, facecolor=backbone_face, edgecolor=joint, linewidth=1.3, zorder=2)
                )
                ax.add_patch(
                    Rectangle(
                        (x, yb + cell_h * 0.72),
                        cell_w,
                        cell_h * 0.28,
                        facecolor=joint if even else cross,
                        edgecolor=joint,
                        linewidth=0.6,
                        zorder=3,
                    )
                )
            elif depth in kept:
                ax.add_patch(
                    Rectangle(
                        (x, yb),
                        cell_w,
                        cell_h,
                        facecolor=joint if even else cross,
                        edgecolor="black",
                        linewidth=1.15,
                        zorder=2,
                    )
                )
            else:
                ax.add_patch(
                    Rectangle(
                        (x, yb),
                        cell_w,
                        cell_h,
                        facecolor="white",
                        edgecolor=empty_edge,
                        linewidth=1.15,
                        linestyle=(0, (2.2, 1.6)),
                        zorder=2,
                    )
                )
        if row == 0:
            for depth in range(16):
                x, yb = cell_xy(depth, 0)
                ax.add_patch(
                    FancyArrowPatch(
                        (x + cell_w / 2, yb - 0.02),
                        (x + cell_w / 2, yb - 0.28),
                        arrowstyle="-|>",
                        mutation_scale=7,
                        linewidth=1.0,
                        color=arrow_c,
                        shrinkA=0,
                        shrinkB=0,
                        zorder=1,
                    )
                )

    ax.text(
        -0.28,
        top - 0.34,
        "reads K/V",
        ha="right",
        va="center",
        fontsize=10,
        color=arrow_c,
        fontweight="bold",
    )
    ax.set_xlim(-5.55, 16 * pitch - 0.05)
    ax.set_ylim(top - (len(rows) - 1) * row_gap - 0.85, top + cell_h + 0.85)
    ax.set_axis_off()
    handles = [
        Patch(facecolor=backbone_face, edgecolor=joint, label="Frozen VLM backbone"),
        Patch(facecolor=joint, edgecolor="black", label="Joint attention (even depth)"),
        Patch(facecolor=cross, edgecolor="black", label="Cross-attention (odd depth)"),
        Patch(facecolor="white", edgecolor=empty_edge, linestyle="--", label="Expert layer removed"),
        Line2D([0], [0], color=arrow_c, marker="v", linestyle="-", markersize=6, label="Reads that layer's keys and values"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.62, -0.02),
        ncol=3,
        fontsize=11,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.3,
    )
    fig.suptitle("Which 8 expert layers are kept", fontsize=18, fontweight="bold", y=0.995)
    _footnote(
        fig,
        "Layouts: project/briskvla/README.md. "
        "Expert layer i reads the keys and values of frozen backbone layer i "
        "(configuration_smolvla.py). Even depths are joint self-attention and odd depths "
        "are cross-attention because self_attn_every_n_layers = 2.",
        fontsize=10.5,
    )
    finalize_figure(
        fig,
        FIG_DIR / "fig_poster_layer_placement",
        formats=["png", "pdf"],
        dpi=300,
        tight=False,
        pad=0.15,
    )


def plot_slide5_latency() -> None:
    """Related-work slide: backbone plus expert cost for three latency points.

    Times are HANDOFF.md Table A′ medians (RTX 3080 Laptop, SM clock locked at
    1410 MHz, batch 1), labeled to one decimal. Orange bar length is proportional
    to those medians. The navy block is the same width on every row.
    """
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.0))
    fig = plt.figure(figsize=(13.0, 5.5))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.5)
    ax.set_axis_off()

    navy = PALETTE["blue_main"]
    orange = PALETTE["red_strong"]
    # teacher 16L K=10, teacher 16L K=1, 8L spread K=10
    rows = (
        ("SmolVLA", "16 expert layers × 10 denoising steps", 416.59, "416.6 ms"),
        ("Fewer steps", "1 denoising step of 16 layers", 107.65, "107.7 ms"),
        ("Fewer layers", "10 denoising steps of 8 layers", 256.37, "256.4 ms"),
    )
    backbone_x, backbone_w, bar_h = 2.45, 1.20, 0.70
    orange_x = backbone_x + backbone_w + 0.08
    orange_max_w = 6.55
    scale = orange_max_w / rows[0][2]
    centers = (4.20, 2.72, 1.28)

    ax.text(2.45, 5.15, "Fewer steps or fewer layers", ha="left", va="center", fontsize=20, fontweight="bold")

    for (name, detail, ms, label), y in zip(rows, centers, strict=True):
        ax.text(2.25, y, name, ha="right", va="center", fontsize=18, fontweight="bold")
        ax.add_patch(
            Rectangle(
                (backbone_x, y - bar_h / 2),
                backbone_w,
                bar_h,
                facecolor=navy,
                edgecolor="black",
                linewidth=1.5,
                zorder=2,
            )
        )
        ax.text(backbone_x + backbone_w / 2, y, "VLM", ha="center", va="center", fontsize=13, color="white", zorder=3)
        width = ms * scale
        ax.add_patch(
            Rectangle(
                (orange_x, y - bar_h / 2),
                width,
                bar_h,
                facecolor=orange,
                edgecolor="black",
                linewidth=1.5,
                zorder=2,
            )
        )
        ax.text(
            orange_x,
            y - bar_h / 2 - 0.08,
            detail,
            ha="left",
            va="top",
            fontsize=13,
            color="#4D4D4D",
        )
        ax.text(12.70, y, label, ha="right", va="center", fontsize=20, fontweight="bold")

    ax.text(
        0.35,
        0.18,
        "RTX 3080 Laptop, SM clock locked at 1410 MHz, batch 1 (HANDOFF.md Table A′). "
        "The slide’s 417 / 108 / 258 ms are these medians rounded.",
        ha="left",
        va="center",
        fontsize=11,
        color="#4D4D4D",
    )
    finalize_figure(
        fig,
        FIG_DIR / "fig_slide5_latency",
        formats=["png", "pdf"],
        dpi=300,
        tight=False,
        pad=0.06,
    )


def plot_latency_10slots() -> None:
    """One teacher chunk on the RTX 3080: backbone, then 10 equal denoising steps.

    HANDOFF.md Table A′ (batch 1, SM clock locked at 1410 MHz), teacher 16L:
    prefix fit 73.81 ms, per-step fit 34.34 ms, K=10 wall median 416.59 ms.
    73.81 + 10 × 34.34 = 417.21, which is not the wall time. The notes' K=10
    denoising total of 336.36 ms is not 10 × 34.34, so the slots are not sized
    from it. The repo has no ten distinct step times.
    """
    prefix_ms = 73.81
    step_ms = 34.34
    n_steps = 10
    wall_ms = 416.59
    component_ms = prefix_ms + n_steps * step_ms
    orange = "#E07A2F"

    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.2))
    fig, ax = plt.subplots(figsize=(13.2, 4.8))
    bar_y, bar_h = 0.0, 1.0
    backbone = ax.add_patch(
        Rectangle(
            (0.0, bar_y),
            prefix_ms,
            bar_h,
            facecolor=PALETTE["blue_main"],
            edgecolor="black",
            linewidth=1.6,
            zorder=3,
        )
    )
    steps = []
    for i in range(n_steps):
        steps.append(
            ax.add_patch(
                Rectangle(
                    (prefix_ms + i * step_ms, bar_y),
                    step_ms,
                    bar_h,
                    facecolor=orange,
                    edgecolor="black",
                    linewidth=1.35,
                    zorder=3,
                )
            )
        )
    ratio = backbone.get_width() / steps[0].get_width()
    expected = prefix_ms / step_ms
    if abs(ratio / expected - 1.0) > 0.02:
        raise RuntimeError(f"width ratio {ratio:.4f} is not backbone/step {expected:.4f}")

    ax.text(
        prefix_ms / 2,
        bar_y + bar_h / 2,
        f"Backbone\n{prefix_ms:.2f} ms",
        ha="center",
        va="center",
        fontsize=13,
        color="white",
        zorder=4,
    )
    ax.text(
        prefix_ms + n_steps * step_ms / 2,
        bar_y + bar_h + 0.14,
        f"{step_ms:.2f} ms × {n_steps}",
        ha="center",
        va="bottom",
        fontsize=14,
        color="#4D4D4D",
    )
    ax.text(
        component_ms + 8,
        bar_y + bar_h / 2,
        f"{wall_ms:.2f} ms",
        ha="left",
        va="center",
        fontsize=18,
        fontweight="bold",
    )

    ax.set_xlim(-5, 505)
    ax.set_ylim(-0.95, 1.85)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("Milliseconds per action chunk")
    ax.set_title("SmolVLA teacher, 10 denoising steps", pad=10)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.30)
    fig.text(
        0.04,
        0.105,
        "RTX 3080 Laptop, SM clock locked at 1410 MHz, batch 1 (HANDOFF.md Table A′). "
        f"Blocks are the linear fit: prefix {prefix_ms:.2f} ms + {n_steps} × {step_ms:.2f} ms = {component_ms:.2f} ms,",
        ha="left",
        va="bottom",
        fontsize=10,
        color="#4D4D4D",
    )
    fig.text(
        0.04,
        0.045,
        f"{component_ms - wall_ms:.2f} ms above the measured K=10 wall time of {wall_ms:.2f} ms. "
        f"The notes also list K=10 denoising as 336.36 ms, which is not {n_steps} × {step_ms:.2f}, "
        "so these slots use the per-step fit. The repo has no ten distinct step times.",
        ha="left",
        va="bottom",
        fontsize=10,
        color="#4D4D4D",
    )
    print(f"backbone_ms={prefix_ms} step_ms={step_ms} wall_ms={wall_ms} sum_ms={component_ms:.2f} width_ratio={ratio:.6f}")
    finalize_figure(
        fig,
        FIG_DIR / "fig_latency_10slots",
        formats=["png", "pdf"],
        dpi=300,
        tight=False,
        pad=0.08,
    )


def plot_latency_three_bars() -> None:
    """Three chunk-latency bars on one millisecond axis.

    Fewer steps and Fewer layers use HANDOFF.md Table A′ fits. The SmolVLA row is
    scaled to 409 ms, keeping the Table A′ backbone-to-step ratio 73.81 : 34.34.
    """
    orange = "#E07A2F"
    smol_scale = 409.0 / (73.81 + 10 * 34.34)
    smol_prefix = 73.81 * smol_scale
    smol_step = 34.34 * smol_scale
    # name, prefix ms, per-step ms, slot count, wall ms shown at the right
    rows = (
        ("SmolVLA", smol_prefix, smol_step, 10, 409.0),
        ("Fewer steps", 73.81, 34.34, 1, 107.65),
        ("Fewer layers", 76.27, 18.17, 10, 256.37),
    )
    apply_publication_style(FigureStyle(font_size=15, axes_linewidth=2.2))
    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    bar_h = 0.52
    bottoms = (2.20, 1.05, 0.0)
    for (name, prefix_ms, step_ms, n_steps, wall_ms), y in zip(rows, bottoms, strict=True):
        backbone = ax.add_patch(
            Rectangle(
                (0.0, y),
                prefix_ms,
                bar_h,
                facecolor=PALETTE["blue_main"],
                edgecolor="black",
                linewidth=1.4,
                zorder=3,
            )
        )
        slots = []
        for i in range(n_steps):
            slots.append(
                ax.add_patch(
                    Rectangle(
                        (prefix_ms + i * step_ms, y),
                        step_ms,
                        bar_h,
                        facecolor=orange,
                        edgecolor="black",
                        linewidth=1.15,
                        zorder=3,
                    )
                )
            )
        if abs(backbone.get_width() / prefix_ms - 1.0) > 0.001:
            raise RuntimeError(name)
        if abs(slots[0].get_width() / step_ms - 1.0) > 0.001:
            raise RuntimeError(name)
        if name == "Fewer steps" and abs(slots[0].get_width() - 34.34) > 0.001:
            raise RuntimeError("Fewer steps slot is no longer 34.34 ms")
        end = prefix_ms + n_steps * step_ms
        if name == "SmolVLA":
            if abs(end - 409.0) > 1e-6:
                raise RuntimeError(f"SmolVLA bar ends at {end}, not 409")
            if abs(prefix_ms / step_ms - 73.81 / 34.34) > 1e-9:
                raise RuntimeError("SmolVLA backbone-to-step ratio changed")
        ax.text(
            prefix_ms,
            y - 0.06,
            f"{step_ms:.2f} ms × {n_steps}",
            ha="left",
            va="top",
            fontsize=12,
            color="#4D4D4D",
        )
        wall_text = f"{wall_ms:.0f} ms" if float(wall_ms).is_integer() else f"{wall_ms:.2f} ms"
        ax.text(
            432,
            y + bar_h / 2,
            wall_text,
            ha="left",
            va="center",
            fontsize=15,
            fontweight="bold",
        )
        print(
            f"{name}: prefix={prefix_ms:.6f} step={step_ms:.6f} n={n_steps} "
            f"wall={wall_text} sum={end:.6f}"
        )

    ax.text(
        smol_prefix / 2,
        bottoms[0] + bar_h + 0.08,
        "Backbone latency",
        ha="center",
        va="bottom",
        fontsize=14,
        color=PALETTE["blue_main"],
        fontweight="bold",
    )
    ax.set_xlim(0, 500)
    ax.set_ylim(-0.72, 3.35)
    ax.set_yticks([y + bar_h / 2 for y in bottoms])
    ax.set_yticklabels([name for name, *_ in rows])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("Milliseconds per action chunk")
    fig.subplots_adjust(left=0.14, right=0.99, top=0.96, bottom=0.12)
    finalize_figure(
        fig,
        FIG_DIR / "fig_latency_three_bars",
        formats=["png", "pdf"],
        dpi=300,
        tight=False,
        pad=0.06,
    )


def plot_two_ways_to_train() -> None:
    """Shallow GT flow matching beside the same-depth distillation diagram.

    The right panel follows ``project/briskvla/plots.py:plot_distill_diagram_paper``
    (spread depths, ``--hidden_map same_depth``, horizontal L_hid) and separates
    L_vel from L_out the way ``plot_distill_diagram`` does. Loss weights are the
    training defaults in ``distill_student.py``: velocity 1, hidden 0.1, output 1,
    and w_gt 0. Shallow training sets only w_gt = 1.
    """
    kept = [0, 1, 4, 5, 8, 9, 12, 13]
    orange = "#E07A2F"
    navy = PALETTE["blue_main"]
    vlm_face = "#E4ECF7"
    teacher_face = "#E4E6EA"
    hid = PALETTE["violet"]
    green = "#1F7A4D"
    card = "#F6F7F9"
    edge = "#555555"

    apply_publication_style(FigureStyle(font_size=12, axes_linewidth=1.4))
    fig = plt.figure(figsize=(18.1, 11.05))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 18.1)
    ax.set_ylim(0, 11.05)
    ax.set_axis_off()

    def rbox(x, y, w, h, face, ec="black", lw=1.1, radius=0.08, z=2, ls="-"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=face,
                edgecolor=ec,
                linewidth=lw,
                linestyle=ls,
                zorder=z,
            )
        )

    def arrow(p, q, color="black", lw=1.2, style="-|>", ms=11, ls="-"):
        ax.add_patch(
            FancyArrowPatch(
                p,
                q,
                arrowstyle=style,
                mutation_scale=ms,
                linewidth=lw,
                linestyle=ls,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=3,
            )
        )

    def label(x, y, text, size=11, color="black", weight="normal", ha="center", va="center", z=4):
        ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, fontweight=weight, zorder=z)

    ax.text(
        9.05,
        10.68,
        "Two ways to train each student",
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold",
    )

    # Cards and the vs marker.
    rbox(0.22, 0.22, 7.95, 10.10, card, ec="#D5D8DE", lw=1.2, radius=0.12, z=0)
    rbox(9.18, 0.22, 8.68, 10.10, card, ec="#D5D8DE", lw=1.2, radius=0.12, z=0)
    ax.add_patch(plt.Circle((8.68, 5.25), 0.34, facecolor="white", edgecolor="#B0B6C0", lw=1.2, zorder=2))
    label(8.68, 5.25, "vs", size=14, weight="bold", color="#4D4D4D")

    # --- Left: shallow, GT flow matching. Spread depths only (the ones the 8L expert reads). ---
    label(0.55, 9.88, "Shallow", size=18, weight="bold", ha="left")
    rbox(4.85, 9.62, 2.95, 0.50, "#E5F6EC", ec=green, lw=1.2, radius=0.1)
    label(6.32, 9.87, "GT Flow Matching", size=12, color=green, weight="bold")

    rbox(1.15, 8.52, 2.15, 0.58, "#E5F6EC", ec=green, lw=1.2)
    label(2.22, 8.81, r"demo $u_t$", size=14, color=green, weight="bold")
    rbox(4.70, 8.52, 2.50, 0.58, "#FDE7D4", ec=orange, lw=1.3)
    label(5.95, 8.81, r"velocity $v_\theta$", size=14, color="#8A3E12", weight="bold")
    arrow((3.30, 8.81), (4.70, 8.81), color=green, lw=1.6, ms=13)
    label(4.00, 9.12, r"$\mathcal{L}_{gt}$", size=13, color=green, weight="bold")

    y0, pitch, rh = 2.58, 0.70, 0.50
    vlm_x, vlm_w = 1.15, 2.15
    stu_x, stu_w = 4.70, 2.50
    for j, depth in enumerate(kept):
        y = y0 + j * pitch
        rbox(vlm_x, y, vlm_w, rh, vlm_face, ec=navy, lw=1.2)
        label(vlm_x + vlm_w / 2, y + rh / 2, f"VLM {depth}", size=13, color=navy, weight="bold")
        rbox(stu_x, y, stu_w, rh, orange, ec="black", lw=1.15)
        label(stu_x + stu_w / 2, y + rh / 2, f"Layer {j}", size=13, weight="bold")
        arrow((vlm_x + vlm_w, y + rh / 2), (stu_x, y + rh / 2), color=navy, lw=1.4, ms=12)
    arrow((stu_x + stu_w / 2, y0 + 7 * pitch + rh), (stu_x + stu_w / 2, 8.52), color=orange, lw=1.5, ms=13)
    label(vlm_x + vlm_w / 2, 2.22, "Frozen VLM", size=13, weight="bold", color=navy)
    label(stu_x + stu_w / 2, 2.22, "Student (8L)", size=13, weight="bold", color="#8A3E12")
    label(vlm_x + vlm_w / 2, 1.78, "V-L tokens", size=12, color="#4D4D4D")
    label(stu_x + stu_w / 2, 1.78, r"noisy chunk $x_t$", size=12, color="#4D4D4D")
    rbox(0.58, 0.48, 7.20, 0.88, "white", ec=green, lw=1.4, radius=0.1)
    label(
        4.18,
        0.92,
        r"$\mathcal{L}_{\mathrm{shallow}} = \mathcal{L}_{gt} = \mathrm{MSE}(v_\theta, u_t)$",
        size=14,
        weight="bold",
    )

    # --- Right: plot_distill_diagram_paper layout, poster size. ---
    label(9.50, 9.88, "Distilled Student", size=18, weight="bold", ha="left")
    rbox(14.55, 9.62, 2.95, 0.50, "#F3E8F4", ec=hid, lw=1.2, radius=0.1)
    label(16.02, 9.87, "3-Level Teacher KD", size=12, color=hid, weight="bold")

    y0, pitch, rh = 2.22, 0.338, 0.268
    tv, tw = 9.72, 1.48
    te, tew = 11.36, 1.32
    se, sew = 14.42, 1.32
    sv, svw = 15.90, 1.48

    def yb(d):
        return y0 + d * pitch

    scx = se + sew / 2
    ax.plot([scx, scx], [yb(0), yb(15) + rh], color="#9AA0A8", lw=1.15, zorder=1)
    for d in range(16):
        y = yb(d)
        yc = y + rh / 2
        on = d in kept
        rbox(tv, y, tw, rh, vlm_face, ec=navy, lw=0.9, radius=0.04)
        label(tv + tw / 2, yc, f"VLM {d}", size=8.5, color=navy)
        rbox(te, y, tew, rh, teacher_face, ec=hid if on else edge, lw=1.25 if on else 0.8, radius=0.04)
        label(tv - 0.08, yc, str(d), size=8, color="#4D4D4D", ha="right")
        if on:
            j = kept.index(d)
            rbox(se, y, sew, rh, orange, ec="black", lw=0.9, radius=0.04)
            label(scx, yc, f"Layer {j}", size=8.5, weight="bold")
            rbox(sv, y, svw, rh, vlm_face, ec=navy, lw=0.9, radius=0.04)
            label(sv + svw / 2, yc, f"VLM {d}", size=8.5, color=navy)
            arrow((te + tew, yc), (se, yc), color=hid, lw=1.15, ms=8)
        else:
            rbox(sv, y, svw, rh, "white", ec=PALETTE["neutral"], lw=0.7, radius=0.04, ls=(0, (2, 1.4)))
    gap_x = (te + tew + se) / 2
    label(gap_x, yb(6) + pitch, r"$\mathcal{L}_{hid}$", size=13, color=hid, weight="bold")
    label(gap_x, yb(10) + pitch, "hidden states\n(LM-MSE)", size=9, color=hid)
    ax.text(
        scx,
        yb(2) + pitch,
        "identity",
        ha="center",
        va="center",
        fontsize=8,
        color="#6B7078",
        style="italic",
        rotation=90,
        zorder=3,
        bbox={"facecolor": card, "edgecolor": "none", "pad": 0.15},
    )

    # Velocities (one shared (x_t, t)) and 10-step chunks. Teacher chunk has no gradient.
    tcx = te + tew / 2
    y_vel, vh = 7.92, 0.50
    y_chunk, ch = 8.62, 0.62
    rbox(tcx - 0.78, y_vel, 1.56, vh, teacher_face, ec=edge, lw=1.0, radius=0.06)
    label(tcx, y_vel + vh / 2, r"velocity $v_\phi$", size=10)
    rbox(scx - 0.82, y_vel, 1.64, vh, "#FDE7D4", ec=orange, lw=1.1, radius=0.06)
    label(scx, y_vel + vh / 2, r"velocity $v_\theta$", size=10, color="#8A3E12")
    arrow((tcx, yb(15) + rh), (tcx, y_vel), color=edge, lw=1.15, ms=9)
    arrow((scx, yb(15) + rh), (scx, y_vel), color=orange, lw=1.15, ms=9)
    arrow(
        (tcx + 0.78, y_vel + vh / 2),
        (scx - 0.82, y_vel + vh / 2),
        color=orange,
        lw=1.35,
        ms=10,
        ls=(0, (3, 1.6)),
    )
    label((tcx + scx) / 2, y_vel + vh / 2 + 0.16, r"$\mathcal{L}_{vel}$", size=12, color="#8A3E12", weight="bold")

    rbox(tcx - 0.82, y_chunk, 1.64, ch, teacher_face, ec=edge, lw=1.0, radius=0.06)
    label(tcx, y_chunk + 0.38, r"chunk $\hat{A}_\phi$", size=10)
    label(tcx, y_chunk + 0.16, r"$\times 10$, no grad", size=8, color="#4D4D4D")
    rbox(scx - 0.86, y_chunk, 1.72, ch, "#FDE7D4", ec=orange, lw=1.1, radius=0.06)
    label(scx, y_chunk + 0.38, r"chunk $\hat{A}_\theta$", size=10, color="#8A3E12")
    label(scx, y_chunk + 0.16, r"$\times 10$, backprop", size=8, color="#4D4D4D")
    arrow((tcx, y_vel + vh), (tcx, y_chunk), color=edge, lw=1.05, ms=8)
    arrow((scx, y_vel + vh), (scx, y_chunk), color=orange, lw=1.05, ms=8)
    arrow(
        (tcx + 0.82, y_chunk + ch / 2),
        (scx - 0.86, y_chunk + ch / 2),
        color=hid,
        lw=1.35,
        ms=10,
        ls=(0, (3, 1.6)),
    )
    label((tcx + scx) / 2, y_chunk + ch / 2 + 0.16, r"$\mathcal{L}_{out}$", size=12, color=hid, weight="bold")

    label(tv + tw / 2, 1.92, "Frozen VLM", size=11, weight="bold", color=navy)
    label(tcx, 1.92, "Teacher (16L)", size=11, weight="bold", color="#4D4D4D")
    label(scx, 1.92, "Student (8L)", size=11, weight="bold", color="#8A3E12")
    label(sv + svw / 2, 1.92, "Same VLM KV", size=11, weight="bold", color=navy)
    label((tcx + scx) / 2, 1.55, r"same noisy chunk $x_t$", size=11, color="#4D4D4D")
    label((tv + sv + svw) / 2, 1.22, "Frozen VLM: shared KV cache (encoded once)", size=11, color="#4D4D4D")
    rbox(9.48, 0.42, 8.08, 0.62, "white", ec=hid, lw=1.3, radius=0.1)
    label(
        13.52,
        0.73,
        r"$\mathcal{L}_{\mathrm{distill}} = \mathcal{L}_{vel} + 0.1\,\mathcal{L}_{hid} + \mathcal{L}_{out}$",
        size=13,
        weight="bold",
    )
    finalize_figure(
        fig,
        FIG_DIR / "fig_two_ways_to_train",
        formats=["png", "pdf"],
        dpi=300,
        tight=False,
        pad=0.04,
    )


def main() -> None:
    plot_latency()
    plot_libero()
    plot_placement_success()
    plot_layer_placement()


if __name__ == "__main__":
    main()
