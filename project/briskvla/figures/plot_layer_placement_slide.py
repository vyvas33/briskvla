"""Slide-ready 4-layout diagram for 8-Layer Action Expert Placement & Backbone Truncation.

Follows the figures4papers house style (``scientific-figure-making/references/api.md``
and ``design-theory.md``), consistent with ``project/briskvla/figures/make_figures.py``.

Regenerate from the briskvla repo root:

    uv run --with matplotlib python project/briskvla/figures/plot_layer_placement_slide.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
}

CHARCOAL = "#272727"
TEXT_MUTED = "#767676"
BACKBONE_REMOVED_BG = "#F1F5F9"
BACKBONE_REMOVED_EDGE = "#B0BAC5"
EXPERT_REMOVED_EDGE = "#B8C0CC"
EXPERT_REMOVED_TEXT = "#8A94A6"

LAYOUTS = [
    ("Spread", list(range(14)), [0, 1, 4, 5, 8, 9, 12, 13]),
    ("Early", list(range(8)), [0, 1, 2, 3, 4, 5, 6, 7]),
    ("Late", list(range(16)), [8, 9, 10, 11, 12, 13, 14, 15]),
    ("Alternating", list(range(16)), [0, 3, 4, 7, 8, 11, 12, 15]),
]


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
            "axes.linewidth": style.axes_linewidth,
            "legend.frameon": False,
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
    pad: float = 0.14,
) -> list[Path]:
    path = Path(out_path)
    if formats is None:
        formats = [path.suffix.lower().lstrip(".")] if path.suffix else ["png", "pdf"]
    stem = path.with_suffix("") if path.suffix else path
    stem.parent.mkdir(parents=True, exist_ok=True)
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


def _draw_rounded_cell(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 1.0,
    linestyle: str | tuple = "-",
    rounding: float = 0.10,
    zorder: int = 2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)


def main() -> None:
    apply_publication_style(FigureStyle(font_size=13, axes_linewidth=1.8))

    fig = plt.figure(figsize=(13.6, 7.65), facecolor="white")
    ax = fig.add_axes((0.02, 0.02, 0.96, 0.96))
    ax.set_xlim(-2.6, 16.3)
    ax.set_ylim(-0.3, 8.95)
    ax.set_axis_off()

    # Slide title aligned with layout badges
    ax.text(
        -2.35,
        8.55,
        "8-Layer Action Expert Placement & Backbone Truncation",
        ha="left",
        va="center",
        fontsize=18,
        fontweight="bold",
        color=CHARCOAL,
    )

    cell_w = 0.76
    cell_h = 0.44
    pitch = 1.0
    row_gap = 0.78  # vertical distance between Backbone and Expert rows
    group_gap = 1.82  # vertical distance between layout groups
    top_y = 7.10

    badge_x = -2.35

    for idx, (name, backbone_active, expert_kept) in enumerate(LAYOUTS):
        y_backbone = top_y - idx * group_gap
        y_expert = y_backbone - row_gap

        # Layout badge pill above the Backbone row
        badge_w = 0.34 + 0.135 * len(name)
        badge_h = 0.36
        badge_y = y_backbone + cell_h + 0.14
        _draw_rounded_cell(
            ax,
            badge_x,
            badge_y,
            badge_w,
            badge_h,
            facecolor=CHARCOAL,
            edgecolor=CHARCOAL,
            linewidth=0.8,
            rounding=0.10,
            zorder=3,
        )
        ax.text(
            badge_x + badge_w / 2,
            badge_y + badge_h / 2,
            name,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="white",
            zorder=4,
        )

        # Row labels
        ax.text(
            -0.32,
            y_backbone + cell_h / 2,
            "Backbone",
            ha="right",
            va="center",
            fontsize=11.5,
            fontweight="medium",
            color=CHARCOAL,
        )
        ax.text(
            -0.32,
            y_expert + cell_h / 2,
            "Expert",
            ha="right",
            va="center",
            fontsize=11.5,
            fontweight="medium",
            color=CHARCOAL,
        )

        # 16 depth columns
        for depth in range(16):
            x = depth * pitch

            # Backbone cell
            if depth in backbone_active:
                _draw_rounded_cell(
                    ax,
                    x,
                    y_backbone,
                    cell_w,
                    cell_h,
                    facecolor=PALETTE["blue_secondary"],
                    edgecolor=PALETTE["blue_main"],
                    linewidth=0.9,
                    zorder=2,
                )
                ax.text(
                    x + cell_w / 2,
                    y_backbone + cell_h / 2,
                    str(depth),
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color="white",
                    zorder=3,
                )
            else:
                _draw_rounded_cell(
                    ax,
                    x,
                    y_backbone,
                    cell_w,
                    cell_h,
                    facecolor=BACKBONE_REMOVED_BG,
                    edgecolor=BACKBONE_REMOVED_EDGE,
                    linewidth=1.0,
                    linestyle=(0, (3, 2)),
                    zorder=2,
                )
                ax.text(
                    x + cell_w / 2,
                    y_backbone + cell_h / 2,
                    str(depth),
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="medium",
                    color=TEXT_MUTED,
                    zorder=3,
                )

            # Expert cell
            if depth in expert_kept:
                is_self_attn = depth % 2 == 0
                face = PALETTE["red_strong"] if is_self_attn else PALETTE["red_2"]
                edge = PALETTE["red_strong"]
                txt_color = "white" if is_self_attn else CHARCOAL
                _draw_rounded_cell(
                    ax,
                    x,
                    y_expert,
                    cell_w,
                    cell_h,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=0.9,
                    zorder=2,
                )
                ax.text(
                    x + cell_w / 2,
                    y_expert + cell_h / 2,
                    str(depth),
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color=txt_color,
                    zorder=3,
                )

                # Vertical arrow: Backbone[depth] -> Expert[depth]
                arrow = FancyArrowPatch(
                    (x + cell_w / 2, y_backbone - 0.03),
                    (x + cell_w / 2, y_expert + cell_h + 0.03),
                    arrowstyle="-|>",
                    mutation_scale=9.5,
                    linewidth=1.25,
                    color=CHARCOAL,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=3,
                )
                ax.add_patch(arrow)
            else:
                _draw_rounded_cell(
                    ax,
                    x,
                    y_expert,
                    cell_w,
                    cell_h,
                    facecolor="white",
                    edgecolor=EXPERT_REMOVED_EDGE,
                    linewidth=1.0,
                    linestyle=(0, (3, 2)),
                    zorder=2,
                )
                ax.text(
                    x + cell_w / 2,
                    y_expert + cell_h / 2,
                    str(depth),
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="medium",
                    color=EXPERT_REMOVED_TEXT,
                    zorder=3,
                )

    # Centered bottom legend bar
    leg_x, leg_y = 1.65, -0.05
    leg_w, leg_h = 11.4, 0.56
    _draw_rounded_cell(
        ax,
        leg_x,
        leg_y,
        leg_w,
        leg_h,
        facecolor="white",
        edgecolor=PALETTE["neutral"],
        linewidth=1.1,
        rounding=0.12,
        zorder=2,
    )

    cy = leg_y + leg_h / 2
    swatch_w, swatch_h = 0.52, 0.28

    # Item 1: self-attention
    x1 = leg_x + 0.45
    _draw_rounded_cell(
        ax, x1, cy - swatch_h / 2, swatch_w, swatch_h,
        facecolor=PALETTE["red_strong"], edgecolor=PALETTE["red_strong"], linewidth=0.9, rounding=0.07, zorder=3,
    )
    ax.text(x1 + swatch_w + 0.16, cy, "self-attention", ha="left", va="center", fontsize=11, color=CHARCOAL, zorder=3)

    # Item 2: cross-attention
    x2 = leg_x + 3.15
    _draw_rounded_cell(
        ax, x2, cy - swatch_h / 2, swatch_w, swatch_h,
        facecolor=PALETTE["red_2"], edgecolor=PALETTE["red_strong"], linewidth=0.9, rounding=0.07, zorder=3,
    )
    ax.text(x2 + swatch_w + 0.16, cy, "cross-attention", ha="left", va="center", fontsize=11, color=CHARCOAL, zorder=3)

    # Item 3: reads keys/values
    x3 = leg_x + 6.05
    ax.add_patch(
        FancyArrowPatch(
            (x3, cy),
            (x3 + 0.62, cy),
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.35,
            color=CHARCOAL,
            shrinkA=0,
            shrinkB=0,
            zorder=3,
        )
    )
    ax.text(x3 + 0.74, cy, "reads keys/values", ha="left", va="center", fontsize=11, color=CHARCOAL, zorder=3)

    # Item 4: removed
    x4 = leg_x + 9.25
    _draw_rounded_cell(
        ax, x4, cy - swatch_h / 2, swatch_w, swatch_h,
        facecolor="white", edgecolor=EXPERT_REMOVED_EDGE, linewidth=1.0, linestyle=(0, (3, 2)), rounding=0.07, zorder=3,
    )
    ax.text(x4 + swatch_w + 0.16, cy, "removed", ha="left", va="center", fontsize=11, color=CHARCOAL, zorder=3)

    finalize_figure(
        fig,
        FIG_DIR / "fig_layer_placement_slide",
        formats=["png", "pdf"],
        dpi=300,
    )


if __name__ == "__main__":
    main()
