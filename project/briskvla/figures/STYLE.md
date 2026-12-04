# BriskVLA figure style

All slide and poster figures follow this, based on [figures4papers](https://github.com/ChenLiu-1996/figures4papers). The scripts in this folder already do.

## Font

Inter everywhere. Bold for titles and key numbers, regular for everything else.

## Colours

The same thing gets the same colour on every slide.

| Use | Hex |
|---|---|
| Backbone (VLM) | `#3775BA` fill, `#0F4D92` edge |
| Action expert, self-attention | `#B64342` |
| Cross-attention | `#E9A6A1`, edge `#B64342` |
| Teacher | `#272727`, or `#4D4D4D` for large filled areas |
| Distilled student | `#9A4D8E` |
| Shallow student | `#42949E` |
| Fused student | `#B64342` |
| Removed / unused | `#F1F5F9` fill, `#B0BAC5` dashed edge, text `#8A94A6` |
| Neutral bars, grid lines | `#CFCECE` |
| Card / panel background | `#F1F5F9` |
| Main text | `#272727` |
| Secondary text | `#767676` |

## Format

- Label things on the plot. Avoid legends where you can
- No top or right axis lines. Grid lines only when a value has to be read off
- Round numbers the way the slides do (409 ms, 79.75%) and always give units
- No dots for multiplication. Use × (`$\times$` in LaTeX)
- Export transparent PNG at 600 dpi. Rendered images stay out of git

## Tools

- Data plots: matplotlib, following the scripts in this folder
- Diagrams: TikZ, with this preamble

```latex
\documentclass[tikz,border=6pt]{standalone}
\usepackage[scaled=0.92]{inter}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{ink}{HTML}{272727}
\definecolor{muted}{HTML}{767676}
\definecolor{bb}{HTML}{3775BA}
\definecolor{bbedge}{HTML}{0F4D92}
\definecolor{expert}{HTML}{B64342}
\definecolor{crossattn}{HTML}{E9A6A1}
\definecolor{teacher}{HTML}{4D4D4D}
\definecolor{panel}{HTML}{F1F5F9}
\definecolor{rmedge}{HTML}{B0BAC5}
\definecolor{neutral}{HTML}{CFCECE}
```

Render with `pdflatex fig.tex` then `pdftocairo -png -r 600 -transp -singlefile fig.pdf fig`.

## Numbers

- Success rates: the results sheet only
- Don't show K=3
- Latency: the table below only. RTX 3080 Laptop, clock locked at 1200 MHz, batch 1, median ms per 50-action chunk, all models in one run. Shallow and distilled share an architecture, so one row covers both

| Model | Expert layers kept | Backbone layers | Expert params | K=1 | K=10 |
|---|---|---|---|---|---|
| Teacher (SmolVLA) | 0–15 | 16 | 98.2M | 113.2 | 409.6 |
| 8L early | 0–7 | 16 | 49.1M | 98.3 | 254.7 |
| 8L spread | 0,1,4,5,8,9,12,13 | 16 | 49.1M | 101.0 | 253.5 |
| 8L late | 8–15 | 16 | 49.1M | 100.6 | 256.5 |
| 8L alternating | 0,3,4,7,8,11,12,15 | 16 | 49.1M | 100.2 | 252.7 |
| 8L partial fuse | 0,1,2,3,8,11,12,15 | 16 | 66.8M | 100.7 | 254.4 |
| 8L early fused | 0–7 | 16 | 84.5M | 100.5 | 254.8 |
| 8L spread fused | 0,1,4,5,8,9,12,13 | 16 | 84.5M | 100.0 | 252.9 |
| 8L alternating fused | 0,3,4,7,8,11,12,15 | 16 | 84.5M | 100.8 | 255.3 |
| 8L early + backbone cut | 0–7 | 8 | 49.1M | 83.0 | 237.0 |
| 8L early fused + backbone cut | 0–7 | 8 | 84.5M | 83.1 | 235.8 |

Teacher at K=10 splits into 83 ms backbone and 326 ms expert.
