#!/usr/bin/env python3
"""Draw a compact, integrated vector schematic of N03/N05/N07-N10.

Architecture only: no model fitting, inference or result modification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/track1/report_matched_fusion_v1/20261026_fusionnet_architecture"
INK = "#202D37"
MUTED = "#546572"
BLUE = "#356994"
TEAL = "#26796B"
PURPLE = "#796099"
TECHNICAL_NOTES = (
    "Integrated architecture of the attention-based FusionNet variants. Five shared branches encode "
    "PPG morphology, ECG, R-aligned PPG, accelerometry and tabular inputs. Branch encoders and "
    "pooling/projection operations produce 64-dimensional attention tokens z_i and pre-fusion global "
    "summaries g_i. These representations can differ: the ECG and R-aligned PPG attention tokens use "
    "averaged local projections, whereas their skip summaries use separate mean/max-pooled projections. "
    "N03 uses global fusion with the summary skip; N05 removes the skip and predicts from the updated "
    "CLS token alone. N07-N10 add one beat-summary token, constructed by the indicated alternative. "
    "For valid aligned ECG-PPG beats X=(x_1,...,x_K), f denotes the shared-per-beat 1D-CNN encoder, "
    "H=(f(x_1),...,f(x_K)), mu denotes averaging over valid beats, A denotes beat-level self-attention, "
    "and P_t denotes fixed sinusoidal timestamp encodings scaled by 0.1. The added beat summary enters "
    "global attention and has no direct skip to the prediction head. Concatenation, not addition, "
    "combines CLS and the five skip summaries. Waveform derivatives, detailed layers, stream embeddings, "
    "missing-input handling and padding masks are omitted for clarity; pooling and beat attention use "
    "the appropriate valid-input masks. Waveform dimensions are channels by samples per view."
)
CAPTION = (
    "Integrated architecture of the attention-based FusionNet variants. Five branch encoders produce "
    "64-dimensional attention tokens and global skip summaries. E_i denotes a branch encoder; P_i and "
    "G_i denote its attention-token and skip-summary pooling/projection paths. The global-summary "
    "skip can be removed for CLS-only prediction. The optional beat branch adds one beat-summary "
    "token using the indicated aggregation method. "
    "H denotes the encoded beats, mu averages valid beats, A denotes beat self-attention, and P_t "
    "denotes scaled sinusoidal timestamp encodings. The beat summary enters global fusion; only the "
    "five original summaries bypass attention to the regression head. Detailed layers and masks are "
    "omitted for clarity."
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text(ax, x, y, value, *, size=8.5, color=INK, weight="normal", ha="center", **kw):
    return ax.text(x, y, value, ha=ha, va="center", fontsize=size, color=color,
                   weight=weight, zorder=5, **kw)


def box(ax, x, y, width, height, *, fill="white", edge="#BBC7D0", radius=.09,
        lw=.8, linestyle="solid"):
    patch = FancyBboxPatch((x, y), width, height,
                          boxstyle=f"round,pad=0,rounding_size={radius}",
                          facecolor=fill, edgecolor=edge, linewidth=lw,
                          linestyle=linestyle, zorder=2)
    ax.add_patch(patch)
    return patch


def arrow(ax, points, *, color=MUTED, lw=1, dashed=False, head=9):
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
    patch = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=head,
                            linewidth=lw, color=color, fill=True,
                            linestyle=(0, (4, 2.5)) if dashed else "solid", zorder=3)
    ax.add_patch(patch)
    return patch


def draw(output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none",
                         "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(7.3, 5.3), facecolor="white")
    ax = fig.add_axes([.01, .035, .98, .925])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.95)
    ax.axis("off")
    fig.text(.027, .983, "Attention-based FusionNet architecture",
             ha="left", va="top", fontsize=11, weight="bold", color=INK)

    inputs = (
        ("PPG morphology", r"$16\times120$", "Wave encoder", "(1D-CNN)"),
        ("ECG", r"$1\times120$", "Wave encoder", "(1D-CNN)"),
        ("R-aligned PPG", r"$4\times120$", "Wave encoder", "(1D-CNN)"),
        ("Accelerometry", r"$3\times120$ + 7 scalars", "Wave encoder", "(1D-CNN)"),
        ("Tabular features", "309 inputs", "Tabular encoder", "(MLP)"),
    )
    for index, (name, dimensions, encoder, kind) in enumerate(inputs):
        x = .25 + 1.94 * index
        center = x + .86
        box(ax, x, 7.09, 1.72, .65, fill="#EDF4F9", edge="#B6CCDD")
        text(ax, center, 7.52, name, size=8.2, weight="bold")
        text(ax, center, 7.27, dimensions, size=7.7, color=MUTED)
        arrow(ax, [(center, 7.09), (center, 6.79)], color=BLUE)
        box(ax, x, 6.13, 1.72, .65)
        text(ax, center, 6.56, encoder, size=8.1)
        text(ax, center, 6.30, kind, size=7.8, color=MUTED)
        arrow(ax, [(center, 6.13), (center, 5.85)], color=BLUE)

    box(ax, .25, 5.15, 9.48, .69, fill="#EDF4F9", edge=BLUE)
    text(ax, 4.99, 5.64, "Global pooling / projection: attention tokens and skip summaries (64-D)",
         size=8.5, weight="bold", color=BLUE)
    text(ax, 4.99, 5.35,
         r"$z_i=P_i(E_i(x_i)),\qquad g_i=G_i(E_i(x_i)),\qquad i=1,\ldots,5$", size=9.4)

    # The token and skip paths leave the encoder summaries separately.
    # No edge from the extra beat branch enters the skip path.
    arrow(ax, [(7.28, 5.15), (7.28, 4.67)], color=BLUE, lw=1.1)
    text(ax, 6.76, 4.91, r"$z_1,\ldots,z_5$", size=8.8, color=BLUE)
    box(ax, 6.13, 3.00, 2.32, 1.66, fill="#E6F2EF", edge=TEAL, lw=1.05)
    text(ax, 7.29, 4.37, "Global fusion", size=10, weight="bold", color=TEAL)
    text(ax, 7.29, 4.04, "Self-attention", size=8.6)
    text(ax, 7.29, 3.68, r"$[\mathrm{CLS},z_1,\ldots,z_5,(z_b)]$", size=8.6)
    text(ax, 7.29, 3.32, r"Learned CLS; optional $z_b$", size=7.6, color=MUTED)

    arrow(ax, [(7.29, 3.00), (7.29, 2.48)], color=TEAL, lw=1.1)
    text(ax, 7.48, 2.74, r"$c$: updated CLS", size=8.1, ha="left", color=TEAL)
    box(ax, 6.13, 1.56, 2.32, .90, fill="#F2EDF7", edge=PURPLE)
    text(ax, 7.29, 2.25, "BP regression (MLP)", size=8.5, weight="bold")
    text(ax, 7.29, 1.99, r"$[c\,;\,g_1\,;\,\cdots\,;\,g_5]$", size=9.2)
    text(ax, 7.29, 1.72, r"Without skip: $c$ only", size=7.8, color=MUTED)
    arrow(ax, [(7.29, 1.56), (7.29, 1.13)], color=PURPLE)
    box(ax, 6.13, .51, 2.32, .60, fill="#E8EDF2", edge="#738493", radius=.17)
    text(ax, 7.29, .82, "SBP / DBP", size=10, weight="bold")

    arrow(ax, [(9.50, 5.15), (9.50, 2.00), (8.46, 2.00)],
          color=PURPLE, lw=1.2, dashed=True)
    text(ax, 8.96, 4.10, "Global", size=8.2, color=PURPLE)
    text(ax, 8.96, 3.84, "summary", size=8.2, color=PURPLE)
    text(ax, 8.96, 3.58, "skip", size=8.2, color=PURPLE, weight="bold")
    text(ax, 8.96, 3.20, "Optional", size=7.4, color=MUTED)

    # A single optional output leaves this alternative-construction block.
    box(ax, .25, 1.01, 5.39, 3.73, fill="#F7F9FA", edge="#B7C6CE", radius=.12)
    text(ax, .43, 4.47, "Optional beat branch", ha="left",
         size=9, weight="bold", color=TEAL)
    text(ax, .43, 4.12, r"Aligned ECG-PPG beats $X=(x_1,\ldots,x_K)$", ha="left", size=8.3)
    text(ax, .43, 3.83, r"$f$: beat encoder (1D-CNN); shared across beats", ha="left", size=7.9, color=MUTED)
    cards = (
        (.45, 2.55, "Average waveforms", r"$z_b=f\!\left(\frac{1}{K}\sum_k x_k\right)$", BLUE),
        (3.02, 2.55, "Average embeddings", r"$z_b=\frac{1}{K}\sum_k f(x_k)$", BLUE),
        (.45, 1.25, "Beat attention", r"$z_b=\mu\!\left(A(H)\right)$", TEAL),
        (3.02, 1.25, "Timed beat attention", r"$z_b=\mu\!\left(A(H+P_t)\right)$", TEAL),
    )
    for x, y, title, formula, color in cards:
        box(ax, x, y, 2.42, 1.00, fill="white", edge="#C1CDD5")
        text(ax, x + 1.21, y + .76, title, size=8, weight="bold", color=color)
        text(ax, x + 1.21, y + .35, formula, size=10)
    arrow(ax, [(5.65, 3.20), (6.12, 3.20)], color=TEAL, lw=1.1)
    text(ax, 5.88, 3.50, r"$z_b$", size=10, color=TEAL)
    text(ax, .26, .69, r"$H=(f(x_k))_{k=1}^K$; $\mu$: mean over valid beats", ha="left", size=7.8, color=MUTED)
    text(ax, .26, .35, r"$A$: beat attention; $P_t$: scaled timestamp encoding", ha="left", size=7.8, color=MUTED)

    for extension in ("svg", "pdf", "png"):
        fig.savefig(output / f"fusionnet_integrated_architecture.{extension}", dpi=400)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    draw(output)
    (output / "caption.txt").write_text(CAPTION + "\n")
    (output / "technical_notes.txt").write_text(TECHNICAL_NOTES + "\n")
    paths = ["src/bp_monitor_att_fusion/models.py", "src/bp_monitor_att_fusion/readout_models.py",
             "src/bp_monitor_att_fusion/beat_models.py", "scripts/draw_track1_fusionnet_architecture.py"]
    data = {"scope": ["N03", "N05", "N07", "N08", "N09", "N10"],
            "token_dimension": 64, "shared_branches": 5, "extra_beat_tokens": 1,
            "skip": "Five original global summaries concatenated with updated CLS; absent in N05",
            "extra_beat_direct_skip": False,
            "N03": "Global-token backbone and global-summary skip",
            "N05": "Global-token backbone; CLS-only readout",
            "N07": "z_b = f(mean_k x_k)", "N08": "z_b = mean_k f(x_k)",
            "N09": "z_b = masked_mean(A(H))", "N10": "z_b = masked_mean(A(H + P_t))",
            "P_t": "Fixed sinusoidal codes of physical beat timestamps, scaled by 0.1",
            "sources": [{"path": str(ROOT / p), "sha256": digest(ROOT / p)} for p in paths],
            "new_model_fits": 0}
    (output / "diagram_spec.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"output": str(output), "formats": ["svg", "pdf", "png"]}, indent=2))


if __name__ == "__main__":
    main()
