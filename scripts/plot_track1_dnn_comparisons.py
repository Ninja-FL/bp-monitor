#!/usr/bin/env python3
"""Four report comparisons from saved DNN ensembles and paired bootstrap draws.

Uses validation-selected checkpoints from the matched 32-epoch comparison.
No training, inference, new resampling, or changes to accepted analyses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/track1/report_matched_fusion_v1/20261023_final"
VERIFICATION = ROOT / "results/track1/report_matched_fusion_v1/20261023_final_verification/verification.json"
OUTPUT = ROOT / "reports/track1/report_matched_fusion_v1/20261026_dnn_comparisons"
CANDIDATES = {"N03": "N03-02", "N05": "N05-01", "N07": "N07-01",
              "N08": "N08-01", "N09": "N09-01", "N10": "N10-01"}
PANELS = (
    {"title": "(a) Global-summary skip connection", "reference": "N03", "comparison": "N05",
     "labels": ("With skip", "Without skip (CLS-only)"), "ys": (14.3, 13.3),
     "interpretation": "Removal of the direct global-summary readout, with a corresponding capacity change."},
    {"title": "(b) Location of beat averaging", "reference": "N07", "comparison": "N08",
     "labels": ("Average waveforms", "Average embeddings"), "ys": (10.6, 9.6),
     "interpretation": "Averaging aligned waveforms before encoding versus averaging individually encoded beats."},
    {"title": "(c) Beat timestamp information", "reference": "N09", "comparison": "N10",
     "labels": ("Beat attention, no timestamps", "Beat attention, with timestamps"), "ys": (6.9, 5.9),
     "interpretation": "Beat attention without versus with physical-time encodings."},
    {"title": "(d) Addition of a timed beat branch", "reference": "N03", "comparison": "N10",
     "labels": ("Global fusion", "Global fusion + timed beats"), "ys": (3.2, 2.2),
     "interpretation": "Adds individual-beat inputs, a beat encoder and timed beat attention to global fusion; "
                       "not an isolated comparison of attention placement."},
)
CAPTION = (
    "DNN comparisons on the common development-validation split: (a) global-summary skip connection, "
    "(b) waveform versus embedding averaging, (c) beat timestamp information, and (d) addition of a "
    "timed beat branch to global fusion. Left: WMAE of three-seed prediction ensembles. Right: paired "
    "WMAE differences, defined as the second model minus the first in each panel; negative values "
    "favour the second model. Differences are calculated before rounding; displayed values use three "
    "decimal places. Lines denote pointwise 95% intervals from the same 10,000 subject-bootstrap "
    "resamples (180 subjects, 724 recordings). All models use 32 epochs, maximum learning rate 0.002 "
    "and validation-selected checkpoints. N10 retains N03's global fusion and adds individual-beat "
    "processing; panel (d) therefore compares complete architectures. Intervals condition on the fitted "
    "models and selections and are not adjusted for selection or multiple comparisons."
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(analysis: Path, verification: Path) -> dict:
    receipt = json.loads(verification.read_text())
    complete_path = analysis / "complete.json"
    complete = json.loads(complete_path.read_text())
    if (receipt["status"] != "passed" or Path(receipt["run"]).resolve() != analysis
            or receipt["complete_sha256"] != digest(complete_path)):
        raise ValueError("Analysis does not match its saved verification receipt")
    sources = {}
    for name in ("metrics.json", "bootstrap.npz"):
        path = analysis / name
        actual = digest(path)
        if actual != complete["files"][name]:
            raise ValueError(f"Changed source: {name}")
        sources[name] = {"path": str(path), "sha256": actual}
    metrics = json.loads((analysis / "metrics.json").read_text())
    with np.load(analysis / "bootstrap.npz", allow_pickle=False) as archive:
        order = archive["row_order"].tolist()
        metric_index = archive["metric_order"].tolist().index("weighted_MAE")
        samples = archive["metrics"][:, :, metric_index]
        n_draws = len(samples)
        n_subjects = len(archive["subjects"])
        n_recordings = int(archive["record_counts"].sum())
    rows, draws = {}, {}
    for method, candidate in CANDIDATES.items():
        key = "raw_neural_" + candidate + "_main"
        item = metrics["rows"][key]
        estimate = float(item["validation"]["weighted_MAE"])
        interval = item["validation_ci95"]["weighted_MAE"]
        draws[method] = samples[:, order.index(key)]
        np.testing.assert_allclose(np.percentile(draws[method], [2.5, 97.5], method="linear"),
                                   interval, rtol=0, atol=1e-12)
        rows[method] = {"candidate": candidate, "source_row": key, "ensemble_WMAE": estimate,
                        "ci95": interval, "validation_metrics": item["validation"]}
    contrasts = []
    for panel in PANELS:
        reference, comparison = panel["reference"], panel["comparison"]
        differences = draws[comparison] - draws[reference]
        limits = np.percentile(differences, [2.5, 97.5], method="linear")
        contrast = {key: value for key, value in panel.items() if key != "ys"}
        contrast.update({"direction": f"{comparison} minus {reference}",
                         "WMAE_difference": rows[comparison]["ensemble_WMAE"] - rows[reference]["ensemble_WMAE"],
                         "ci95": limits.tolist(), "ci_includes_zero": bool(limits[0] <= 0 <= limits[1])})
        contrasts.append(contrast)
    for name, path in (("verification", verification), ("renderer", Path(__file__).resolve())):
        sources[name] = {"path": str(path), "sha256": digest(path)}
    return {"metric": "WMAE = 0.6 SBP MAE + 0.4 DBP MAE", "units": "mmHg",
            "endpoint": "raw per-recording development validation", "training_epochs": 32,
            "maximum_learning_rate": 0.002, "seeds": [0, 1, 2],
            "checkpoint_policy": "best validation WMAE per seed", "rows": rows, "contrasts": contrasts,
            "bootstrap_draws": n_draws, "bootstrap_unit": "subject", "validation_subjects": n_subjects,
            "validation_recordings": n_recordings, "percentile_method": "linear",
            "contrast_provenance": "Additional requested contrasts derived from the accepted shared bootstrap draws; "
                                   "historical fixed-final ablation analyses remain separate.",
            "interval_scope": "conditional pointwise intervals; not adjusted for selection or multiplicity",
            "new_model_fits": 0, "new_forward_passes": 0, "new_bootstrap_draws": 0, "sources": sources}


def draw(data: dict, output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.linewidth": .6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(7.3, 5.45), facecolor="white")
    ax = fig.add_axes([.365, .20, .30, .68], facecolor="none")
    effect = fig.add_axes([.77, .20, .20, .68], facecolor="none")
    mixed = blended_transform_factory(fig.transFigure, ax.transData)
    for axis in (ax, effect):
        axis.set_ylim(1, 16)
        axis.set_yticks([])
        axis.tick_params(axis="x", length=3, labelsize=8, colors="#53606B")
        for spine in ("left", "top", "right"):
            axis.spines[spine].set_visible(False)
        axis.spines["bottom"].set_color("#A1A9B0")
    ax.set_xlim(6, 7.65)
    ax.set_xticks([6, 6.5, 7, 7.5])
    ax.set_xlabel("WMAE (mmHg); lower is better", fontsize=8, labelpad=7)
    effect.set_xlim(-.32, .32)
    effect.set_xticks([-.3, 0, .3], ["-0.3", "0", "+0.3"])
    effect.set_xlabel("Difference (mmHg)", fontsize=8, labelpad=7)
    blue, orange = "#356994", "#BE622C"

    for panel, contrast in zip(PANELS, data["contrasts"]):
        ys = panel["ys"]
        midpoint = sum(ys) / 2
        ax.add_patch(Rectangle((.015, min(ys) - .5), .97, max(ys) - min(ys) + 1.8,
                              transform=mixed, facecolor="#F3F5F7", edgecolor="none",
                              clip_on=False, zorder=-3))
        ax.text(.025, max(ys) + .8, panel["title"], transform=mixed, ha="left", va="center",
                fontsize=9, weight="bold", color="#18212A", clip_on=False)
        ax.vlines([6, 6.5, 7, 7.5], min(ys) - .3, max(ys) + .3,
                  color="#D7DDE3", linewidth=.55, zorder=-1)
        for method, label, y, color in zip((panel["reference"], panel["comparison"]),
                                         panel["labels"], ys, (blue, orange)):
            row = data["rows"][method]
            estimate = row["ensemble_WMAE"]
            low, high = row["ci95"]
            ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]],
                        fmt="o", color=color, ecolor=color, markersize=4.6,
                        capsize=2.5, capthick=.85, elinewidth=1.2, zorder=2)
            ax.text(.025, y, method, transform=mixed, ha="left", va="center", weight="bold",
                    fontsize=8.2, color=color, clip_on=False)
            ax.text(.085, y, label, transform=mixed, ha="left", va="center",
                    fontsize=8, color="#18212A", clip_on=False)
            ax.text(.718, y, f"{estimate:.3f}", transform=mixed, ha="right", va="center",
                    fontsize=8.5, color="#18212A", clip_on=False)
        estimate = contrast["WMAE_difference"]
        low, high = contrast["ci95"]
        effect.vlines(0, midpoint - .37, midpoint + .37, color="#7F8A93",
                      linestyle="--", linewidth=.75, zorder=0)
        effect.errorbar(estimate, midpoint, xerr=[[estimate - low], [high - estimate]],
                        fmt="D", color="#38434D", ecolor="#38434D", markersize=4.1,
                        capsize=2.5, capthick=.85, elinewidth=1.2, zorder=2)
        effect.text(.87, midpoint + .65, f"{panel['comparison']} - {panel['reference']}",
                    transform=mixed, ha="center", va="center", fontsize=8.1,
                    weight="bold", color="#38434D", clip_on=False)
        effect.text(.87, midpoint - .68, f"{estimate:+.3f} [{low:+.3f}, {high:+.3f}]",
                    transform=mixed, ha="center", va="center", fontsize=7.2,
                    color="#38434D", clip_on=False)

    fig.text(.025, .967, "DNN models: four paired comparisons", ha="left", va="top",
             fontsize=11, weight="bold", color="#18212A")
    fig.text(.025, .922, "Three-seed ensembles | 32 epochs | validation-selected checkpoints", ha="left", va="top",
             fontsize=8.2, color="#53606B")
    fig.text(.54, .872, "Validation WMAE", ha="center", va="bottom", fontsize=8.5, color="#38434D")
    fig.text(.87, .872, "Paired ΔWMAE [95% CI]", ha="center", va="bottom", fontsize=8.2, color="#38434D")
    fig.text(.025, .027,
             "Circles: model WMAE. Diamonds: second model minus first. Lines: 95% paired subject-bootstrap intervals.\n"
             "Negative differences favour the second model; all four difference intervals include zero.\n"
             "N10 adds a timed beat branch to global fusion. Intervals are conditional on fitted models and selection.",
             ha="left", va="bottom", fontsize=7.1, color="#38434D", linespacing=1.45)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"dnn_paired_comparisons_wmae.{extension}", dpi=400)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=ANALYSIS)
    parser.add_argument("--verification", type=Path, default=VERIFICATION)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    analysis, output = args.analysis.resolve(), args.output.resolve()
    if output == analysis or output.is_relative_to(analysis):
        raise ValueError("Figure outputs must be separate from accepted analysis")
    data = collect(analysis, args.verification.resolve())
    output.mkdir(parents=True, exist_ok=True)
    draw(data, output)
    (output / "figure_data.json").write_text(json.dumps(data, indent=2) + "\n")
    (output / "caption.txt").write_text(CAPTION + "\n")
    print(json.dumps({"output": str(output), "methods": len(data["rows"]),
                      "comparisons": [{k: c[k] for k in ("direction", "WMAE_difference", "ci95")}
                                      for c in data["contrasts"]],
                      "new_fits": 0, "bootstrap_draws_reused": data["bootstrap_draws"]}, indent=2))


if __name__ == "__main__":
    main()
