#!/usr/bin/env python3
"""Report a verified full-data refit without estimating unavailable test error."""
import argparse
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bp_monitor_att_fusion.mean_beat_final import verify_completed, sealed, seal, inventory, SEEDS
from bp_monitor_att_fusion.runtime import atomic_json, hash_file, read_json


def report(run, verification, output):
    run, verification, output = map(lambda p: Path(p).resolve(), (run, verification, output))
    if output.exists():
        raise ValueError("Report output already exists")
    verify_completed(run)
    receipt = sealed(verification)
    if receipt["status"] != "passed" or receipt["identity"]["complete_sha256"] != hash_file(run / "complete.json"):
        raise ValueError("Independent acceptance does not bind this completed run")
    output.mkdir(parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    fits = {}
    for seed in SEEDS:
        directory = run / "fits" / f"seed{seed}"
        history = read_json(directory / "history.json")
        fits[str(seed)] = sealed(directory / "manifest.json")
        epochs = [r["epoch"] for r in history["epochs"]]
        axes[0].plot(epochs, [r["train"]["weighted_mae"] for r in history["epochs"]], marker="o", ms=3, label=str(seed))
        axes[1].plot([r["step"] for r in history["steps"]], [r["learning_rate_used"] for r in history["steps"]],
                     label=str(seed), alpha=.7)
    axes[0].set(xlabel="Completed epoch", ylabel="Training weighted MAE (mmHg)",
                title="Clean five-view training predictions", xticks=range(1,12))
    axes[0].legend(title="Seed", fontsize=8)
    axes[1].set(xlabel="Optimizer update", ylabel="Learning rate used", title="First 627 of 1,824 scheduled updates")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Mean Beats full-data refit · fixed epoch 11 · no validation checkpoint selection")
    for suffix in ("png", "svg"):
        fig.savefig(output / f"training_curves.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    with np.load(run / "final/test_predictions.npz", allow_pickle=False) as saved:
        summaries = {}
        for stage in ("blend_round_corrected", "blend_high_bp"):
            values = saved["stage_" + stage]
            summaries[stage] = {target: {"min":float(values[:,i].min()), "mean":float(values[:,i].mean()),
                                        "max":float(values[:,i].max())} for i,target in enumerate(("SBP","DBP"))}
    def link(path):
        return os.path.relpath(path,output)
    text = ["# Mean Beats hybrid — full-data refit and test submissions", "",
        "Five Mean Beats networks were refitted from scratch on all **900 labelled subjects / 3,620 recordings**. Both requested **401-row** test submissions are complete and independently verified. No test labels or leaderboard feedback were used, and no files were uploaded.", "",
        "| Submission | Postprocessing |", "|---|---|",
        f"| [sub_blend.csv]({link(run/'final/sub_blend.csv')}) | 0.7 Mean Beats + 0.3 LightGBM; subject averaging and full-training round correction |",
        f"| [sub_blend_aami.csv]({link(run/'final/sub_blend_aami.csv')}) | Same pipeline plus fixed 1.3 stretch above training medians |", "",
        "The five neural seeds are **1000–1004**, each with **11 fixed epochs**: 57 updates per epoch, 627 per fit and **3,135 total**. This uses the first 11 epochs of the original 32-epoch OneCycle schedule (maximum LR 0.002), not a compressed 11-epoch cycle. Eleven is the user-selected median of development best epochs 11/23/9. There is no new best-validation selection or tuning.", "",
        "The original upstream full-data LightGBM ensemble (five SBP/DBP pairs, seeds 0–4) is reused after exact saved-model prediction replay. Context statistics and target centering are fitted on all 900 labelled subjects, with scale 12. Round corrections and high-BP medians are computed on the same full training population; medians are **115 SBP / 74.5 DBP mmHg**.", "",
        "![Training curves](training_curves.png)", "",
        "These are **training** curves. The development validation subjects are included in final fitting, and competition-test labels are unavailable; these curves are not validation or test performance.", "",
        "| Seed | Training SBP MAE | Training DBP MAE | Training weighted MAE | Committed updates |", "|---:|---:|---:|---:|---:|"]
    for seed, fit in fits.items():
        m=fit["final_training_metrics"]
        text.append(f"| {seed} | {m['sbp_mae']:.4f} | {m['dbp_mae']:.4f} | {m['weighted_mae']:.4f} | {fit['completed_steps']} |")
    text += ["", "## Prediction ranges, not performance scores", "",
        "| Output | Target | Minimum | Mean | Maximum |", "|---|---|---:|---:|---:|"]
    for stage, targets in summaries.items():
        for target, values in targets.items():
            text.append(f"| {stage} | {target} | {values['min']:.2f} | {values['mean']:.2f} | {values['max']:.2f} |")
    text += ["", "## Verification and provenance", "",
        "The accepted labelled beat cache is reused. Every new test recording has two independently loaded raw inputs and two exactly matching guarded extractions, with original upstream parity checks. Missing/unavailable beats retain their recordings. Saved preprocessing is applied without fitting during prediction.", "",
        "Every final neural model is reloaded and reproduces its train/test predictions and all five standardized views exactly. A separate zero-fit pipeline replay reproduces both submission files byte-for-byte. Independent verification checks all-training preprocessing, the learning-rate/momentum prefix, seed/view arithmetic, frozen blending, eight postprocessing stages, official IDs/order/rounding, and historical preservation.", "",
        f"- [Frozen recipe]({link(ROOT/'dev_plans/att_fusion/07_mean_beat_final_refit.md')})",
        f"- [Saved pipeline bundle]({link(run/'final/bundle.json')})",
        f"- [Independent verification]({link(verification)})",
        f"- [Historical preservation and test delivery record]({link(ROOT/'docs/methods/att_fusion/m6_mean_beat_final_v1.results.json')})", "",
        f"- [Execution record and retained incidents]({link(ROOT/'dev_plans/att_fusion/08_mean_beat_final_results.md')})", "",
        "The completed development result remains 6.4282 mmHg weighted MAE for the standard Mean Beats hybrid versus 6.5876 for original FusionNet hybrid. Those were different development fits on the frozen split; they are not measurements of this refitted ensemble's test performance. The refitted pipelines share full-data fitting, five-seed ensembles and postprocessing, but differ in neural architecture, learning-rate schedule and selected blend weight.", "",
        "Runtime-integrity causes remain unresolved. Retained incidents include a preflight synthetic input-checksum failure, a native crash before preparation, and a rejected two-pass test extraction. Each continuation is separately reviewed; rejected outputs are excluded and original evidence is retained. The execution record gives the complete accounting. Accepted production inputs and outputs pass the unchanged checks; no tolerance relaxation is used.", ""]
    (output / "README.md").write_text("\n".join(text))
    atomic_json(output / "summary.json", {"test_prediction_summaries":summaries,
        "training_metrics":{s:v["final_training_metrics"] for s,v in fits.items()}, "test_performance_available":False})
    verify_completed(run)
    result=seal({"status":"complete","kind":"mean_beat_final_report","run_complete_sha256":hash_file(run/'complete.json'),
        "verification_sha256":hash_file(verification),"renderer_sha256":hash_file(__file__),"files":inventory(output)})
    atomic_json(output/'manifest.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','verification','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    report(args.run,args.verification,args.output)
    print('Report complete:',args.output)
