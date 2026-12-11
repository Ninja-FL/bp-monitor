# Phase 4 — postprocessing, uncertainty and report completed

**Status: complete and independently verified, 2026-10-23.** All six Phase 4 tasks (steps 7–8) in the [frozen checklist](03_remaining_experiments.md) are complete. No additional model training is required for the agreed report. Phase 1–3 protocol, source and result artifacts remain preserved as historical records; their pending-phase statements describe their original completion dates.

The [study report draft](study_report.md) contains the Abstract, Methods, Results and Discussion, core tables, five scientific figures and the retained original DNN ablation conclusions. The [full generated tables](../../reports/track1/report_comparison_v1/20261023_final/tables.md) and [aggregate JSON](phase4_results.json) support report writing without loading models or individual predictions.

## Main findings

The component pair remains **C09 updated LightGBM + N08-01 Mean Beats**, with **60% classical / 40% DNN**. All scores use the same 180 validation subjects and 724 recordings. WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE; units are mmHg.

| Pipeline | Raw WMAE | After subject averaging | After averaging + round correction |
|---|---:|---:|---:|
| Updated LightGBM C09 | 6.5524 | 6.4637 | 6.4389 |
| Mean Beats N08-01 | 6.7537 | 6.4945 | 6.4623 |
| Frozen hybrid | 6.4675 | 6.3471 | 6.3252 |

The raw hybrid's WMAE difference from LightGBM is **−0.0848**, with conditional 95% interval **[−0.2538, +0.0829]**. Its small observed improvement is uncertain. The corrected hybrid has SBP/DBP MAEs **7.1422 / 5.0995** and WMAE **6.3252 [5.6877, 6.9936]**. Subject processing assumes multiple recordings per participant; it is a separate prediction setting from the raw per-recording endpoint.

Fixed exploratory stretch factors 1.3 and 1.7 worsen each pipeline's point-estimate WMAE. The hybrid rises to **6.4145** and **6.9716**, respectively. These alternatives remain exploratory; neither model selection nor the blend weight was changed.

## Completed work

| Task | Completion evidence |
|---|---|
| P4.1 Same processing for selected components and hybrid | Raw, subject averaging and training-derived round correction exported for all three fixed pipelines |
| P4.2 Fixed exploratory high-BP alternatives | Factors 1.3/1.7 applied after correction with training medians 115/75 mmHg; 1.7 leaderboard provenance disclosed |
| P4.3 Uncertainty and matched contrasts | 10,000 paired whole-subject bootstrap draws; 54 metric rows and 24 paired contrasts, including all three target metrics |
| P4.4 Tables and figures | Complete classical/DNN/stage/contrast tables; protocol and inputs; learning curves; aggregate error plots; five PNG and five PDF figures |
| P4.5 Report draft | Methods, Results and Discussion cover common split, selection, unequal inputs/budgets, original inconclusive ablations, exploratory negative results and limitations |
| P4.6 Evidence/presentation audit | Independent reconstruction passed; focused tests passed; exported tables checked against accepted JSON; all five PNG/PDF figures visually inspected; final local links checked |

There are **39 raw table rows** (ten classical/reference, sixteen main neural conditions and thirteen final neural supplements) plus **fifteen selected pipeline-stage rows**. These 54 rows are not 54 independently trained models: raw selected-component rows are repeated for context. The contrast inventory contains fourteen standard and ten exploratory contrasts. Supplemental CSVs include 228 per-seed metric rows, 76 descriptive seed-spread rows, eleven raw blend weights, 141 per-seed history rows and twelve clean checkpoint-evaluation points.

## Numerical verification and scientific limits

Phase 4 performs **zero new model fits and zero model forward passes**. One training-only calibration fit uses 720 subjects / 2,896 records. It neither reads raw signal files nor loads neural checkpoints. The independent verifier reconstructs all 108 train/validation prediction arrays, all metric and interval sets, and the 24 paired differences from accepted Phase 3 arrays. Exact subject draw identities and recording multiplicity are retained. The maximum numerical difference is **2.842170943040401e−14 mmHg**, within the declared **1e−9 mmHg** arithmetic tolerance. The analysis recorded no numerical warnings.

Thirteen focused tests passed: nine for the analysis and four for the independent verifier. They cover training-only calibration, centering with missing/unseen rounds, above-median stretch thresholds, unequal recording counts, repeated subject sampling, paired differences, linear percentiles, scope and preservation of existing outputs. Source identities and split/ID integrity are checked separately from floating-point diagnostics. No scientific experiment was stopped or repeated during Phase 4.

Bootstrap intervals are conditional and pointwise. They keep fitted models, checkpoints, selected components, blend weight and calibration fixed, and do not account for training variability, repeated validation use, selection optimism or multiple comparisons. The report preserves the original matched DNN studies' fixed-final primary analyses instead of replacing them with validation-selected results. Descriptive agreement plots use repeated recordings and do not establish clinical compliance. No independent test evaluation or full-data refit was performed.

## Artifacts

- [Study report draft](study_report.md) and [aggregate results](phase4_results.json).
- [Full tables and captions](../../reports/track1/report_comparison_v1/20261023_final/tables.md), [CSV tables](../../reports/track1/report_comparison_v1/20261023_final/tables) and [PNG/PDF figures](../../reports/track1/report_comparison_v1/20261023_final/figures).
- [Accepted analysis](../../results/track1/report_comparison_v1/20261023_final/complete.json) and [independent acceptance](../../results/track1/report_comparison_v1/20261023_final_verification/verification.json).
- [Implementation and presentation audit](phase4_verification.json).
- [Frozen Phase 4 configuration](../../configs/methods/report_final_v1.json), [analysis implementation](../../src/bp_monitor_report/final_analysis.py), [independent verifier](../../src/bp_monitor_report/final_analysis_verify.py) and [report renderer](../../src/bp_monitor_report/final_reporting.py).

The accepted analysis lives under `results/track1/report_comparison_v1/20261023_final`; the generated report lives under `reports/track1/report_comparison_v1/20261023_final`. Models and earlier predictions retain their Phase 2/3 locations. Individual predictions, bootstrap arrays, generated tables and figures remain local under the existing Git exclusions. Source, configuration, report draft, aggregate JSON and completion/audit documents can be versioned. A Git checkout alone does not transfer local run artifacts.

## Reproduction commands

The accepted commands used the existing `/home/hshi/anaconda3/envs/bp-monitor/bin/python` environment. No packages were upgraded. From the repository root:

```bash
python scripts/run_track1_report_analysis.py \
  --output results/track1/report_comparison_v1/20261023_final

python scripts/verify_track1_report_analysis.py \
  --run results/track1/report_comparison_v1/20261023_final \
  --output results/track1/report_comparison_v1/20261023_final_verification

MPLCONFIGDIR=/tmp/bp-report-matplotlib \
python scripts/report_track1_report_analysis.py \
  --analysis results/track1/report_comparison_v1/20261023_final \
  --verification results/track1/report_comparison_v1/20261023_final_verification/verification.json \
  --output reports/track1/report_comparison_v1/20261023_final
```

These commands document the completed execution. Each takes a fresh output directory; rerunning is unnecessary to use the saved report. Tests use `PYTHONPATH=src python -m unittest bp_monitor_report.tests.test_final_analysis bp_monitor_report.tests.test_final_analysis_verify`.

The agreed four-phase development comparison is finished. External/nested evaluation, new feature or architecture ablations, full-data models and iPhone deployment are separate optional tasks.
