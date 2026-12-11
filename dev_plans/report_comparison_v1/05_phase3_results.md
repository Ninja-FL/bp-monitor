# Phase 3 — completed DNN comparison and raw hybrid

**Status: complete and independently verified, 2026-10-22.** All seven Phase 3 tasks (steps 5–6) in the [frozen checklist](03_remaining_experiments.md) are complete. Phase 4 remains pending. The Phase 1 protocol, inventory and historical completion records are preserved.

The agreed 16-condition DNN pool is complete. All rows use the frozen 720-subject / 2,896-record training split and 180-subject / 724-record validation split. Errors are recording-weighted, in mmHg: `WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE`.

The selected components are **C09** and **N08-01**. The selected raw blend is **0.6 × classical + 0.4 × DNN**. The same weight applies to SBP and DBP.

| Raw pipeline | Validation SBP MAE | Validation DBP MAE | Validation WMAE |
|---|---:|---:|---:|
| C09: Updated full model, training-only adaptation | 7.3362 | 5.3767 | 6.5524 |
| N08-01: B: mean beat embeddings | 7.7120 | 5.3164 | 6.7537 |
| Selected hybrid | 7.2872 | 5.2381 | 6.4675 |

## All eligible DNN conditions

CNN seeds are 42/43/44; all other neural seeds are 0/1/2. Each ensemble averages the unrounded per-seed predictions in float64 before calculating errors. Selected epochs retain the original per-seed checkpoint rules. The fixed eight-epoch conditions remain eligible candidates.

| Candidate | Architecture | Main policy | Epochs by ascending seed | Train WMAE | Validation SBP MAE | Validation DBP MAE | Validation WMAE |
|---|---|---|---|---:|---:|---:|---:|
| N01-01 | Supplied CNN–BiLSTM | Validation selected | 13, 15, 15 | 6.8700 | 8.0805 | 6.1282 | 7.2996 |
| N02-01 | Original upstream four-branch FusionNet | Fixed final | 8, 8, 8 | 5.1005 | 7.9772 | 5.4224 | 6.9553 |
| N03-01 | Global tokens + CLS and global summaries | Fixed final | 8, 8, 8 | 5.0418 | 7.9794 | 5.5164 | 6.9942 |
| N03-02 | Global tokens + CLS and global summaries | Validation selected | 13, 11, 14 | 4.2516 | 7.7978 | 5.2701 | 6.7867 |
| N03-03 | Global tokens + CLS and global summaries | Validation selected | 16, 18, 15 | 3.6164 | 7.8715 | 5.2438 | 6.8204 |
| N03-04 | Global tokens + CLS and global summaries | Validation selected | 17, 20, 18 | 3.7266 | 7.8900 | 5.4054 | 6.8961 |
| N04-01 | Temporal tokens + CLS and global summaries | Fixed final | 8, 8, 8 | 5.0654 | 8.0110 | 5.4810 | 6.9990 |
| N04-02 | Temporal tokens + CLS and global summaries | Validation selected | 6, 20, 16 | 4.1343 | 7.8344 | 5.3605 | 6.8448 |
| N04-03 | Temporal tokens + CLS and global summaries | Validation selected | 13, 19, 23 | 3.3546 | 8.0863 | 5.3271 | 6.9826 |
| N04-04 | Temporal tokens + CLS and global summaries | Validation selected | 13, 25, 24 | 3.4465 | 8.0170 | 5.4678 | 6.9973 |
| N05-01 | Global tokens + CLS-only | Validation selected | 24, 13, 27 | 3.4986 | 7.7765 | 5.4274 | 6.8369 |
| N06-01 | Temporal tokens + CLS-only | Validation selected | 8, 13, 14 | 4.5671 | 7.9252 | 5.3060 | 6.8775 |
| N07-01 | A: averaged waveforms | Validation selected | 11, 21, 16 | 3.8431 | 7.7266 | 5.3063 | 6.7585 |
| N08-01 | B: mean beat embeddings | Validation selected | 11, 23, 9 | 4.1538 | 7.7120 | 5.3164 | 6.7537 |
| N09-01 | C: unordered beat attention | Validation selected | 9, 23, 15 | 3.9888 | 7.8798 | 5.3178 | 6.8550 |
| N10-01 | D: timestamped beat attention | Validation selected | 11, 7, 15 | 4.5121 | 7.7986 | 5.3852 | 6.8333 |

Condition IDs map to the frozen inventory: N03/N04 conditions 01, 02, 03, 04 use respectively 8 epochs/LR 0.002, 32 epochs/LR 0.002, 32 epochs/LR 0.004 and 32 epochs/LR 0.008. N01 uses 15 epochs/LR 0.001; N02 uses 8 epochs/LR 0.002; N05–N10 use 32 epochs/LR 0.002.

## Final-epoch supplements

These 13 rows are supplements to the selected-policy comparison. Together with the three fixed-final main rows they preserve the original fixed-final checkpoint comparisons, using the report-standard float64 ensemble accumulation. The matched ablation studies retain their original primary interpretation; these rows are not additional candidates for raw component selection.

| Candidate | Final epoch | Train WMAE | Validation SBP MAE | Validation DBP MAE | Validation WMAE |
|---|---:|---:|---:|---:|---:|
| N01-01 | 15 | 6.8452 | 8.0898 | 6.1451 | 7.3119 |
| N03-02 | 32 | 2.9930 | 8.1168 | 5.3668 | 7.0168 |
| N03-03 | 32 | 2.6117 | 8.1442 | 5.3718 | 7.0352 |
| N03-04 | 32 | 2.7084 | 8.2274 | 5.4440 | 7.1140 |
| N04-02 | 32 | 3.0325 | 8.1098 | 5.3813 | 7.0184 |
| N04-03 | 32 | 2.5891 | 8.2578 | 5.4409 | 7.1310 |
| N04-04 | 32 | 2.7032 | 8.2568 | 5.5487 | 7.1736 |
| N05-01 | 32 | 3.0423 | 7.9444 | 5.5992 | 7.0064 |
| N06-01 | 32 | 2.9823 | 8.2726 | 5.4874 | 7.1585 |
| N07-01 | 32 | 2.9656 | 8.0033 | 5.3781 | 6.9532 |
| N08-01 | 32 | 2.9592 | 8.1309 | 5.4199 | 7.0465 |
| N09-01 | 32 | 3.0013 | 8.1581 | 5.4217 | 7.0635 |
| N10-01 | 32 | 3.0111 | 8.1237 | 5.3775 | 7.0252 |

## Selected condition per architecture

| Architecture | Condition | Validation WMAE |
|---|---|---:|
| N01 | N01-01 | 7.2996 |
| N02 | N02-01 | 6.9553 |
| N03 | N03-02 | 6.7867 |
| N04 | N04-02 | 6.8448 |
| N05 | N05-01 | 6.8369 |
| N06 | N06-01 | 6.8775 |
| N07 | N07-01 | 6.7585 |
| N08 | N08-01 | 6.7537 |
| N09 | N09-01 | 6.8550 |
| N10 | N10-01 | 6.8333 |

## All raw blend weights

| DNN weight | Train WMAE | Validation SBP MAE | Validation DBP MAE | Validation WMAE |
|---:|---:|---:|---:|---:|
| 0.0 | 4.0937 | 7.3362 | 5.3767 | 6.5524 |
| 0.1 | 4.0357 | 7.3032 | 5.3262 | 6.5124 |
| 0.2 | 3.9907 | 7.2859 | 5.2851 | 6.4856 |
| 0.3 | 3.9583 | 7.2806 | 5.2566 | 6.4710 |
| 0.4 | 3.9375 | 7.2872 | 5.2381 | 6.4675 |
| 0.5 | 3.9304 | 7.3071 | 5.2268 | 6.4749 |
| 0.6 | 3.9405 | 7.3455 | 5.2227 | 6.4964 |
| 0.7 | 3.9662 | 7.4040 | 5.2280 | 6.5336 |
| 0.8 | 4.0100 | 7.4826 | 5.2460 | 6.5880 |
| 0.9 | 4.0720 | 7.5832 | 5.2763 | 6.6605 |
| 1.0 | 4.1538 | 7.7120 | 5.3164 | 6.7537 |

## Provenance and interpretation

Phase 3 adds two completed 15-epoch CNN training runs. An earlier seed-43 attempt stopped on a MATLAB-file decoding exception after 25 optimizer updates, before any completed epoch or checkpoint; it is preserved separately. Across attempts there were three training starts, two completed fits and one failed partial fit. A separate replay attempt failed before any fit on a decompression exception. The accepted CNN seed 42 and 45 existing fusion-condition fits are reused, for 48 distinct DNN fits in the comparison. M5 controls are counted once. Saved-model exporters check checkpoint choices and prediction replay; the independent comparison verifier checks source bindings, all ensemble/metric/blend arithmetic, candidate coverage and selection.

Family ties are resolved against the global minimum within 1e-9 mmHg by ascending architecture/candidate ID; tied blend minima use the lower DNN weight. All nine classical contenders are evaluated. C00 remains a reference. Selection uses validation raw WMAE only, and training metrics use clean evaluation-mode inference.

The selected pair and raw weight are frozen for Phase 4. Subject averaging, round correction, high-BP stretching and uncertainty analysis have not been applied here. This is development selection on a repeatedly examined cohort, not independent test performance. The component pair is chosen by individual performance rather than an exhaustive search over all possible model pairs.

Per-seed variability in `seed_spread.csv` is descriptive training-seed variation on the same cohort, not a confidence interval. Full-precision metrics and provenance are in `summary.json`; individual predictions remain in the local run directory.

## Verification and execution

The independent CNN verifier replayed all selected/final train and validation
outputs with **maximum difference 0.0 mmHg**. The existing-model export reproduced
all **81 historical checkpoint states** exactly. The final comparison verifier
recomputed **352 raw metric sets**, checked all 16 conditions, 11 blend weights,
three-seed averages and selection rules. All 602 audited historical files and
nine expected absences remain unchanged.

**44 focused tests passed** across the CNN runner (12), CNN replay verifier (10),
comparison verifier (9), ensemble/selection assembly (8) and existing-model
exporter (5). These targeted suites were run separately as their implementations
were completed; they do not represent additional scientific training runs.

The successful two-fit CNN run needed no decoder retries. Earlier failed attempts,
the 25 discarded optimizer updates, and two zero-fit startup/preflight stops are
retained in the [execution note](phase3_input_provenance.md) and the bound
[execution amendment](../../results/track1/report_neural_v1/20261022_baseline_v4/execution_amendment.json).
Two MAT files returned different bytes through ordinary versus direct disk reads.
The successful run used separate copies matching the accepted SHA-256 values
exactly; original files are untouched. The cause of that read discrepancy remains
unestablished.

Following the user's execution preference, both new fits finish before checkpoint
replay diagnostics. Small numerical replay differences within the existing
0.002 mmHg prediction and 0.0002 mmHg metric tolerances are recorded as warnings.
Data identity, frozen partitions, labels, shapes and finite values remain checked.
The observed decoder exceptions have at most two logged same-record read retries;
no record is skipped or substituted. The final CNN verification needed no numerical
warnings or decoder retries.

## Results and implementation

- [Classical comparison completed in Phase 2](04_phase2_results.md).
- [Full-precision aggregate results](phase3_results.json), including classical,
  neural, per-seed, selected/final and all blend metrics.
- [Detailed local report and CSV exports](../../reports/track1/report_comparison_v1/20261022_raw/README.md):
  232 neural metric rows and 174 descriptive seed-spread rows; 29 distinct policies.
- [Final independent acceptance](../../results/track1/report_comparison_v1/20261022_raw_verification/verification.json)
  and [implementation check record](phase3_verification.json).
- [CNN checkpoints, histories and predictions](../../results/track1/report_neural_v1/20261022_baseline_v4)
  and [CNN independent replay](../../results/track1/report_neural_v1/20261022_baseline_v4_verification/verification.json).
- [Existing fusion-model exports](../../results/track1/report_neural_v1/20261022_existing_v3)
  and [complete comparison arrays](../../results/track1/report_comparison_v1/20261022_raw).
- [Frozen comparison configuration](../../configs/methods/report_neural_v1.json),
  [additive CNN runner](../../src/bp_monitor_report/neural_baseline.py),
  [existing-model exporter](../../src/bp_monitor_report/neural_existing.py),
  [comparison assembly](../../src/bp_monitor_report/neural_comparison.py),
  [CNN verifier](../../src/bp_monitor_report/neural_baseline_verify.py),
  [comparison verifier](../../src/bp_monitor_report/neural_verify.py) and
  [report renderer](../../src/bp_monitor_report/neural_reporting.py).

Run artifacts remain local under the repository's existing Git exclusions.
The source, configuration, aggregate JSON and this completion record can be
versioned. The existing Phase 1/2 documents remain snapshots of their own phases.
The root README provides navigation to the current completion record.

The accepted execution used the existing bp-monitor environment, including
Python 3.13.15, PyTorch 2.11.0+cu128, NumPy 2.5.3 and SciPy 1.18.1. The model,
loader, helper snapshots and effective data root are pinned in the CNN run's
configuration/preflight records. No package upgrade was performed.

The final commands were:

```bash
python scripts/run_track1_report_baseline.py \
  --run-dir results/track1/report_neural_v1/20261022_baseline_v4 \
  --data-root results/track1/report_neural_v1/20261022_recovered_inputs

python scripts/verify_track1_report_baseline.py \
  --run results/track1/report_neural_v1/20261022_baseline_v4 \
  --output results/track1/report_neural_v1/20261022_baseline_v4_verification \
  --device cuda

python scripts/run_track1_report_comparison.py \
  --output results/track1/report_comparison_v1/20261022_raw \
  --classical results/track1/report_classical_v1/20261022_development \
  --classical-verification results/track1/report_classical_v1/20261022_development_verification/verification.json \
  --baseline results/track1/report_neural_v1/20261022_baseline_v4 \
  --baseline-verification results/track1/report_neural_v1/20261022_baseline_v4_verification/verification.json \
  --existing results/track1/report_neural_v1/20261022_existing_v3 \
  --existing-verification results/track1/report_neural_v1/20261022_existing_v3/verification.json

python scripts/verify_track1_report_neural.py \
  --run results/track1/report_comparison_v1/20261022_raw \
  --output results/track1/report_comparison_v1/20261022_raw_verification

python scripts/report_track1_report_comparison.py \
  --run results/track1/report_comparison_v1/20261022_raw \
  --verification results/track1/report_comparison_v1/20261022_raw_verification/verification.json \
  --output reports/track1/report_comparison_v1/20261022_raw
```

These paths document the completed execution. Each command takes a fresh output
namespace; rerunning is not necessary to use the saved results.

## Phase 4 handoff

Freeze **C09 + N08-01, with neural weight 0.4**. Next apply the agreed
postprocessing stages to the same selected components and blend, perform the
paired subject-level uncertainty analysis, then prepare the report's figures,
Methods, Results and Discussion. No component or raw-weight reselection is
required. These remain development-selection results on the repeatedly examined
validation cohort; no independent test performance is claimed.
