# Track 1 classical feature-to-label study

Run: `20261006_101137_376986`. Feature fingerprint: `843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e`.

**These are development-validation scores used to select hyperparameters and the winning method. They are not an untouched test estimate or a Kaggle score.**

Evaluated 385 candidate trials (385 with finite validation scores) across 21 completed model/feature-group comparisons.

The split is disjoint by subject. All recordings from each subject stay together. Metrics weight recordings equally and use mmHg: weighted MAE = 0.6 × SBP MAE + 0.4 × DBP MAE.

| Development partition | Subjects | Recordings |
|---|---:|---:|
| Training | 720 | 2896 |
| Validation | 180 | 724 |

Selected development candidate: **LightGBM with All (+ motion)** (`lgbm__all__002_c13443cc15`). Weighted MAE **6.8426 mmHg**, SBP MAE 7.7061, DBP MAE 5.5473.

The score may be optimistic because the same validation set is searched repeatedly. A later independent evaluation is needed to estimate performance after selection.

The development-training median reference has validation weighted MAE **10.7729 mmHg**. It predicts each target's training-partition median for every validation recording.

## Selected candidates for each comparison

Each row selects the lowest development-validation weighted MAE within that model and feature group. Feature counts are registry columns before training-only filtering; retained columns can differ after preprocessing.

| Feature group | Model | Input features | Train weighted MAE | Validation SBP MAE | Validation DBP MAE | Validation weighted MAE | Validation − train |
|---|---|---:|---:|---:|---:|---:|---:|
| PPG | Ridge | 1424 | 8.2541 | 10.8962 | 6.5481 | 9.1570 | 0.9028 |
| PPG | LightGBM | 1424 | 4.0440 | 10.1373 | 6.1867 | 8.5571 | 4.5130 |
| PPG | RBF SVR | 1424 | 6.9374 | 10.8061 | 6.3925 | 9.0406 | 2.1033 |
| PPG + ECG | Ridge | 1433 | 8.2259 | 10.8195 | 6.5173 | 9.0986 | 0.8727 |
| PPG + ECG | LightGBM | 1433 | 3.6452 | 10.0322 | 6.1533 | 8.4807 | 4.8355 |
| PPG + ECG | RBF SVR | 1433 | 7.0428 | 10.6775 | 6.3031 | 8.9278 | 1.8850 |
| PPG + ECG + PAT | Ridge | 1561 | 7.2105 | 10.5073 | 6.6055 | 8.9466 | 1.7360 |
| PPG + ECG + PAT | LightGBM | 1561 | 4.9353 | 9.9105 | 6.2164 | 8.4329 | 3.4976 |
| PPG + ECG + PAT | RBF SVR | 1561 | 6.9585 | 10.4960 | 6.3251 | 8.8276 | 1.8691 |
| PPG + ECG + PAT + demographics | Ridge | 1566 | 6.1345 | 9.0044 | 5.9493 | 7.7824 | 1.6479 |
| PPG + ECG + PAT + demographics | LightGBM | 1566 | 3.9215 | 7.7113 | 5.5474 | 6.8457 | 2.9242 |
| PPG + ECG + PAT + demographics | RBF SVR | 1566 | 4.9365 | 8.8731 | 5.7113 | 7.6084 | 2.6719 |
| All (+ motion) | Ridge | 1576 | 6.1286 | 9.0427 | 5.9527 | 7.8067 | 1.6781 |
| All (+ motion) | LightGBM | 1576 | 3.6091 | 7.7061 | 5.5473 | 6.8426 | 3.2335 |
| All (+ motion) | RBF SVR | 1576 | 4.9311 | 8.8742 | 5.6886 | 7.6000 | 2.6689 |
| Demographics only | Ridge | 5 | 7.4035 | 8.5815 | 6.7099 | 7.8329 | 0.4293 |
| Demographics only | LightGBM | 5 | 5.9593 | 8.0178 | 6.3154 | 7.3368 | 1.3775 |
| Demographics only | RBF SVR | 5 | 6.6728 | 8.0848 | 6.3803 | 7.4030 | 0.7302 |
| PPG + demographics | Ridge | 1429 | 6.2593 | 9.3003 | 5.9533 | 7.9615 | 1.7022 |
| PPG + demographics | LightGBM | 1429 | 3.8665 | 7.8091 | 5.5282 | 6.8967 | 3.0302 |
| PPG + demographics | RBF SVR | 1429 | 5.2802 | 9.1396 | 5.7067 | 7.7664 | 2.4862 |

![Weighted MAE comparisons](weighted_mae_heatmap.png)

[All candidate trials](all_trials.csv) · [Comparison table](comparison.csv)

## Additive feature groups and controls

The first five groups add ECG, PAT, demographics, then motion to PPG. The demographics-only and PPG-plus-demographics groups are controls: they show how far demographic information goes and whether ECG/PAT/motion improve beyond that simpler combination.

Delta = earlier-group MAE minus later-group MAE; positive values indicate lower error. Each comparison independently retunes its model, so these are practical pipeline comparisons, not causal or isolated feature-importance estimates.

![Additive feature comparisons](additive_deltas.png)

[Additive deltas](additive_deltas.csv) · [Control comparisons](control_comparisons.csv)

| Model | Control comparison | Improvement (mmHg) |
|---|---|---:|
| Ridge | Add PPG to demographics | -0.1286 |
| Ridge | Add demographics to PPG | 1.1955 |
| Ridge | Add ECG and PAT beyond PPG + demographics | 0.1792 |
| Ridge | Add ECG, PAT and motion beyond PPG + demographics | 0.1548 |
| LightGBM | Add PPG to demographics | 0.4401 |
| LightGBM | Add demographics to PPG | 1.6604 |
| LightGBM | Add ECG and PAT beyond PPG + demographics | 0.0510 |
| LightGBM | Add ECG, PAT and motion beyond PPG + demographics | 0.0541 |
| RBF SVR | Add PPG to demographics | -0.3634 |
| RBF SVR | Add demographics to PPG | 1.2742 |
| RBF SVR | Add ECG and PAT beyond PPG + demographics | 0.1581 |
| RBF SVR | Add ECG, PAT and motion beyond PPG + demographics | 0.1665 |

## Training and validation error gap

Training error is measured on the development-training partition with the selected fitted model. The validation-minus-training gap describes generalization on this split; a small gap alone does not establish useful predictive accuracy.

![Training and validation errors](train_validation_gap.png)

The local record-level residual plots show overprediction at lower BP and
underprediction at higher BP. Those plots and individual predictions are excluded
from this aggregate export. Aggregate MAE alone does not describe errors across
the BP range.

## Full-data refit and submission

The selected configuration was refitted on all labeled training records (3620 recordings). Its preprocessing is fitted again on those training records; hyperparameters are not retuned on competition-test data.

The final refitted model differs from the development model. Its competition-test predictions have no locally available labels and no locally measured test MAE. The development score above belongs to the earlier development model.

The model and 401-row CSV remain local under
`results/track1/feat2lab_study/20261006_101137_376986/final_fit/`.
The full-training fit keeps 733 SBP / 587 DBP boosting rounds and retains
1,559 of 1,576 input columns. [Summary metadata](summary.json) records the
submission checksum; the [acceptance audit](acceptance.json) confirms exact ID
order and byte-identical prediction regeneration.

## Additional full-training refits

The selected LightGBM models for [PPG + demographics](../../feat2lab_lgbm/20261006_101137_376986/ppg_demo/final_fit/report.md)
and [PPG + ECG + PAT + demographics](../../feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/final_fit/report.md)
were also refitted on all 900 training subjects, preserving each target's selected
boosting-round count. Their 401-row test submissions remain local. No test labels,
local test MAE, or submission upload is recorded.

## Reproducibility

The execution directory records resolved configuration, fixed subject split, environment, source provenance, all trial metrics, selected candidates, and persisted models. Resume must verify matching provenance. The report tables retain unsuccessful trial rows so failures cannot silently disappear from the study.

BP targets and model outputs remain in mmHg. No baseline z-score conversion, output clipping, post-hoc calibration, or test-label-based selection is applied.

The [export manifest](manifest.json) records source artifact and implementation hashes.
See the [method specification](../../../../methods/track1_classical_v1.md) and
[reproduction guide](../../../../REPRODUCIBILITY.md).
