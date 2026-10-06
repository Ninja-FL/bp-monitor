# Track 1 classical feature-to-label study

This method compares Ridge, RBF support-vector regression (SVR), and LightGBM
using the frozen `track1_core_v1` feature cache. Models predict recording-level
SBP and DBP in mmHg. The study tests which combinations of PPG, ECG, pulse
arrival time (PAT), demographics, and motion improve performance on one fixed
subject-separated development split.

Feature definitions and extraction limitations are documented in
[the core feature method](track1_core_v1.md). This study reuses those features;
it does not re-extract or tune waveform features.
The [reproduction guide](../REPRODUCIBILITY.md) covers external inputs, the
versioned subject split and using a newly extracted cache in a fresh checkout.

## Completed study: 6 October 2026

Run `20261006_101137_376986` completed all 385 candidates and 21 comparisons.
See the [report](../results/track1/feat2lab_study/20261006_101137_376986/report.md)
and [acceptance audit](../results/track1/feat2lab_study/20261006_101137_376986/acceptance.json).

| Model family | Best feature combination | Validation weighted MAE (mmHg) |
|---|---|---:|
| Ridge | PPG + ECG + PAT + demographics | 7.7824 |
| LightGBM | All feature groups | **6.8426** |
| RBF SVR | Demographics only | 7.4030 |

The selected LightGBM pair achieved SBP MAE **7.7061** and DBP MAE **5.5473**
on the 724 development-validation recordings. It uses seven leaves, minimum leaf
size 20, L2 regularization 10, column sampling 0.7 and learning rate 0.05. Final
refitting keeps **733 SBP / 587 DBP boosting rounds** and retains 1,559 of the
1,576 original columns after training-only constant filtering.

Demographics produced the largest additive improvement for all three model
families. Within LightGBM, PPG plus demographics scored 6.8967, versus 7.3368
for demographics alone: a 0.4401 mmHg reduction on this selection split. Adding
ECG and PAT beyond PPG plus demographics reduced weighted MAE by 0.0510 mmHg;
motion reduced it by another 0.0032 mmHg. These small differences do not establish
independent or statistically significant modality contributions. Ridge improved
only slightly over its demographic control, and SVR selected demographics alone.
The winner's residual plots show overprediction at lower BP and underprediction
at higher BP. Its aggregate MAE therefore does not describe accuracy equally
across the BP range; this pattern remains a limitation for subsequent studies.

The `results/track1/feat2lab_study/20261006_101137_376986/final_fit/final_submission.csv`
contains 401 predictions from the winning configuration refitted on all 900
training subjects. It has not been uploaded. The development scores above refer
to the earlier models fitted on 720 subjects, not the full-data refit.

At the user's request, the selected **PPG + demographics LightGBM** configuration
was also refitted on all 900 subjects, using 570 SBP / 617 DBP boosting rounds.
Its separate `results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_demo/final_fit/final_submission.csv`
and [report](../results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_demo/final_fit/report.md)
are saved alongside that comparison. The 6.8967 mmHg score remains its
development-selection score; it is not a measured test score for the refit.

The requested **PPG + ECG + PAT + demographics LightGBM** configuration
(development-validation weighted MAE 6.8457 mmHg) was likewise refitted on all
900 subjects with fixed 373 SBP / 595 DBP boosting rounds. Its
`results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/final_fit/final_submission.csv`
and [report](../results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/final_fit/report.md)
include verified test-ID order and saved-model reproduction. No further tuning
or submission upload was performed.

The run started with four workers and resumed with eight; scientific configuration
and completed trial payloads were preserved. An external termination was also
recovered through the same checkpoint mechanism. Execution history records these
changes. Pilot metrics agreed between one and four workers at absolute tolerance
1e-10; all 85 tests passed before final acceptance. The historical baseline files
and completed feature cache remain unchanged.

The subsequent [CNN–BiLSTM baseline validation](cnn_bilstm_validation_v1.md)
used this exact subject split, training a fresh model for 15 epochs. Its selected
epoch 13 achieved SBP MAE 8.1980, DBP MAE 6.3026, and weighted MAE 7.4399 mmHg;
the fixed final epoch scored 7.5228. The all-feature LightGBM is lower by 0.5973
mmHg on this development-selection split. The CNN uses supplied settings rather
than the classical study's hyperparameter search, and the input representations
differ. This comparison does not imply a general ranking of model families.

## Feature groups and controls

The feature registry supplies ordered numeric columns. Recording IDs, subject
IDs, round ordinals, cuff targets, and administrative fields are excluded.
Counts below describe selected registry columns before training-only filtering.

| ID | Inputs | Columns |
|---|---|---:|
| `ppg` | PPG morphology, spectrum, and quality | 1,424 |
| `ppg_ecg` | PPG + ECG | 1,433 |
| `ppg_ecg_pat` | PPG + ECG + PAT | 1,561 |
| `ppg_ecg_pat_demo` | PPG + ECG + PAT + demographics | 1,566 |
| `all` | PPG + ECG + PAT + demographics + motion | 1,576 |
| `demo` | Demographics only | 5 |
| `ppg_demo` | PPG + demographics | 1,429 |

The first five groups form an additive comparison. The two controls distinguish
improvements over demographic information and over the simpler PPG-plus-
demographics combination. Because each model/group comparison is independently
tuned, differences describe complete prediction pipelines, not causal feature
contributions or isolated feature importance.

## Development split and evaluation

Subject IDs are sorted, then permuted with NumPy's `default_rng(42)`. The first
180 subjects form validation; the remaining 720 form training. All recordings
from a subject stay in its assigned partition. On the current full feature
cache these partitions contain 724 validation and 2,896 training recordings.
The split manifest preserves the exact subject IDs and recording assignments.

All candidate hyperparameters and the overall winner are selected using this
same validation set. Consequently, reported validation error is a
**development-selection score**, potentially optimistic after the search. It is
not an untouched final test estimate, a cross-validation estimate, or a Kaggle
score. The official competition-test set contains 401 recordings from 100
separate subjects and has no locally available BP labels.

Metrics weight each recording equally:

- SBP MAE is the mean absolute SBP error in mmHg.
- DBP MAE is the mean absolute DBP error in mmHg.
- Weighted MAE is `0.6 * SBP_MAE + 0.4 * DBP_MAE`; lower is better.

Models fit separate SBP and DBP regressors using the same candidate
hyperparameters. A candidate's weighted validation MAE selects that pair. A
training-median reference predicts the development-training median of each
BP target for every validation record; it provides a simple target-only
reference independent of the engineered features.

Targets and outputs stay in mmHg. The CNN baseline's `bp_mean`/`bp_std`
conversion is not used. No output clipping, subject calibration, or test-label
adjustment is part of this method.

## Preprocessing without validation leakage

Every transform is fitted on the development-training partition only and then
applied unchanged to validation:

1. Remove all-missing columns and fully observed constant columns.
2. For Ridge and SVR, fill missing values with each retained training column's
   median, remove any columns that become constant after filling, and fit a
   standard scaler on the remaining training values.
3. LightGBM retains NaN values for its native missing-value handling. A column
   with one observed value plus missing entries is retained because its
   missingness may contain information.

No missingness indicators are added. Each persisted model records the original
ordered feature selection, retained columns, fitted preprocessing, estimators,
and relevant training metadata. Inference must use the exact expected feature
names and order; it must not learn replacement statistics from test records.

## Fixed hyperparameter search

Each of seven feature groups evaluates 7 Ridge, 24 SVR, and 24 LightGBM
candidates: **385 candidate trials and 21 model/group comparisons**. One trial
fits both BP targets. Validation weighted MAE selects each comparison's best
candidate and then the overall development winner.

| Model | Grid and fixed settings |
|---|---|
| Ridge | `alpha = [0.01, 0.1, 1, 10, 100, 1000, 10000]` |
| RBF SVR | `C = [1, 10, 100, 1000]`; `epsilon = [0.5, 2]` mmHg; `gamma_multiplier = [0.1, 0.3, 1]`; effective `gamma = gamma_multiplier / p`, where `p` is the final retained feature count |
| LightGBM | `num_leaves = [7, 15, 31]`; `min_child_samples = [20, 80]`; `reg_lambda = [0, 10]`; `colsample_bytree = [0.7, 1]`; learning rate 0.05; L1 objective; at most 3,000 boosting rounds; early-stopping patience 100 |

LightGBM records training and validation L1 histories and selected boosting
iteration separately for SBP and DBP. For final full-data refitting, the selected
iteration counts are retained; the competition-test set is not an early-stopping
set.

Comparisons can run in parallel, while each comparison processes its candidates
serially. Native numerical/model threads are restricted to one per worker to
avoid multiplying thread counts. The default worker count is the smaller of
four and the available CPU count. Runtime and progress are recorded; failed
trials must remain visible rather than silently disappearing from results.

## Running the study

The classical additions are captured in
[`requirements.bp-monitor.classical.lock.txt`](../../requirements.bp-monitor.classical.lock.txt).
Keep the earlier baseline environment lock as historical provenance.

From the repository root, with the project's `bp-monitor` environment active:

```bash
python scripts/run_track1_classical.py study \
  --config configs/methods/feat2lab_study/track1_core_v1.yaml \
  --pilot
```

The pilot evaluates the first candidate of each model on `demo` and `ppg`
using the full fixed development split: six trials. It validates the workflow
and does not perform a full-data winner refit or establish the full study
winner.

Run the complete study:

```bash
python scripts/run_track1_classical.py study \
  --config configs/methods/feat2lab_study/track1_core_v1.yaml
```

Resume an existing execution after interruption:

```bash
python scripts/run_track1_classical.py study \
  --config configs/methods/feat2lab_study/track1_core_v1.yaml \
  --resume RUN_ID
```

For a pilot resume, also pass `--pilot`; `--resume` accepts a study ID, not a filesystem path.

Use `--workers N` to change concurrency and `--no-progress` to suppress progress
bars. Resume validates the saved configuration, source/environment provenance,
feature-cache identity, and split; changing scientific settings requires a new
study execution.

Standalone prediction loads a persisted fitted model and compatible feature
cache:

```bash
python scripts/run_track1_classical.py predict \
  --model /absolute/path/to/model.joblib \
  --feature-cache /absolute/path/to/feature-cache \
  --output /absolute/path/to/final_submission.csv
```

Prediction does not refit preprocessing or estimators. Competition predictions
must preserve the official sample-submission ID order and column names
`ID,Predicted_SBP,Predicted_DBP`.

To refit another completed model/feature comparison with its selected parameters,
use the versioned helper and a new output directory:

```bash
python scripts/refit_track1_classical.py \
  --study-dir results/track1/feat2lab_study/STUDY_ID \
  --model lgbm --feature-set ppg_demo \
  --output-dir results/track1/feat2lab_lgbm/STUDY_ID/ppg_demo/refit_reproduced
```

Use `--feature-set ppg_ecg_pat_demo` with its own output directory for the second
additional refit. The helper fits preprocessing and regressors on all 900 training
subjects, holds the selected target-specific boosting counts fixed, and verifies
the 401-row submission and saved-model round trip. `--feature-cache` and
`--sample-submission` allow relocating the same verified inputs; `--resume`
requires compatible provenance. Historical development and final-fit artifacts
remain in their original directories.

## Results, reports, and final refit

New study executions use the repository's method-specific output convention:

```text
results/track1/feat2lab_study/<run_id>/
results/track1/feat2lab_<model>/<run_id>/<feature_group>/
reports/track1/feat2lab_study/<run_id>/
```

The study and per-model results directories hold the resolved configuration, split manifest,
provenance/environment, execution log, candidate metrics, selected models,
development predictions, and final refit artifacts. The report directory
contains:

- `report.md` and `summary.json`, including evaluation scope and refit status.
- `all_trials.csv`, retaining every candidate result and failure.
- `comparison.csv`, one selected candidate per model/group comparison.
- `weighted_mae_heatmap.png` for the selected validation errors.
- `additive_deltas.csv` and `.png`; positive deltas indicate improvement.
- `control_comparisons.csv` for demographics-only and PPG-plus-demographics
  comparisons.
- `train_validation_gap.png` comparing development training and validation
  error.
- `winner_validation_predictions.csv` and `.png`, with SBP/DBP predictions and
  residual diagnostics for the selected development model.

After the full study selects the winner, that configuration is refitted on all
900 labeled subjects / 3,620 training recordings. Preprocessing is fitted again
on the full labeled training set. Hyperparameters are not retuned. This final
model differs from the development model: the earlier validation score belongs
to the development model, while the final model produces the competition-test
submission. There is no locally measured competition-test MAE.

Persisted-model reload checks must reproduce predictions from the fitted model.
The final CSV must contain all 401 test IDs exactly once in official order, with
finite SBP and DBP predictions. Submission upload is a separate action.

This maintained document defines the method and workflow. Generated reports
record the actual outcomes of individual executions; no outcome is implied by
this document alone.
