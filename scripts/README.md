# Project terminal scripts

Use the `bp-monitor` Conda environment and run the commands below from the project
root. [Repository organization](../docs/REPOSITORY_STRUCTURE.md) separates reusable
feature caches, execution results and reports across methods.

For a fresh checkout, start with the [reproduction guide](../docs/REPRODUCIBILITY.md)
to obtain the official external files and choose the environment lock. Verify the
download before extracting features or training:

```bash
python scripts/verify_track1_inputs.py
```

The versioned [aggregate result index](../docs/results/track1/README.md) contains
portable reports and tables. Generated data, models and individual predictions
remain local; their code-formatted paths below are relative to the checkout root.

## Track 1 core feature extraction

The extractor produces one feature row per one-minute recording using all 16 PPG
channels, ECG/PAT, demographics and motion summaries. It does not train a regressor
or write BP predictions. Its method and missing-value conventions are described in
[track1_core_v1](../docs/methods/track1_core_v1.md).

The full extraction has completed: **3,620 training rows, 401 test rows and 1,576
features**, in 286.20 seconds with four CPU workers. Open the
[quality report](../docs/results/track1/feature_extraction/20261005_224057_169632/report.md).
[Acceptance checks](../docs/results/track1/feature_extraction/20261005_224057_169632/acceptance.json)
include all training-label averages, test ID ordering and 49 passing tests.
For the same code and data, add `--resume` when repeating the full command below.

Start with a bounded training-only pilot to inspect signal processing and landmarks:

```bash
conda activate bp-monitor
python scripts/extract_track1_features.py \
    --config configs/features/track1_core_v1.yaml \
    --train-only \
    --limit-train-subjects 16 \
    --workers 1
```

After reviewing the pilot and freezing the feature configuration, extract the full
release:

```bash
python scripts/extract_track1_features.py \
    --config configs/features/track1_core_v1.yaml \
    --workers 4
```

`--data-root` selects another copy of the same dataset. `--no-progress` disables
terminal progress bars while retaining logs. The default worker count is the
smaller of the configured count (4) and available CPUs. Add `--resume` to reuse
verified checkpoints or a completed cache for the exact same config/source/input
fingerprint; an existing artifact without that flag is refused. Repeating a pilot
resume command must include the same `--train-only` and subject limit. Use `--help`
for the complete interface. No editable package installation is necessary.

The verified environment already contains the extraction dependencies: NumPy,
SciPy, PyYAML, tqdm and Matplotlib. No additional package is needed. PyTorch and
Lightning remain dependencies of the baseline, not the feature extractor.

The CLI prints the new result and report directories. Shared feature tables are
stored under `data/processed/track1/features/track1_core_v1/<fingerprint>/`; execution
logs/provenance live under `results/track1/feature_extraction/<run_id>/`, with quality
reports under the matching `reports/track1/feature_extraction/<run_id>/`. Pilot and
full-release caches have different input fingerprints. BP labels are stored apart
from feature columns; missing features are retained without imputation.

## Track 1 classical model study

The [classical study](../docs/methods/track1_classical_v1.md) compares seven feature
combinations with Ridge, LightGBM and RBF-SVR: 385 candidate model pairs and 21
selected comparisons. All candidates share a frozen 720/180-subject development
split (2,896/724 recordings). Validation scores select models; they are not
untouched test estimates.

```bash
python scripts/run_track1_classical.py study --pilot
python scripts/run_track1_classical.py study
```

The pilot runs six candidates on the full development split. The full command
also refits the winner on all 900 training subjects and writes 401 test predictions,
without uploading them. Both commands use
`configs/methods/feat2lab_study/track1_core_v1.yaml` by default. Override `--config`
for a separately identified study. `--workers` controls comparison concurrency;
`--no-progress` hides progress bars while retaining logs.

Resume with `--resume STUDY_ID`, adding `--pilot` for a pilot. Compatible completed
trials and final refits are verified and reused. Active study locks prevent
concurrent resumes. Scientific configuration, source, input or environment changes
require a new study; changing worker count does not.

```bash
python scripts/run_track1_classical.py predict \
  --model results/track1/feat2lab_study/STUDY_ID/final_fit/model.joblib \
  --feature-cache data/processed/track1/features/track1_core_v1/843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e \
  --output regenerated_submission.csv
```

The `bp-monitor` environment now includes scikit-learn, LightGBM, joblib and
threadpoolctl, recorded in `requirements.bp-monitor.classical.lock.txt`. The
package exposes these as the `classical` optional dependency group. Existing NumPy
and SciPy versions and the historical baseline lock remain unchanged. The study
does not require PyTorch or Lightning. No editable install is needed for the CLI.

Study outputs use `results/track1/feat2lab_study/STUDY_ID/`; model artifacts use
`results/track1/feat2lab_MODEL/STUDY_ID/FEATURE_SET/`. Reports and figures use the
matching study directory under `reports/track1/`.

## Refit a selected classical comparison

The study automatically refits its overall winner. To refit another completed
comparison without retuning, use a new destination:

```bash
python scripts/refit_track1_classical.py \
  --study-dir results/track1/feat2lab_study/20261006_101137_376986 \
  --model lgbm --feature-set ppg_demo \
  --output-dir results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_demo/refit_reproduced
```

For the other requested LightGBM refit, use `--feature-set ppg_ecg_pat_demo`
and its own destination. The helper reuses the selected parameters and fixed
boosting rounds, refits on all 3,620 labeled recordings and checks its saved-model
prediction round trip. Pass `--resume` only for compatible interrupted outputs;
use `--feature-cache` or `--sample-submission` for relocated copies of the inputs.

## Matched FusionNet training and verification

Run these commands from the repository root in the `bp-monitor` environment. The training launcher defaults to `configs/methods/report_matched_training_v2.json` and looks for the dataset under `data/` in the current checkout. The verifier resolves this dataset path from its working directory.

```bash
python scripts/run_track1_matched_fusion.py --output results/track1/matched_run --device cuda:0
python scripts/verify_track1_matched_fusion.py --run results/track1/matched_run --output results/track1/matched_verification --device cuda
```

Use fresh output directories for new runs. To resume an interrupted v1 run, pass its existing training directory and `--config configs/methods/report_matched_training_v1.json`. The 23 October 2026 training manifest pins that configuration by SHA-256.

## Track 1 baseline runner

Run the downloaded CNN–BiLSTM with batch progress bars, persistent training records,
checkpoints and a checked submission CSV. The original `Baseline.py` and
`Data_Loader.py` remain unchanged.

## Environment

```bash
conda activate bp-monitor
```

The verified environment already includes `tqdm==4.70.1`, PyTorch, NumPy, SciPy,
PyTorch Lightning and Matplotlib. No additional installation is needed. If setting
up a different environment, install missing progress/plotting dependencies with:

```bash
python -m pip install tqdm matplotlib
```

The baseline also requires `numpy scipy torch pytorch-lightning`; install the
appropriate GPU-enabled PyTorch build for the machine. Lightning remains required
by the supplied loader's imports even though this runner uses plain PyTorch.

## Run with the supplied baseline settings

From the project root:

```bash
python scripts/run_track1_baseline.py --device cuda
```

Defaults are **15 epochs, batch size 16, Adam with learning rate 0.001, equal-weight
Smooth L1 loss, and seed 42**. All labelled training subjects are used; the supplied
target-scaling constants are retained. The model uses 16 PPG channels, ECG and four
demographic features. The added seed and runtime bookkeeping do not make this an
exact reproduction of an organiser result: no organiser seed or test score is known.

The progress bar shows the current epoch, batches completed, elapsed time, ETA,
running loss and weighted MAE. The console and `run.log` also show separate SBP/DBP
MAEs periodically. These **training metrics accumulate predictions made during
updates, with dropout active**; they are not held-out scores or fixed-model training
set evaluations. The training loss remains the supplied equal-weight objective;
the reported weighted MAE is `0.6 * SBP_MAE + 0.4 * DBP_MAE` in mmHg.

After training, the last checkpoint generates `final_submission.csv`. Its IDs and
order must exactly match the sample submission, and BP values are rounded to one
decimal place as in the official baseline. Hidden test labels are unavailable, so
the runner does not report test error or upload a submission.

For a named run and parallel data loading:

```bash
python scripts/run_track1_baseline.py \
    --device cuda \
    --epochs 15 \
    --batch-size 16 \
    --lr 0.001 \
    --num-workers 4 \
    --run-dir runs/baseline_full_01
```

`--num-workers` defaults to 0, matching the supplied loop. The official loader
caches only its most recently accessed subject; shuffled training rereads MAT
files, so more workers may help when loading limits throughput. Worker processes
use the `spawn` start method. A final singleton training batch is merged into the
preceding batch because demographic batch normalization needs at least two
examples. All records are retained; that last batch can contain `batch_size + 1`.

## Optional local validation

To monitor predictions on unseen participants, hold out a fraction of the official
training subjects:

```bash
python scripts/run_track1_baseline.py \
    --device cuda \
    --val-fraction 0.2 \
    --skip-predict \
    --run-dir runs/baseline_validation_01
```

This is an **adapted baseline**. The seeded split keeps every recording from a
subject together. Target means and population standard deviations are recomputed
using only the fitting subjects. Validation runs after each epoch with dropout
disabled. `best.pt` is selected by validation weighted MAE; `last.pt` always stores
the most recently completed epoch.

Omit `--skip-predict` to generate test predictions from `best.pt` after validation.
That model has only seen the fitting portion of training subjects; the runner does
not automatically refit on all subjects. A full-data final fit should be a separate
run with its chosen epoch budget. One internal split is not a frozen cross-validation
protocol or an estimate of the private leaderboard score.

The shared-split validation run is complete: selected epoch 13 scored **7.4399
mmHg** weighted MAE on 724 validation recordings; epoch 15 scored 7.5228. Its
[report](../docs/results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/report.md)
includes comparisons with the classical study and independently verified
checkpoint predictions. See the [method and reproduction command](../docs/methods/cnn_bilstm_validation_v1.md).
New baseline executions can use `--run-dir results/track1/cnn_bilstm/NEW_RUN_ID`;
the historical `runs/` directory remains unchanged.

The reusable checkpoint verifier writes a separate audit without modifying the
run or retraining:

```bash
python scripts/evaluate_track1_baseline.py \
  --run-dir results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42 \
  --output-dir results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42_verification \
  --device cuda
```

It checks the frozen split, input/source identity, train-only target statistics,
saved metrics and checkpoint predictions. `--data-root`, `--split-manifest` and
`--feature-cache` accept relocated verified inputs. Run `--help` for each helper's
full options.

## Output records

Each run defaults to a new London-time-stamped directory under `runs/`. An existing
`--run-dir` is refused to prevent overwriting previous results. The default output
directory is ignored by Git; validation predictions contain individual reference BP
values and should stay with the research data.

| File | Contents |
|---|---|
| `run.log` | Start settings, periodic progress, epoch summaries and errors |
| `config.json` | Arguments, seed, split counts, target order/scales, model parameter count, Git commit and source hashes |
| `environment.json` | Python, installed package versions, platform, GPU and CUDA/cuDNN versions |
| `splits.json` | Exact fitting, validation and test subject assignments |
| `data_manifest.csv` | Input filenames, sizes and modification times; this is an inventory, not a content checksum |
| `source/` | Copies of the runner, supplied model and loader used for this run |
| `batches.csv` | Every training/validation batch's loss, running record-weighted metrics and elapsed time |
| `epochs.csv` | Epoch training/validation metrics, learning rate, epoch duration and peak allocated GPU memory |
| `last.pt` | Last completed epoch's model, optimizer, configuration and metrics |
| `best.pt` | Best validation checkpoint, only when validation is enabled |
| `best_val_predictions.csv` | Unrounded predictions and reference BP for the best validation epoch |
| `learning_curves.png` | Loss and weighted-MAE curves after training completes |
| `final_submission.csv` | Test predictions, unless `--skip-predict` is set |
| `summary.json` | Running/completed/failed/interrupted status, last completed epoch, best validation result and duration |

Batch/epoch CSVs are flushed as training progresses. Checkpoints are replaced
atomically after each completed epoch. On a Python error or Ctrl+C, logs and the
last completed checkpoint remain and `summary.json` records the interruption.
A forced process kill or power loss can leave the status as `running`. Automatic
resumption is not implemented; checkpoints preserve model and optimizer state but
not the full random/data-loader state required for exact continuation.

For terminal sessions that cannot display progress bars, use `--no-progress`;
text/CSV logging continues. Adjust `--log-every` to change the console/file reporting
interval, without changing batch CSV recording. `--device cuda` fails clearly if
the GPU is unavailable; the default `--device auto` can fall back to CPU.

```bash
python scripts/run_track1_baseline.py --help
python -m unittest discover -s tests -v
```
