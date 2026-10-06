# CNN–BiLSTM baseline on the shared development split

This experiment evaluates the supplied CNN–BiLSTM architecture on the same
subject-separated development split as the classical feature-to-label study.
It trains a fresh model: the historical baseline fitted on all 900 subjects
cannot provide held-out predictions for this validation partition.

Run ID: `20261006_114047_904409_holdout_seed42`.

## Completed validation result

Training completed all 15 epochs in 353.0 seconds on the RTX 4090. The selected
checkpoint is epoch 13. Reloading it reproduced all 724 saved validation
predictions exactly. See the [aggregate report](../results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/report.md)
and [acceptance audit](../results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/acceptance.json).
The individual predictions remain local at
`results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/best_val_predictions.csv`.

| Model / checkpoint | Validation SBP MAE | Validation DBP MAE | Validation weighted MAE |
|---|---:|---:|---:|
| CNN–BiLSTM, selected epoch 13 | 8.1980 | 6.3026 | 7.4399 |
| CNN–BiLSTM, fixed final epoch 15 | 8.2845 | 6.3801 | 7.5228 |
| LightGBM, all engineered features | 7.7061 | 5.5473 | 6.8426 |
| LightGBM, PPG + ECG + PAT + demographics | 7.7113 | 5.5474 | 6.8457 |

All errors are in mmHg on the same 724 validation recordings. The selected CNN
is 0.5973 mmHg higher in weighted MAE than the all-feature LightGBM and 0.5941
higher than the configuration excluding motion. These are comparisons of the
tested configurations and development-selection budgets, as detailed below.

## Protocol

The frozen [split manifest](../../reproducibility/track1/subject_holdout_80_20_seed42.json)
assigns 720 subjects / 2,896 recordings to development training and 180 subjects /
724 recordings to validation. Sorted subject IDs are permuted with NumPy seed 42;
the first 180 subjects are held out. The baseline's generated assignments were
verified against this manifest, including exact recording order. Preflight checks
also verified all 1,000 original MAT file hashes against the frozen feature-cache
input manifest and passed the 15 existing baseline tests.

The supplied architecture and loader are unchanged. Inputs are 16 raw PPG
channels plus ECG, sampled at 500 Hz, and four demographics: age, sex, height,
and weight. The model applies per-record/channel instance normalization, a
convolutional downsampling stem, a two-layer bidirectional LSTM, and a head
combining waveform and demographic representations. It has 951,724 parameters.

Training uses the original 15-epoch budget, batch size 16, Adam learning rate
0.001, and equal-target Smooth L1 loss on predictions in mmHg. The seed is 42.
Four data-loading workers improve loading throughput without changing inputs.
Target output buffers are recomputed using only the 2,896 development-training
targets; their order is `[DBP, SBP]`:

- Mean: `[75.80991022099448, 115.96944060773481]` mmHg.
- Population standard deviation: `[9.20148554200815, 14.654575274727698]` mmHg.

Validation runs after each epoch with dropout disabled and batch normalization
in evaluation mode. Selection minimizes record-weighted MAE,
`0.6 * SBP_MAE + 0.4 * DBP_MAE`. The report distinguishes the best selected epoch
from the fixed final epoch 15. No additional hyperparameter search is performed.

## Reproduce

Obtain the official code/data and verify their checksums as described in the
[reproduction guide](../REPRODUCIBILITY.md). Use the `bp-monitor` environment
and a new output directory:

```bash
python scripts/run_track1_baseline.py \
  --device cuda --epochs 15 --batch-size 16 --lr 0.001 \
  --seed 42 --num-workers 4 --val-fraction 0.2 --skip-predict \
  --run-dir results/track1/cnn_bilstm/NEW_RUN_ID
```

The recorded execution also used `--no-progress --log-every 50`, retaining batch
and epoch CSVs and text progress logs. The runner refuses existing output
directories. Model, optimizer, environment, source snapshots, target statistics,
subject assignments, and the selected validation predictions accompany the run.
The versioned evaluation helper independently checks saved predictions, reloads
the selected checkpoint for inference, and writes its audit to a separate output
directory. It does not train another model or modify the completed run:

```bash
python scripts/evaluate_track1_baseline.py \
  --run-dir results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42 \
  --output-dir results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42_verification \
  --device cuda
```

Use `--data-root`, `--split-manifest` and `--feature-cache` when those verified
inputs live elsewhere. The original execution's local `evaluate_validation.py`
remains preserved as historical provenance.

## Interpretation

This is a comparison of the supplied baseline settings with tuned classical
pipelines on a shared development split. Selecting the CNN epoch and classical
hyperparameters on this validation set makes their scores development-selection
results. The tuning budgets and inputs differ: engineered models explicitly
include BMI and PAT, and the all-feature configuration also includes motion.
The comparison does not establish a general ranking of deep learning versus
conventional machine learning.

The baseline's reported training metrics accumulate predictions during updates
with dropout active. They are not a fixed-model training-set evaluation and
should not be used to compare training-validation gaps with classical models.
Official test labels remain unavailable; this experiment generates validation
predictions and does not refit on all 900 subjects or generate a test submission.
The original full-training baseline artifacts remain in their existing directory.
