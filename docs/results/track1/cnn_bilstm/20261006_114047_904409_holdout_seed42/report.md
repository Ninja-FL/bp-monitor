# CNN + BiLSTM: fixed development split

Run `20261006_114047_904409_holdout_seed42` trains a fresh supplied CNN + BiLSTM on **720 subjects / 2,896 recordings** and evaluates **180 held-out subjects / 724 recordings**. The seed-42 split is identical to the classical study, including recording IDs and target definitions. The previous model trained on all 900 subjects is preserved and does not supply these validation predictions.

The best checkpoint is **epoch 13**, with validation SBP MAE **8.1980 mmHg**, DBP MAE **6.3026 mmHg**, and weighted MAE **7.4399 mmHg**. The final epoch-15 weighted MAE is **7.5228 mmHg**. Selection uses 0.6 × SBP MAE + 0.4 × DBP MAE, averaged over recordings.

## Comparison on the shared development validation split

| Model | Inputs | Epoch / selected trial | SBP MAE | DBP MAE | Weighted MAE |
|---|---|---|---:|---:|---:|
| CNN + BiLSTM (selected epoch) | raw_ppg_ecg_demo | 13 | 8.1980 | 6.3026 | 7.4399 |
| CNN + BiLSTM (final epoch) | raw_ppg_ecg_demo | 15 | 8.2845 | 6.3801 | 7.5228 |
| LightGBM | all | lgbm__all__002_c13443cc15 | 7.7061 | 5.5473 | 6.8426 |
| LightGBM | ppg_ecg_pat_demo | lgbm__ppg_ecg_pat_demo__002_c13443cc15 | 7.7113 | 5.5474 | 6.8457 |
| LightGBM | ppg_demo | lgbm__ppg_demo__001_114a2f4362 | 7.8091 | 5.5282 | 6.8967 |
| Ridge (best feature set) | ppg_ecg_pat_demo | ridge__ppg_ecg_pat_demo__006_cebac33235 | 9.0044 | 5.9493 | 7.7824 |
| RBF-SVR (best feature set) | demo | svr__demo__012_e8492f98d1 | 8.0848 | 6.3803 | 7.4030 |

These are development-selection results: the validation subjects select the CNN checkpoint and the classical hyperparameters/feature sets. The CNN uses one supplied configuration with 15 epochs; the classical study searches 385 candidate pairs across seven feature sets. This comparison does not establish a general ranking of deep learning versus conventional ML or provide an independent test estimate.

The CNN receives 16 raw PPG channels, ECG, and age/sex/height/weight, with no explicit PAT, BMI, or motion features. LightGBM `ppg_ecg_pat_demo` is the closer modality comparison; its engineered representation also includes PAT and BMI. LightGBM `all` additionally includes motion. Ridge and SVR rows select their best feature set on this same holdout.

## Training and leakage controls

- Supplied CNN stem + two-layer bidirectional LSTM, 951,724 parameters; batch size 16, Adam learning rate 0.001, 15 epochs, seed 42, default dropout 0.2.
- Smooth L1 training loss receives predictions and targets in mmHg with equal target weights; checkpoint selection uses the weighted MAE above.
- Output-coordinate order is `[DBP, SBP]`; train-only mean is `[75.80991022099448, 115.96944060773481]` and population standard deviation is `[9.20148554200815, 14.654575274727698]`. Full-dataset target constants are replaced using only the 720 training subjects.
- Per-record InstanceNorm and training-fitted BatchNorm retain the supplied architecture. Validation uses evaluation mode and no gradients. No personal cuff calibration is activated.
- The supplied loader retains its pad/truncate behavior and demographic encoding. This run does not alter extraction or train a feature-based model.
- Epoch training metrics accumulate during optimization with dropout active. They are not the evaluation-mode fitted-model training metrics used in the classical report, so their training/validation gaps are not directly comparable.

![Learning curves](learning_curves.png)


## Verification and artifacts

The saved checkpoint was reloaded and all 724 validation predictions recomputed on `cuda`. Maximum absolute difference from the saved prediction CSV: **0 mmHg** (tolerance 2e-05); metric tolerance: 1e-06 mmHg. IDs, cuff targets, training-only output buffers, selected/final checkpoints, source hashes, and historical completed-baseline hashes passed verification. Full-precision metrics are saved separately.

[Validated metrics](validation_metrics.json) · [Epoch metrics](epochs.csv) ·
[Acceptance checks](acceptance.json) · [Comparison CSV](comparison.csv) ·
[Training configuration](training_config.json) ·
[Classical study](../../feat2lab_study/20261006_101137_376986/report.md).

Checkpoints, per-record validation labels/predictions, and residual scatterplots
remain local under `results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/`
and its matching generated report directory. The original execution artifacts
are unchanged. The [export manifest](manifest.json) records their provenance.

Training wall time: 353.0 seconds. This run uses `--skip-predict`: it produces no new competition-test submission and reports no competition-test score.

To train another run with these settings, use a new output directory:

```bash
python scripts/run_track1_baseline.py \
  --val-fraction 0.2 --seed 42 --epochs 15 --batch-size 16 --lr 0.001 \
  --num-workers 4 --device cuda --skip-predict \
  --run-dir results/track1/cnn_bilstm/NEW_RUN_ID
```

Independently verify a completed run into a separate directory:

```bash
python scripts/evaluate_track1_baseline.py \
  --run-dir results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42 \
  --output-dir results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42_verification \
  --device cuda
```

The [reproduction guide](../../../../REPRODUCIBILITY.md) explains external inputs
and the frozen split. See the [method](../../../../methods/cnn_bilstm_validation_v1.md)
for limits of the comparison. No competition-test score is reported.
