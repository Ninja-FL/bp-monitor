# Track 1 aggregate results

These curated reports preserve completed experimental evidence in Git. Source
run artifacts remain unchanged in the ignored `results/` and `reports/` trees.
Each export's `manifest.json` records its origin, source hashes and exported-file
checksums. Report wording and paths were made portable; copied tables and figures
retain their original bytes. Numerical validation scores are development-selection
results, not independent test estimates or Kaggle scores.

| Report | Scope |
|---|---|
| [Core feature quality](feature_extraction/20261005_224057_169632/report.md) | All 3,620 training / 401 test records, 1,576 features, missingness and channel coverage |
| [Classical model study](feat2lab_study/20261006_101137_376986/report.md) | All 385 candidates and 21 selected model/feature combinations |
| [CNN–BiLSTM validation](cnn_bilstm/20261006_114047_904409_holdout_seed42/report.md) | Same 720/180-subject split, 15 epochs, aggregate comparison and learning curves |
| [PPG + demographics refit](feat2lab_lgbm/20261006_101137_376986/ppg_demo/final_fit/report.md) | Selected LightGBM refitted on all 900 subjects; submission metadata |
| [PPG + ECG + PAT + demographics refit](feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/final_fit/report.md) | Selected LightGBM without motion, refitted on all 900 subjects; submission metadata |

Raw data, feature rows, per-record reference labels/predictions, submission CSVs,
model binaries, detailed logs, annotated waveforms and prediction scatterplots
are excluded. Local artifact locations are shown as code paths, not broken links
to files that GitHub does not contain.

[Reproduction guide](../../REPRODUCIBILITY.md) ·
[Repository layout](../../REPOSITORY_STRUCTURE.md) ·
[Frozen input and split manifests](../../../reproducibility/track1/README.md).
