# PPG + ECG + PAT + demographics: full-training LightGBM refit

Origin study: `20261006_101137_376986`; selected trial: `lgbm__ppg_ecg_pat_demo__002_c13443cc15`.

Preprocessing and the two regressors were refitted on **900 subjects / 3,620
recordings**. The fixed development-selected parameters were retained and no
additional tuning or evaluation set was used. The resulting submission contains
**401 finite SBP/DBP pairs**, in exact official sample-submission order. Reloading
the saved model reproduced a byte-identical CSV.

| Quantity | Value |
|---|---:|
| Input / retained features | 1566 / 1549 |
| SBP / DBP boosting rounds | 373 / 595 |
| Development SBP MAE (mmHg) | 7.7113 |
| Development DBP MAE (mmHg) | 5.5474 |
| Development weighted MAE (mmHg) | 6.8457 |
| Refit wall time (seconds) | 17.20 |

The errors above belong to the earlier development model fitted on 720 subjects.
They are selection results, not test scores for this full-training refit.

The fixed model uses L1 loss, learning rate 0.05,
7 leaves, minimum leaf count 20,
L2 regularization 10, and column sampling 0.7.
Missing values retain LightGBM's native handling. The original 3,000-round
search ceiling is replaced with the target-specific fixed counts above, and
early stopping is disabled for the full-training fit. Complete parameters and
preprocessing counts are preserved in [summary.json](summary.json).

The local CSV is
`results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/final_fit/final_submission.csv`.
Its SHA-256 is `df8b77038a2e56ad096b60f005a2f92bd33fdfbcb0e20e78b54bcb08074b10fa`.
Models and submissions remain local; no upload or locally measured test MAE is recorded.

To reproduce this refit into a new output directory after running the parent study:

```bash
python scripts/refit_track1_classical.py \
  --study-dir results/track1/feat2lab_study/20261006_101137_376986 \
  --model lgbm --feature-set ppg_ecg_pat_demo \
  --output-dir results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/refit_reproduced
```

[Source and export hashes](manifest.json) ·
[Parent study](../../../../feat2lab_study/20261006_101137_376986/report.md) ·
[Reproduction guide](../../../../../../REPRODUCIBILITY.md).
