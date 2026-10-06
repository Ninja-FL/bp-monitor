# PPG + demographics: full-training LightGBM refit

Origin study: `20261006_101137_376986`; selected trial: `lgbm__ppg_demo__001_114a2f4362`.

Preprocessing and the two regressors were refitted on **900 subjects / 3,620
recordings**. The fixed development-selected parameters were retained and no
additional tuning or evaluation set was used. The resulting submission contains
**401 finite SBP/DBP pairs**, in exact official sample-submission order. Reloading
the saved model reproduced a byte-identical CSV.

| Quantity | Value |
|---|---:|
| Input / retained features | 1429 / 1413 |
| SBP / DBP boosting rounds | 570 / 617 |
| Development SBP MAE (mmHg) | 7.8091 |
| Development DBP MAE (mmHg) | 5.5282 |
| Development weighted MAE (mmHg) | 6.8967 |
| Refit wall time (seconds) | 15.70 |

The errors above belong to the earlier development model fitted on 720 subjects.
They are selection results, not test scores for this full-training refit.

The fixed model uses L1 loss, learning rate 0.05,
7 leaves, minimum leaf count 20,
L2 regularization 0, and column sampling 0.7.
Missing values retain LightGBM's native handling. The original 3,000-round
search ceiling is replaced with the target-specific fixed counts above, and
early stopping is disabled for the full-training fit. Complete parameters and
preprocessing counts are preserved in [summary.json](summary.json).

The local CSV is
`results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_demo/final_fit/final_submission.csv`.
Its SHA-256 is `9ae05b5daf123120ac92aa865f80efbf74f52f3476867b993b054d4626228222`.
Models and submissions remain local; no upload or locally measured test MAE is recorded.

To reproduce this refit into a new output directory after running the parent study:

```bash
python scripts/refit_track1_classical.py \
  --study-dir results/track1/feat2lab_study/20261006_101137_376986 \
  --model lgbm --feature-set ppg_demo \
  --output-dir results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_demo/refit_reproduced
```

[Source and export hashes](manifest.json) ·
[Parent study](../../../../feat2lab_study/20261006_101137_376986/report.md) ·
[Reproduction guide](../../../../../../REPRODUCIBILITY.md).
