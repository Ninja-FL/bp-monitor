# Updated validation performance

All errors are mmHg. Three-seed component ensembles; fixed equal-weight hybrid.

| Method | SBP MAE | DBP MAE | WMAE | 95% CI |
|---|---:|---:|---:|---|
| CNN–BiLSTM (supplied baseline reproduction) | 8.080 | 6.128 | 7.300 | [6.557, 8.097] |
| LightGBM (core + ECG shape + aux.) | 7.336 | 5.377 | 6.552 | [5.904, 7.237] |
| FusionNet (mean beat embeddings) | 7.712 | 5.316 | 6.754 | [6.117, 7.424] |
| Hybrid (50% LightGBM + 50% FusionNet) | 7.307 | 5.227 | 6.475 | [5.852, 7.132] |
| Hybrid + stretch k=1.3 | 7.483 | 5.304 | 6.611 | [5.985, 7.256] |
| Hybrid + stretch k=1.7 | 8.370 | 5.673 | 7.291 | [6.583, 8.012] |

No new test scores are available. The organisers' separately reported baseline score is unchanged.

## Paired validation differences

Negative values favour the first method. Same 10,000 subject-bootstrap samples.

| Comparison | Delta WMAE | 95% CI |
|---|---:|---|
| FusionNet (mean beat embeddings) minus LightGBM (core + ECG shape + aux.) | +0.201 | [-0.210, +0.604] |
| FusionNet (mean beat embeddings) minus CNN–BiLSTM (supplied baseline reproduction) | -0.546 | [-1.086, -0.032] |
| Hybrid (50% LightGBM + 50% FusionNet) minus LightGBM (core + ECG shape + aux.) | -0.077 | [-0.288, +0.132] |
| Hybrid (50% LightGBM + 50% FusionNet) minus FusionNet (mean beat embeddings) | -0.279 | [-0.481, -0.072] |
| Hybrid (50% LightGBM + 50% FusionNet) minus CNN–BiLSTM (supplied baseline reproduction) | -0.825 | [-1.286, -0.390] |
| Hybrid + stretch k=1.3 minus Hybrid (50% LightGBM + 50% FusionNet) | +0.136 | [-0.114, +0.382] |
| Hybrid + stretch k=1.7 minus Hybrid (50% LightGBM + 50% FusionNet) | +0.816 | [+0.306, +1.350] |
| Hybrid + stretch k=1.7 minus Hybrid + stretch k=1.3 | +0.680 | [+0.383, +0.989] |

Intervals are conditional development-cohort intervals; model selection and repeated examination of validation data are not accounted for.
