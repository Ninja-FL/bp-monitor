# Report notes: final models fitted on all 900 labelled subjects

This final-inference revision keeps the completed **720-training/180-validation analysis unchanged** and creates a separate final-test pipeline fitted on **900 subjects / 3,620 recordings**. It does not replace the validation predictions, bootstrap intervals, classical ablations, or DNN comparisons.

These notes supplement the earlier [record-independent correction guide](../record_independent_20261031/report_update_notes.md). If those report changes have not yet been applied, apply them first: the validation values retained here are the corrected per-recording values, not the historical subject-averaged or round-corrected results.

The final pipeline uses C09 LightGBM seeds 0/1/2 and the first three registered full-data Mean Beats seeds 1000/1001/1002. The neural fits use 11 fixed epochs (the median of development best epochs 11/23/9), preserving the first 11 epochs of the 32-epoch learning-rate schedule. The hybrid retains fixed 50/50 weights; every recording is processed independently. Optional one-sided stretching acts on the raw blend, with full-training medians **115/74.5 mmHg**, rather than the development medians **115/75**.

Do not evaluate these final models on the former 180 validation subjects and call that held-out validation: those subjects now belong to the fitting population. The existing hybrid result **6.475 [5.852, 7.132] mmHg** remains a measurement of the separately fitted 720-subject development pipeline. No validation score or CI is assigned to the full-900 refits.

## Compact report changes

- **Experimental setup:** distinguish development evaluation from final inference using the replacement paragraph below. Remove the earlier statement that final test inference reuses the 720-subject models.
- **Methods:** retain the pointwise blend/stretch equation. State medians as 115/75 for development validation and 115/74.5 for final test inference. Neither pipeline uses subject averaging or post-hoc round correction; recording round remains an input feature.
- **Table 4, `tab:hybrid_postprocessing`:** keep all development validation values and CIs. Its five revised public-test entries remain unavailable until these final CSVs receive their own scores. Add a footnote distinguishing the development models from final full-900 fits. **DNN Table 3 and classical ablation tables are unchanged.**
- **Abstract/results/discussion/conclusion:** identify 6.475 and its comparisons as development-validation evidence. Do not describe it as a validation measurement of the full-900 models or imply that fitting more subjects proves a gain.
- **Phone figure:** development validation labels remain unchanged, including the raw 50/50 hybrid 6.475 [5.852, 7.132]. Earlier device costs describe the prototype exports, whose hybrid included session adjustment; they are not a benchmark of the final-900 independent-recording pipeline.

All prior Kaggle scores remain inapplicable to these five final pipelines, including scores for earlier 720-subject, five-seed, or round-corrected submissions. The organisers' baseline **11.317** may remain only as a separately reported historical reference. Test labels and test error estimates are unavailable locally.

## Replacement setup paragraph

```tex
Development comparisons used 720 training subjects (2,896 recordings) and 180 validation subjects (724 recordings), with three-seed component ensembles and training-only preprocessing and auxiliary models. For final test inference, the complete LightGBM pipeline with core, ECG-shape and auxiliary features was fitted on all 900 labelled subjects (3,620 recordings), using seeds 0--2. Mean-beat FusionNet used full-data seeds 1000--1002, trained for 11 fixed epochs (the median development-selected epoch), retaining the original 32-epoch learning-rate schedule. The hybrid uses equal weights and independent per-recording inference. SBP/DBP stretch medians are 115/75~mmHg for validation and 115/74.5~mmHg for final inference. Reported validation results refer exclusively to the separate development fits; the final models' public-test scores are pending.
```

Keep the existing sentence describing development checkpoint selection and the 500 LightGBM boosting iterations elsewhere in setup, if not already covered by the hyperparameter table. Do not call the reused full-data neural checkpoints newly trained in this revision.

## Table 4 footnote replacement

```tex
Validation uses three-seed components fitted on 720 subjects; final test inference uses three-seed fits on all 900 labelled subjects. Both hybrids have fixed 50/50 weights and no subject averaging or round correction. Stretch medians are 115/75~mmHg for validation and 115/74.5~mmHg for final test inference. Brackets: 95\% CIs from 10,000 subject-bootstrap resamples of the development validation set. Revised test scores are unavailable; the baseline test value is a separately reported historical reference.
```

## Optional one-sentence abstract/conclusion addition

```tex
Final inference uses models fitted on all 900 labelled subjects; the reported validation results describe the separate development split, and final public-test scores remain unavailable.
```

The new submission filenames include `full900_per_record` and belong in `submissions/final900_record_independent_20261031/` and its matching ZIP. They must not be confused with the preserved `submissions/record_independent_20261031/` development-model exports. This notes file does not modify the original report or live Overleaf document.
