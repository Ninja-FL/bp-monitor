# Updated LightGBM + Mean Beats — completed saved-prediction baseline

Completed **2026-10-19** under the prospectively frozen [protocol](11_updated_gbm_mean_beats.md). Method: `updated_gbm_mean_beats_v1`. The baseline and three local test submissions passed independent verification. This study performed **zero new model fits, zero model forward passes and zero optimizer updates**. It combined saved unrounded predictions; it did not reproduce the updated upstream model training.

The accepted [report and figures](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/README.md) contain all blend candidates, stage metrics and paired uncertainty estimates. [Independent verification](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_verification/verification.json) binds the exact completed run.

## Standard development comparison

All three arms use the same 724 validation recordings from 180 subjects. Each arm selects one neural weight from the same eleven-value grid **after subject averaging and training-derived round correction**, before either high-BP stretch. All weights apply jointly to SBP and DBP. Lower MAE is better; all errors are in mmHg.

| Arm | Neural weight | GBM weight | SBP MAE | DBP MAE | Weighted MAE |
|---|---:|---:|---:|---:|---:|
| Original GBM + Mean Beats | 0.8 | 0.2 | 7.328978 | 5.076046 | 6.427805 |
| Updated GBM + FusionNet | 0.3 | 0.7 | 7.237249 | 5.184277 | 6.416060 |
| Updated GBM + Mean Beats | 0.5 | 0.5 | 7.161738 | 5.073503 | 6.326444 |

The new candidate selects **0.5 Mean Beats + 0.5 updated LightGBM**. Its standard weighted MAE is lower than both references. The paired weighted-MAE intervals nevertheless include zero, so this comparison does not establish a reliable improvement on an independent population. These are **development-selection results**, conditional on earlier model/checkpoint decisions and the newly selected weights.

| Contrast, candidate minus reference | Δ weighted MAE | Conditional 95% interval |
|---|---:|---|
| Primary: versus Updated GBM + FusionNet | -0.089616 | [-0.217493, +0.033627] |
| Secondary: versus Original GBM + Mean Beats | -0.101361 | [-0.241985, +0.045615] |

The two contrasts share 10,000 paired whole-subject bootstrap draws, seed `20261019`. All recordings and multiplicities of sampled subjects are retained. Checkpoints and blend weights remain fixed inside each resample; these pointwise intervals do not account for training or selection uncertainty.

The original-GBM reference is **rescored under this new common rule**: its selected neural share is 0.8. Historical M6 selected 0.7 before round correction and reported weighted MAE 6.428224 after correction. That historical experiment, its chosen weight, models and submissions remain unchanged; 6.427805 above belongs only to this new comparison.

## Full validation stage table

| Stage | Arm | SBP MAE | DBP MAE | Weighted MAE |
|---|---|---:|---:|---:|
| LightGBM, raw | Original GBM + Mean Beats | 7.643654 | 5.568892 | 6.813749 |
| LightGBM, raw | Updated GBM + FusionNet | 7.354639 | 5.370646 | 6.561042 |
| LightGBM, raw | Updated GBM + Mean Beats | 7.354639 | 5.370646 | 6.561042 |
| Neural network, raw | Original GBM + Mean Beats | 7.711957 | 5.316433 | 6.753747 |
| Neural network, raw | Updated GBM + FusionNet | 7.852848 | 5.426816 | 6.882435 |
| Neural network, raw | Updated GBM + Mean Beats | 7.711957 | 5.316433 | 6.753747 |
| Blend, raw | Original GBM + Mean Beats | 7.550008 | 5.276143 | 6.640462 |
| Blend, raw | Updated GBM + FusionNet | 7.380663 | 5.294937 | 6.546373 |
| Blend, raw | Updated GBM + Mean Beats | 7.319230 | 5.217889 | 6.478694 |
| LightGBM, subject averaged | Original GBM + Mean Beats | 7.566038 | 5.444289 | 6.717338 |
| LightGBM, subject averaged | Updated GBM + FusionNet | 7.284869 | 5.267157 | 6.477785 |
| LightGBM, subject averaged | Updated GBM + Mean Beats | 7.284869 | 5.267157 | 6.477785 |
| Neural network, subject averaged | Original GBM + Mean Beats | 7.448212 | 5.063901 | 6.494487 |
| Neural network, subject averaged | Updated GBM + FusionNet | 7.616928 | 5.149398 | 6.629916 |
| Neural network, subject averaged | Updated GBM + Mean Beats | 7.448212 | 5.063901 | 6.494487 |
| Blend, subject averaged | Original GBM + Mean Beats | 7.369739 | 5.071895 | 6.450601 |
| Blend, subject averaged | Updated GBM + FusionNet | 7.278855 | 5.180718 | 6.439600 |
| Blend, subject averaged | Updated GBM + Mean Beats | 7.202037 | 5.068038 | 6.348437 |
| Standard blend, round corrected | Original GBM + Mean Beats | 7.328978 | 5.076046 | 6.427805 |
| Standard blend, round corrected | Updated GBM + FusionNet | 7.237249 | 5.184277 | 6.416060 |
| Standard blend, round corrected | Updated GBM + Mean Beats | 7.161738 | 5.073503 | 6.326444 |
| High-BP stretch 1.3 | Original GBM + Mean Beats | 7.478736 | 5.186637 | 6.561897 |
| High-BP stretch 1.3 | Updated GBM + FusionNet | 7.296105 | 5.219465 | 6.465449 |
| High-BP stretch 1.3 | Updated GBM + Mean Beats | 7.284397 | 5.140077 | 6.426669 |
| High-BP stretch 1.7 | Original GBM + Mean Beats | 8.336039 | 5.624283 | 7.251337 |
| High-BP stretch 1.7 | Updated GBM + FusionNet | 7.934224 | 5.458131 | 6.943787 |
| High-BP stretch 1.7 | Updated GBM + Mean Beats | 8.058385 | 5.445976 | 7.013421 |

The standard candidate scores better on development validation than either fixed high-BP alternative. The 1.3 and 1.7 alternatives were not selected against validation scores; both remain separately labelled requested outputs. The 1.7 factor was inherited from upstream public-leaderboard feedback, rather than independently discovered or tuned in this project. Neither alternative has a measured competition-test score in this study.

Against updated GBM + FusionNet, the candidate has lower weighted MAE for the standard blend (6.326444 versus 6.416060) and the 1.3 alternative (6.426669 versus 6.465449). It has **higher** weighted MAE for the 1.7 alternative (7.013421 versus 6.943787). The descriptive improvement therefore does not hold across all postprocessing versions.

All **33 blend-candidate rows** are in the [full report](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/README.md#all-blend-candidates) and [unrounded CSV](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/blend_candidates.csv). The [unrounded stage table](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/stage_metrics.csv) and [paired contrast table](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/paired_contrasts.csv) preserve full precision.

## Saved sources and comparison limits

- Updated upstream archive: commit `7b19de2d7416fbb5b92e6c7b49d3d4821b264049`, folder `best_submission_LB0.10650_20261016`; exact inputs are pinned in the [configuration](../../configs/methods/att_fusion/updated_gbm_mean_beats_v1.yaml).
- Updated GBM development predictions use its five-seed ensemble. The original GBM development reference uses the accepted seed-0 SBP/DBP pair. The candidate and secondary reference share exactly the same saved Mean Beats ensemble.
- Mean Beats development predictions use seeds 0/1/2 and their previously selected epochs 11/23/9. Test predictions use the accepted full-data refit: five seeds 1000–1004, 11 epochs each, retaining the original 32-epoch schedule prefix. Those choices were not changed here.
- The updated GBM vascular-age feature was cross-fitted across all 1,000 subjects using signals and known demographic ages, including validation and competition-test metadata. It used no BP labels for age prediction. Imported arrays retain that upstream transductive policy; they are not a strict training-only transformation.
- The primary comparison changes the neural ensemble within the same updated tree pipeline. Architecture, inputs, training history and checkpoint policy differ, so it is not an architecture-only experiment. The secondary comparison changes the tree component, including feature construction, SBP-to-DBP chaining, metadata policy and ensemble size.
- Training-only round calibration uses the 720 development subjects. Final round calibration and target medians use all 900 labelled subjects. The selected candidate weight stays 0.5 for test application.
- No new signal extraction, neural inference, model training, upstream environment reproduction, test-label access, leaderboard query or submission upload occurred. A reloadable end-to-end updated GBM/age-model bundle would require a separate implementation.

## Test submissions

All three candidate CSVs contain the same 401 official test IDs in the required order, finite predictions and SBP greater than DBP. Test model predictions already came from full-training fits; they were reused, not refitted in this study. CSVs use two decimals; unrounded stage arrays remain in the run directory.

| Output | Transformation |
|---|---|
| [Standard blend](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions/final/sub_blend.csv) | 0.5 updated GBM + 0.5 Mean Beats, subject averaging and round correction |
| [High-BP 1.3](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions/final/sub_blend_aami.csv) | Standard plus fixed 1.3 stretch above full-training target medians |
| [High-BP 1.7](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions/final/sub_blend_stretch_k1_7.csv) | Standard plus fixed 1.7 stretch above full-training target medians |

## Verification and execution record

**840 tests passed:** 118 original-project tests, 52 original hybrid tests and 670 attention-fusion tests. The independent verifier reopened 32 pinned source references and verified 23 input arrays, all **54 prediction arrays**, all eleven blend candidates per arm and both 10,000-draw bootstrap comparisons. It also reproduced the numeric values of all three archived updated-FusionNet submission CSVs exactly as a reference check. This does not claim reproduction of the upstream models themselves.

Preservation checks confirmed **19,875 historical files and all 63 installed package versions unchanged**. The shared `bp-monitor` environment was used without installation or upgrades. Existing BS1–BS4, M6 and previous final submissions remain intact.

The scientific run and independent verification completed successfully. Earlier unsuccessful `pytest` invocations reflected the absent test runner, and an interim attention-suite invocation overlapped a stage-name edit; the accepted suites ran through `unittest` after implementation stabilized. These were test setup issues, not failed scientific runs or additional experiment attempts.

The first completed report is retained at `reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions`. Its resolved-configuration link incorrectly named `config.yaml`. A one-line renderer correction points to the actual `configuration.yaml`; the accepted report was generated in a fresh `20261019_saved_predictions_v2` directory. All scientific artifacts and scores stayed unchanged. The three accepted PNG figures were visually inspected for readable labels, unclipped layout and correct legends; matching PDF exports are included.

## Commands and artifact entry points

The following commands show the completed run locations. For a fresh reproduction, choose fresh run, verification and report output directories; completed outputs are not overwritten. All paths below are relative to `/home/hshi/Documents/MyRepos/bp-monitor` except the shared-environment interpreter.

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/run_track1_att_fusion_updated_gbm_mean_beats.py \
  --config configs/methods/att_fusion/updated_gbm_mean_beats_v1.yaml \
  --output results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions

/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/verify_track1_att_fusion_updated_gbm_mean_beats.py \
  --run results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions \
  --output results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_verification

env MPLCONFIGDIR=/tmp/bp-monitor-matplotlib /home/hshi/anaconda3/envs/bp-monitor/bin/python \
  scripts/report_track1_att_fusion_updated_gbm_mean_beats.py \
  --run results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions \
  --verification results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_verification/verification.json \
  --output reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2
```

- [Completed run manifest](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions/complete.json)
- [Saved source provenance](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions/provenance.json)
- [Independent verification](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_verification/verification.json)
- [Report manifest](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/manifest.json)
- [Original test log](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/tests_original_unittest.log)
- [Hybrid test log](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/tests_hybrid_unittest.log)
- [Final attention-fusion test log](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/tests_att_fusion_unittest_final.log)
- [Preservation snapshot](../../results/track1/att_fusion/updated_gbm_mean_beats_v1/preservation_before.json)
