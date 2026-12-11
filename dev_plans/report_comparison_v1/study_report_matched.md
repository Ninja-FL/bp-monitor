# Cuffless blood-pressure estimation with a common fusion-model training budget

**Matched-fusion study report — 23 October 2026.** This additive study places the nine fusion architectures on a common 32-epoch, maximum-learning-rate-0.002 recipe, while retaining the supplied 15-epoch CNN–BiLSTM as an explicitly different official reference. It uses the same subject-separated development cohort and three-seed ensembles as the [completed initial comparison](study_report.md). The [matched-fusion protocol](07_matched_fusion_protocol.md) governs the new candidate pool and selection. Earlier protocols, results, model artifacts and primary ablation conclusions remain preserved.

## Abstract

We compared nine fusion architectures under a common 32-epoch, maximum-learning-rate-0.002 training budget, alongside the supplied 15-epoch CNN–BiLSTM as an eligible official-reference exception and nine upstream-derived LightGBM configurations. All learned methods used the same 720/180-subject development split and three-seed prediction ensembles. The missing three upstream FusionNet fits achieved raw validation WMAE 6.8711 mmHg, with best checkpoints at epochs 13/16/22; their fixed epoch-32 ensemble scored 7.0201. Reselection retained the updated training-only LightGBM C09 (6.5524), Mean Beats N08-01 (6.7537), and a 60/40 classical/neural blend (6.4675). The hybrid-minus-C09 raw difference was −0.0848, with a conditional 95% paired subject-bootstrap interval of [−0.2538, +0.0829]. In the separate multi-recording setting, averaging followed by training-derived round correction yielded hybrid WMAE 6.3252. Fixed exploratory stretching worsened point estimates. The completed common-budget comparison leaves the selected hybrid unchanged, but repeated validation selection and inconclusive original architectural ablations prevent independent generalisation or mechanism claims.

## Methods

### Population, measurements and reference targets

The fixed development split contains 720 training subjects with 2,896 recordings and 180 validation subjects with 724 recordings. No subject crosses partitions, and all recordings remain in scoring. Each recording provides one minute of sixteen PPG channels and one ECG channel at 500 Hz, and three accelerometry channels at 100 Hz. Demographic, medication and recording-round metadata are available to the declared model subsets. Per-recording SBP and DBP reference targets are the adjacent-cuff averages produced by the existing target loader. Predictions are joined by recording ID and stored in `[SBP, DBP]` order.

Most participants have four recordings: 704 training and 176 validation subjects. Sixteen training and four validation subjects have five. Missing or short beat sequences remain in the comparison through the existing masks and fallbacks. Training-only preprocessing, target normalisation and auxiliary feature construction are preserved from accepted artifacts. The repeatedly examined validation cohort supplies checkpoint and model selection and evaluation; it is not an untouched test population.

### Classical models and the revised neural pool

The classical pool is unchanged: nine learned LightGBM configurations C01–C09 and the nonselectable C00 training-median reference. Learned configurations retain three seeds, fixed 500-iteration SBP/DBP regressors and their declared metadata, PPG, ECG/PAT and accelerometry feature subsets. C08 adds ECG-shape features to C07. C09 additionally uses training-only vascular-age construction, medication interactions and an SBP-to-DBP prediction chain. The nested subject folds prevent validation targets or reference SBP from entering inference features. Its accepted training errors use the final fitted inference pipeline, rather than construction-time out-of-fold features. Full feature counts and fitting details remain in the [initial Methods and classical results](study_report.md).

| Candidate | Architecture | Main training and checkpoint policy |
|---|---|---|
| N01-01 | Supplied raw-signal CNN–BiLSTM | Official-reference exception: 15 epochs, Adam, LR 0.001, batch size 16; best validation checkpoint |
| N02-02 | Original upstream four-branch FusionNet | New three-seed 32-epoch, maximum-LR-0.002 fits; best validation checkpoint |
| N03-02 | Global tokens with CLS and global summaries | Reuse accepted 32-epoch, maximum-LR-0.002 fits; best validation checkpoint |
| N04-02 | Temporal tokens with CLS and global summaries | Same matched fusion budget |
| N05-01 | Global tokens with CLS-only readout | Same matched fusion budget |
| N06-01 | Temporal tokens with CLS-only readout | Same matched fusion budget |
| N07-01 | Averaged beat waveforms | Same matched fusion budget |
| N08-01 | Mean beat embeddings | Same matched fusion budget |
| N09-01 | Unordered beat attention | Same matched fusion budget |
| N10-01 | Timestamped beat attention | Same matched fusion budget |

The nine fusion architectures use seeds 0/1/2, AdamW, batch size 64, a 32-epoch OneCycle schedule and maximum learning rate 0.002. Each contributes the saved per-seed validation-selected checkpoint to the main comparison and its epoch-32 checkpoint to a separately labelled final-epoch supplement. N01 uses seeds 42/43/44 and also retains its final epoch-15 supplement. Its different training recipe and inputs remain visible, and it remains eligible in the overall DNN selection. Equal budgets and seed labels do not imply equal parameter counts, inputs or identical random trajectories across all architectures.

The new upstream fits reuse the accepted M2 training-only preprocessing and target transform, with training means and scale 12. The common recipe uses AdamW weight decay 0.05, gradient clipping at 1, float32 arithmetic and 1,472 updates per seed. The shared sampler uses data seed 10000 plus model seed, waveform noise 0.03 and modality dropout 0.15. For the upstream architecture, externally sampled masks replace its internal random mask draws during training and are applied once; its four encoders, attention readout and inference forward computation remain unchanged. Clean training and validation predictions are saved each epoch, best-checkpoint improvement must exceed 1e−9, and all three fits complete before checkpoint replay. The [amendment](07_matched_fusion_protocol.md) records the full optimiser and schedule parameters.

N02-02 changes the training duration and checkpoint policy of the existing upstream architecture; it is not a new architecture. The original N02-01 eight-epoch result is a historical supplement. The revised main pool also excludes the eight-epoch N03/N04 variants and their higher-learning-rate conditions. Those conditions remain in the [initial sixteen-condition comparison](05_phase3_results.md), rather than being silently discarded or treated as extra candidates in the present selection.

All nine fusion architectures receive the same **309-dimensional tabular input**, comprising 159 standardised values and 150 missingness indicators. The upstream FusionNet retains four branch embeddings: PPG morphology, joint ECG/timing, accelerometry and tabular context. The template-token variants retain global or temporal representations and vary the regression readout. The individual-beat variants add joint ECG/PPG beats to the same context streams and vary waveform averaging, embedding averaging, attention and timestamp access. The supplied CNN–BiLSTM instead receives seventeen raw signal channels and age, sex, height and weight. These differences make the overall comparison a comparison of available pipelines. Matching duration, maximum learning rate, optimiser and batch size reduces a training-budget discrepancy without isolating an architecture-only causal effect.

### Selection, ensembles and fixed-final evidence

For each learned configuration, the three unrounded per-seed predictions are averaged equally in float64 before computing errors. Main checkpoints retain the corresponding engine's original improvement and tie rules. The report does not select favourable seeds or optimise combinations of per-seed epochs. Ten main DNN conditions and ten final-epoch supplements are shown; the supplements do not enter component selection.

The primary metric is recording-weighted `WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE`. Select the lowest raw validation WMAE separately among C01–C09 and the ten eligible DNN conditions. Scores within 1e−9 of the global minimum are tied; ascending IDs resolve family ties. For the selected pair, evaluate `(1−α) × classical + α × DNN` for a shared SBP/DBP weight α = 0.0, 0.1, …, 1.0. A tied blend minimum selects the smaller α. The selected pair and weight are then frozen for every downstream stage. They are determined anew for the revised pool; the earlier Mean Beats choice and α = 0.4 are not imposed.

The original M4, M4-extra, M5 and individual-beat studies retain their fixed-final primary interpretations and archived uncertainty. Best-checkpoint selection in this report does not replace an unfavourable primary ablation result. Nor does the new upstream duration comparison isolate epoch count alone: the 32-epoch OneCycle trajectory differs from the original eight-epoch schedule.

### Prediction settings and postprocessing

The raw endpoint is recording-level prediction. A separate multi-recording setting uses all available recordings from the recipient participant, without that participant's cuff labels. Apply identical stages to the selected classical, neural and hybrid pipelines:

1. Replace each prediction with the recipient subject's mean prediction.
2. Add a training-derived round offset. For each target and round, the offset is the median of training target minus that training subject's mean target. Before application, subtract the mean offset across the recipient subject's available rounds, preserving the recipient's average prediction. Unseen rounds receive zero offset.
3. Show fixed factors 1.3 and 1.7 as exploratory high-BP stretches after correction. Values above the training recording-level target median become `median + factor × (prediction − median)`; lower values remain unchanged. Neither factor chooses the main model or α. Factor 1.7 retains its upstream public-leaderboard provenance.

All calibration quantities use the 720 training subjects only. Training medians are 115 mmHg SBP and 75 mmHg DBP; the original round-offset estimates remain applicable because targets and training membership are unchanged. Fifth-round estimation uses only sixteen training subjects. Subject averaging may use later recordings within a session, so its results do not estimate immediate single-recording or causal real-time monitoring performance. Scoring always retains the original individual-record targets.

### Uncertainty and descriptive diagnostics

Use 10,000 paired whole-subject bootstrap draws with generator seed 20261022 and sorted validation subjects. Each draw samples 180 subjects with replacement and retains all their recordings with sampled multiplicity. Sum errors over those recordings and divide by the sampled recording count; averaging subject-level MAEs would target a different estimand. Reuse the draws across all rows and targets. Report linear 2.5th/97.5th percentile intervals for errors and paired left-minus-right error differences.

The declared 24 contrasts comprise fourteen standard comparisons and ten explicitly exploratory stretch comparisons. Models, checkpoints, ensemble members, the component pair, α and training calibration stay fixed within every resample. These are conditional, pointwise development intervals: they exclude selection and training uncertainty and have no multiplicity correction. Archived neural ablation intervals use their original seed 20261012 and remain separate evidence.

Clean training errors use evaluation-mode fixed-checkpoint inference. Optimiser-time learning curves are labelled diagnostics because they combine changing model states, dropout and/or augmentation. Three-seed spread is descriptive training-seed variation, distinct from subject-bootstrap uncertainty. Aggregate prediction/error displays retain dependent repeated recordings and are not clinical agreement validation.

## Results

### Classical comparison

**Table 1. Unchanged classical ensembles and training-median reference.** Validation intervals are conditional, recording-weighted subject-bootstrap intervals. Feature counts include the extra predicted-SBP input to the C09 DBP model.

| ID | Method | SBP/DBP predictors | Train WMAE | Validation SBP | Validation DBP | Validation WMAE | WMAE 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C00 | Training medians | 0/0 | 10.0305 | 12.9862 | 7.4530 | 10.7729 | [9.7976, 11.7956] |
| C01 | Metadata | 9/9 | 5.6382 | 8.0885 | 6.3540 | 7.3947 | [6.6461, 8.1785] |
| C02 | Signals + round | 153/153 | 5.3578 | 9.7208 | 6.2252 | 8.3226 | [7.5674, 9.1275] |
| C03 | Metadata + PPG | 125/125 | 4.3533 | 7.7818 | 5.4870 | 6.8639 | [6.1876, 7.5583] |
| C04 | Metadata + ECG | 37/37 | 5.0177 | 7.7620 | 6.3850 | 7.2112 | [6.5433, 7.9204] |
| C05 | Metadata + accelerometry | 17/17 | 5.3770 | 8.0943 | 6.5380 | 7.4717 | [6.7366, 8.2411] |
| C06 | Metadata + PPG + ECG | 153/153 | 4.2459 | 7.5402 | 5.5532 | 6.7454 | [6.0984, 7.4313] |
| C07 | All original features | 161/161 | 4.1963 | 7.6493 | 5.5771 | 6.8204 | [6.1661, 7.5086] |
| C08 | C07 + ECG shape | 171/171 | 4.1156 | 7.5111 | 5.4760 | 6.6971 | [6.0434, 7.3777] |
| C09 | Updated full model, training-only adaptation | 175/176 | 4.0937 | 7.3362 | 5.3767 | 6.5524 | [5.9042, 7.2372] |

C09 remains the lowest-error classical candidate. Its WMAE contrasts are -0.2681 [-0.4361, -0.0894] versus C07 and -0.1447 [-0.2616, -0.0228] versus C08. The C08-to-C09 difference combines vascular-age construction, medication interactions and chaining; it does not identify the contribution of each addition. The unchanged classical ranking and predictions were carried forward through verified source bindings.

### Common-budget fusion models and the official reference

**Table 2. Main three-seed DNN ensembles.** All nine fusion rows use 32 epochs, maximum learning rate 0.002 and per-seed validation-selected checkpoints. N01-01 is the eligible official 15-epoch exception. Epochs are listed in seed order 42/43/44 for N01 and 0/1/2 for the fusion models. Every fusion model receives 309 tabular dimensions.

| Candidate | Model | Selected epochs by ascending seed | Train WMAE | Validation SBP | Validation DBP | Validation WMAE | WMAE 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N01-01 | Official CNN–BiLSTM reference (15 epochs) | 13/15/15 | 6.8700 | 8.0805 | 6.1282 | 7.2996 | [6.5574, 8.0972] |
| N02-02 | Original upstream four-branch FusionNet | 13/16/22 | 3.7500 | 7.8764 | 5.3630 | 6.8711 | [6.2071, 7.5660] |
| N03-02 | Global tokens, CLS + globals | 13/11/14 | 4.2516 | 7.7978 | 5.2701 | 6.7867 | [6.1244, 7.4853] |
| N04-02 | Temporal tokens, CLS + globals | 6/20/16 | 4.1343 | 7.8344 | 5.3605 | 6.8448 | [6.2038, 7.5179] |
| N05-01 | Global tokens, CLS only | 24/13/27 | 3.4986 | 7.7765 | 5.4274 | 6.8369 | [6.1768, 7.5433] |
| N06-01 | Temporal tokens, CLS only | 8/13/14 | 4.5671 | 7.9252 | 5.3060 | 6.8775 | [6.2248, 7.5659] |
| N07-01 | Average beat waveforms | 11/21/16 | 3.8431 | 7.7266 | 5.3063 | 6.7585 | [6.1345, 7.4247] |
| N08-01 | Mean beat embeddings | 11/23/9 | 4.1538 | 7.7120 | 5.3164 | 6.7537 | [6.1174, 7.4242] |
| N09-01 | Unordered beat attention | 9/23/15 | 3.9888 | 7.8798 | 5.3178 | 6.8550 | [6.2049, 7.5511] |
| N10-01 | Timestamped beat attention | 11/7/15 | 4.5121 | 7.7986 | 5.3852 | 6.8333 | [6.1966, 7.5067] |

The three new upstream FusionNet fits select epochs **13, 16 and 22**. Their ensemble has SBP MAE **7.8764**, DBP MAE **5.3630** and WMAE **6.8711 [6.2071, 7.5660]**. The selected per-seed WMAEs are 7.0536, 7.0704 and 7.0025; averaging predictions yields the lower ensemble error, rather than the mean of those errors. The original upstream architecture therefore remains behind Mean Beats in observed main-ensemble WMAE under the common fusion budget.

Mean Beats (N08-01) remains the selected DNN at **6.7537 [6.1174, 7.4242]**, only 0.0048 below the average-waveform model. The official CNN reference has WMAE 7.2996. These descriptive rankings do not establish an architectural mechanism or reliable superiority on new cohorts. The newly evaluated upstream result has a lower point estimate than its historical eight-epoch fixed-final WMAE of 6.9553, but duration, schedule, training protocol and checkpoint selection differ; this is not an isolated effect of training longer.

### Final-epoch supplements

**Table 3. All ten fixed-final ensembles.** These rows preserve the completed runs' endpoint behaviour. They do not replace the validation-selected main comparison or the original fixed-final primary ablation analyses.

| Candidate | Final epoch | Train WMAE | Validation SBP | Validation DBP | Validation WMAE | WMAE 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| N01-01 | 15 | 6.8452 | 8.0898 | 6.1451 | 7.3119 | [6.5734, 8.0994] |
| N02-02 | 32 | 3.0292 | 8.0516 | 5.4729 | 7.0201 | [6.3671, 7.7062] |
| N03-02 | 32 | 2.9930 | 8.1168 | 5.3668 | 7.0168 | [6.3676, 7.7078] |
| N04-02 | 32 | 3.0325 | 8.1098 | 5.3813 | 7.0184 | [6.3674, 7.7087] |
| N05-01 | 32 | 3.0423 | 7.9444 | 5.5992 | 7.0064 | [6.3512, 7.7027] |
| N06-01 | 32 | 2.9823 | 8.2726 | 5.4874 | 7.1585 | [6.5178, 7.8298] |
| N07-01 | 32 | 2.9656 | 8.0033 | 5.3781 | 6.9532 | [6.3121, 7.6322] |
| N08-01 | 32 | 2.9592 | 8.1309 | 5.4199 | 7.0465 | [6.4017, 7.7206] |
| N09-01 | 32 | 3.0013 | 8.1581 | 5.4217 | 7.0635 | [6.4190, 7.7399] |
| N10-01 | 32 | 3.0111 | 8.1237 | 5.3775 | 7.0252 | [6.3704, 7.7214] |

For the new upstream FusionNet, clean training WMAE falls from 3.7500 at selected checkpoints to 3.0292 at epoch 32, while validation WMAE rises from 6.8711 to 7.0201. Mean Beats similarly changes from 4.1538/6.7537 selected train/validation WMAE to 2.9592/7.0465 at epoch 32. Continued reduction in training error without corresponding validation improvement is consistent with overfitting under this fixed schedule, although these endpoint observations do not identify a causal mechanism or common onset epoch. The official CNN final row remains epoch 15.

### Reselected raw hybrid and processing stages

Raw reselection over the revised ten-condition pool returns **C09 + N08-01 with DNN weight α = 0.4**, again a 60% classical / 40% neural blend. Its raw WMAE is **6.4675 [5.8425, 7.1280]**. This reproduces the previous choice after the missing matched-budget upstream fits were added; it was not prescribed in the new analysis. All eleven evaluated weights are retained in the [raw blend grid](../../reports/track1/report_matched_fusion_v1/20261023_final/tables/raw_alpha_grid.csv).

**Table 4. Selected pipelines with the reselected pair and weight held fixed.** Train columns are clean inference errors. Subject averaging and round correction are a separate multi-recording prediction setting; the last six rows are exploratory.

| Stage | Pipeline | Train WMAE | Validation SBP | Validation DBP | Validation WMAE | WMAE 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| Raw | C09 | 4.0937 | 7.3362 | 5.3767 | 6.5524 | [5.9042, 7.2372] |
| Raw | Mean Beats | 4.1538 | 7.7120 | 5.3164 | 6.7537 | [6.1174, 7.4242] |
| Raw | Hybrid | 3.9375 | 7.2872 | 5.2381 | 6.4675 | [5.8425, 7.1280] |
| Subject average | C09 | 4.0923 | 7.2664 | 5.2597 | 6.4637 | [5.8097, 7.1527] |
| Subject average | Mean Beats | 4.0595 | 7.4482 | 5.0639 | 6.4945 | [5.8468, 7.1670] |
| Subject average | Hybrid | 3.9612 | 7.1828 | 5.0936 | 6.3471 | [5.7176, 7.0165] |
| + round correction | C09 | 4.0626 | 7.2201 | 5.2671 | 6.4389 | [5.7803, 7.1301] |
| + round correction | Mean Beats | 4.0277 | 7.3937 | 5.0653 | 6.4623 | [5.8108, 7.1371] |
| + round correction | Hybrid | 3.9294 | 7.1422 | 5.0995 | 6.3252 | [5.6877, 6.9936] |
| + stretch 1.3 (exploratory) | C09 | 4.0761 | 7.2878 | 5.2957 | 6.4909 | [5.8504, 7.1598] |
| + stretch 1.3 (exploratory) | Mean Beats | 4.5204 | 7.6350 | 5.2470 | 6.6798 | [5.9950, 7.3811] |
| + stretch 1.3 (exploratory) | Hybrid | 4.0615 | 7.2559 | 5.1525 | 6.4145 | [5.7794, 7.0683] |
| + stretch 1.7 (exploratory) | C09 | 5.1250 | 8.0839 | 5.5723 | 7.0792 | [6.3817, 7.8039] |
| + stretch 1.7 (exploratory) | Mean Beats | 6.0872 | 8.5582 | 5.8102 | 7.4590 | [6.6372, 8.2979] |
| + stretch 1.7 (exploratory) | Hybrid | 5.3302 | 8.0073 | 5.4182 | 6.9716 | [6.2566, 7.7012] |

The raw hybrid's WMAE differences are -0.0848 [-0.2538, 0.0829] versus C09 and -0.2862 [-0.5290, -0.0381] versus Mean Beats. The interval against C09 includes zero, so the observed small raw gain does not establish a dependable advantage over the classical model.

Within-subject averaging changes hybrid WMAE by -0.1204 [-0.1802, -0.0656]; subsequent round correction changes it by -0.0220 [-0.0414, -0.0023]. The standard corrected hybrid reaches SBP MAE **7.1422**, DBP MAE **5.0995** and WMAE **6.3252 [5.6877, 6.9936]**. At that same stage, its WMAE differences are -0.1137 [-0.2867, 0.0561] versus C09 and -0.1372 [-0.3830, 0.1143] versus Mean Beats. Both intervals include zero. Mean Beats has slightly lower corrected DBP error, 5.0653, so the hybrid does not dominate every target.

Fixed stretching raises every pipeline's WMAE point estimate relative to standard correction. For the hybrid, factors 1.3 and 1.7 give WMAEs 6.4145 and 6.9716, with paired changes +0.0894 [-0.1639, 0.3404] and +0.6465 [0.1140, 1.1969]. These negative findings remain exploratory; neither factor is promoted to the main pipeline. The [complete paired table](../../reports/track1/report_matched_fusion_v1/20261023_final/tables/paired_contrasts.csv) retains SBP, DBP and WMAE for all 24 contrasts.

## Preserved matched-ablation findings

| Original fixed-final contrast | WMAE difference | Archived 95% interval | Interpretation |
|---|---:|---|---|
| Temporal minus global tokens, eight epochs | +0.0048 | [−0.1061, +0.1161] | Inconclusive |
| Temporal minus global, 32 epochs, LR 0.002 | +0.0016 | [−0.1435, +0.1507] | Inconclusive |
| Global CLS-only minus CLS-plus-global readout | −0.0104 | [−0.1860, +0.1654] | Inconclusive weighted result |
| Temporal CLS-only minus CLS-plus-global readout | +0.1401 | [−0.0558, +0.3354] | Inconclusive |
| Mean beat embeddings minus averaged waveforms, epoch 32 | +0.0933 | [−0.0150, +0.2028] | No established separate-beat gain |
| Timestamped minus unordered attention, epoch 32 | −0.0383 | [−0.1463, +0.0680] | No established timestamp gain |

The higher-LR temporal/global contrasts and target-specific results remain in the original reports. In particular, global CLS-only worsened DBP MAE by +0.2325 [+0.0790, +0.3953], despite its inconclusive weighted contrast. Interval overlap with zero is not evidence of equivalence. Sources: [M4](../att_fusion/04_development_comparison.md), [M4-extra](../att_fusion/04c_lr_and_duration_results.md), [M5](../att_fusion/05b_readout_results.md), and [individual beats](../att_fusion/beat_sequence_v1/04_development_comparison.md).

## Discussion

The revised comparison addresses the earlier upstream FusionNet training-budget discrepancy while preserving the official CNN baseline as a declared exception. The new upstream ensemble reaches WMAE 6.8711, but does not displace Mean Beats at 6.7537. Thus the selected classical/neural pair and blend weight remain unchanged after all nine fusion architectures receive the common training budget and checkpoint-selection policy. This completes the intended main comparison without changing the original architecture.

Differences in representation, modalities, capacity, historical tuning and selection remain. Repeated validation reuse prevents interpreting the observed ranking or conditional intervals as independent generalisation evidence. The hybrid's small raw advantage over LightGBM has an interval spanning zero; it should be described as a development improvement, not established superiority. The original fixed-final ablations likewise do not establish gains from temporal tokens, separate-beat processing or timestamps. Matching the main training recipe does not change those findings.

Multi-recording gains concern a different information setting from single-recording prediction. Subject averaging uses repeated observations without recipient cuff labels, while round correction uses training-derived offsets. The sparse fifth round and changes in measurement schedule limit transfer of the correction. Exploratory stretching worsens the point estimates and is not included in the main pipeline.

## Reproducibility and completed artifacts

All three missing upstream FusionNet fits are complete. The main neural pool contains thirty seed fits: twenty-seven accepted fits reused and three new upstream fits. Classical models and earlier model conditions remain preserved. Numerical assembly and final analysis consume accepted saved arrays; they add no model fitting or inference. The final analysis has thirty raw comparison rows and fifteen selected pipeline-stage rows, for forty-five rows total. Repeated selected raw rows do not represent additional models.

Saved-checkpoint replay passed for all six selected/final checkpoints on both development partitions. All fourteen prepared input tensors matched the accepted M2 tensors. The largest numerical replay difference was 0.001511 mmHg, within the existing 0.002 mmHg tolerance; these small differences were recorded as diagnostics after all three fits finished. Twelve focused implementation tests passed. Independent reconstruction verified all 45 rows, 24 paired contrasts and 10,000 shared bootstrap draws. All five PDF figures were rendered and visually checked.

The [completion record](08_matched_fusion_results.md), [aggregate results](matched_results.json) and [verification summary](matched_verification.json) describe the new `report_matched_fusion_v1` artifacts. The [report index](../../reports/track1/report_matched_fusion_v1/20261023_final/README.md) links all tables and figures, including learning histories for the official CNN, newly trained upstream FusionNet and selected Mean Beats model. The local [training directory](../../results/track1/report_matched_fusion_v1/20261023_upstream32) contains each seed's `best.pt`, `final.pt`, history and epoch predictions.

Individual reference targets, prediction arrays and model binaries remain in local artifacts rather than this manuscript. An untouched external cohort or a separately specified nested subject evaluation, full-data refitting and iPhone deployment remain distinct workstreams. No additional run is needed to complete this matched development comparison.
