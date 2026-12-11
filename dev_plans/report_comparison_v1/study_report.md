# Classical, neural and hybrid cuffless blood-pressure estimation on a common development split

**Study report draft — 23 October 2026.** This report completes the agreed four-phase development comparison. It reports local, verified experiments on a repeatedly examined validation cohort; it is not an independent test or clinical-validation report. The [frozen protocol](01_protocol.md), [method inventory](02_inventory.md), [classical results](04_phase2_results.md) and [DNN/raw-hybrid results](05_phase3_results.md) document the underlying work. All errors below are in mmHg; lower is better.

## Abstract

We compared nine upstream-derived LightGBM configurations, a constant training-median reference, and sixteen DNN conditions spanning ten architectures on a common subject-separated development split: 720 training subjects with 2,896 recordings and 180 validation subjects with 724 recordings. Each learned configuration used three training seeds. The primary score was recording-weighted mean absolute error, WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE. The updated LightGBM with training-only vascular-age construction and SBP-to-DBP chaining was the selected classical model (WMAE 6.5524); Mean Beats was the selected DNN (6.7537). A validation-selected blend of 60% LightGBM and 40% Mean Beats achieved raw WMAE 6.4675. Its paired difference from LightGBM was −0.0848, with a conditional 95% subject-bootstrap interval of [−0.2538, 0.0829]. In the separate multi-recording setting, subject averaging followed by training-derived round correction reduced hybrid WMAE to 6.3252. Fixed exploratory high-BP stretching worsened point estimates. These results support a reproducible comparison of the selected pipelines, but neither establish an independent generalisation advantage nor resolve the original inconclusive neural ablations.

## Methods

### Data, split and outcome

The labelled development pool contains 900 subjects and 3,620 recordings. We used the same frozen 80/20 subject holdout throughout; no subject appears in both partitions. All methods retain all recordings in their assigned partition, including recordings without usable individual-beat segments. Raw recordings provide one minute of sixteen PPG channels and one ECG channel at 500 Hz, with three accelerometry channels at 100 Hz. Available metadata include demographic, medication and recording-round information. The per-recording SBP/DBP reference is derived from the adjacent cuff measurements according to the existing target loader. Saved predictions are aligned by unique recording ID and converted to the canonical target order `[SBP, DBP]`.

| Partition | Subjects | Recordings | Recordings per subject | SBP mean ± population SD | DBP mean ± population SD |
| --- | --- | --- | --- | --- | --- |
| Train | 720 | 2,896 | 704 subjects × 4, 16 subjects × 5 | 115.97 ± 14.65 | 75.81 ± 9.20 |
| Validation | 180 | 724 | 176 subjects × 4, 4 subjects × 5 | 115.91 ± 15.90 | 74.84 ± 9.39 |

Target summaries weight recordings equally. The fifth round is available for only sixteen training subjects and four validation subjects. No validation labels or validation-subject data are used to fit preprocessing statistics, auxiliary age models, BP models or postprocessing calibration. Validation labels are used for checkpoint, configuration and raw-blend selection and for evaluation, as detailed below. This is a retrospective development analysis: freezing the present protocol did not make the previously examined validation cohort untouched.

### Compared inputs and training recipes

| Family | Representation and available information | Training and stopping |
|---|---|---|
| C01–C09 LightGBM | Hand-engineered PPG, ECG/PAT, accelerometry and metadata subsets; C08/C09 add ECG shape | Three seeds 0/1/2; separate SBP/DBP regressors, fixed 500 boosting iterations, no validation early stopping |
| N01 supplied CNN–BiLSTM | Seventeen raw signal channels plus age, sex, height and weight; no accelerometry or medication/round inputs | Seeds 42/43/44; 15 epochs, Adam, learning rate 0.001, batch size 16, Smooth L1 loss; per-seed validation-selected checkpoints |
| N02 local upstream FusionNet | PPG morphology, joint ECG/timing, accelerometry and tabular branches | Seeds 0/1/2; fixed eight epochs, AdamW, learning rate 0.002, batch size 64 |
| N03–N06 template-token variants | Matched global versus temporal tokens and CLS-plus-global versus CLS-only regression readouts | Seeds 0/1/2; declared eight/32-epoch and learning-rate conditions; fixed eight-epoch or validation-selected 32-epoch checkpoints |
| N07–N10 individual-beat variants | Same context branches plus averaged waveforms, mean beat embeddings, unordered beat attention or timestamped beat attention | Seeds 0/1/2; 32 epochs, learning rate 0.002; per-seed validation-selected main results and fixed-final supplements |

The classical metadata group contains nine predictors: age, sex, height, weight, BMI, medication history, medication today, medication type and recording round. C02 is a signals-plus-round configuration, rather than a complete metadata-free control. C07 combines 116 PPG, 28 ECG/PAT, eight accelerometry and nine metadata predictors. C08 adds ten ECG-shape predictors. The feature subsets and counts appear in Table 1 below.

All classical BP models retain the upstream Huber recipe: learning rate 0.03, eight leaves, minimum leaf size 40, row subsampling 0.8, column subsampling 0.5 and L2 regularisation 5. Configuration selection occurs after the fixed-iteration fits. The original shared feature values are retained; ECG-shape additions are joined from the updated cache by recording ID. This explicit source choice preserves the accepted C07 seed-0 model and avoids silently substituting slightly different shared values from the newer cache.

C09 is a **training-only adaptation** of the updated upstream model. It augments C08 with vascular-age gap and medication interactions, then supplies predicted SBP to the DBP regressor. Its SBP/DBP predictors number 175/176. Five-fold subject out-of-fold age predictions construct training features; a separate age model fitted to all applicable training subjects supplies inference features. Age models use the archived 400-iteration recipe. Four subject folds per BP seed construct out-of-fold SBP inputs for DBP training; each inner SBP fold repeats age cross-fitting within its own training population. The age partition seed is 7, the age learner seed is 0, and SBP partition seeds are 100 plus the main seed. Reference SBP is never a validation DBP input. The author's archived age model used a larger transductive population and its predictions are excluded from this main comparison.

The local upstream FusionNet uses four branch embeddings with four-head attention and a CLS token. Its tabular branch has 159 standardised values plus 150 missingness indicators. Waveform inputs comprise 120-point, 1.2-second templates at 100 Hz. Predictions average five views: the whole minute and four quarters. Training-only tabular statistics and BP target normalisation replace the imported run's full-development target constants. The architecture itself is not a newly updated FusionNet variant.

N03/N04 separate ECG and paired PPG streams. Global-token encoders compress temporal features before attention; temporal-token encoders retain their positions. Both use a regression readout combining CLS and global summaries. N05/N06 remove the explicit global-summary contribution from that readout. The individual-beat study retains the same context branches and adds up to 32 joint ECG/PPG beats, with training-time stratified beat sampling and deterministic evaluation sampling. N07 averages waveforms before encoding; N08 encodes each beat and averages its embeddings; N09 applies unordered attention over beat embeddings; N10 adds physical timestamp information. Tabular HR/PAT variability remains available in these models. The selected N08 model has 495,554 parameters. The detailed preprocessing and missing-beat fallback are preserved in the [template-fusion protocol](../att_fusion/01_protocol_and_alignment.md) and [individual-beat protocol](../att_fusion/beat_sequence_v1/01_input_audit_and_protocol.md).

For the individual-beat models, the training partition contains 2,698 recordings with at least 32 usable beats, 112 shorter usable sets and 86 unavailable sets; validation contains 672, 26 and 26 respectively. These cases remain in evaluation through the existing masks/fallbacks. Thus the methods share the cohort and outcomes, but differ in input information, representation, optimisation and historical tuning budgets. The cross-family comparison evaluates complete pipelines and does not isolate architecture effects.

### Ensembles, checkpoints and hybrid selection

For each learned configuration, we average the three unrounded prediction arrays equally in float64, then compute ensemble MAEs. We do not average the three MAEs to estimate ensemble performance, select favourable seeds, or search combinations of checkpoints. N01 retains seeds 42/43/44, with training randomness separated from the frozen split. Other DNNs use seeds 0/1/2. Equal seed counts do not imply matched initial states across different architectures.

Main DNN comparison rows follow the historical checkpoint policies. N02 and the eight-epoch N03/N04 conditions retain fixed final checkpoints. Other conditions use the saved per-seed validation-selected checkpoint; N01's selected epochs are 13/15/15 and N08's are 11/23/9. Thirteen final-epoch supplements are reported separately. The original fixed-final primary ablation analyses remain primary for their architectural questions.

Selection uses raw validation WMAE across C01–C09 and all sixteen eligible DNN conditions. C00 is a reference. Scores within 1e−9 of the minimum use ascending method/condition ID to resolve ties. The best classical and DNN components are then blended as `(1−α) × classical + α × DNN`, with a shared SBP/DBP weight and α in {0.0, 0.1, …, 1.0}; a tied minimum selects the smaller α. Phase 3 selected **C09, N08-01 and α = 0.4**. Phase 4 keeps all three fixed. This procedure selects individually strong components; it is not an exhaustive search over complementary model pairs.

### Postprocessing and evaluation settings

The primary raw endpoint uses each recording independently at prediction time. A separate multi-recording setting uses the same subject's available recordings, without that subject's cuff labels. Every stage is applied identically to the frozen classical, DNN and hybrid pipelines, while scoring against all original per-recording targets.

1. **Subject averaging:** replace each recording's prediction with that subject's mean prediction.
2. **Round correction:** for each target and round, fit the median of `training target − that training subject's mean target`. Add this fitted round offset to the subject-averaged prediction after subtracting the mean offset across the recipient subject's available rounds. This preserves the subject's average prediction and accommodates unequal round counts. Unseen rounds receive offset zero.
3. **Exploratory high-BP stretching:** after correction, leave predictions at or below the training recording-level median unchanged; above it, apply `median + k × (prediction − median)`. Evaluate fixed k = 1.3 and 1.7 without reselecting models or α. The 1.7 factor has upstream public-leaderboard provenance; neither factor is a newly estimated optimum here.

Fitted training medians are 115.0 mmHg for SBP and 75.0 mmHg for DBP. The raw round offsets before recipient centering are shown below. Round five has substantially fewer fitting subjects than rounds one through four.

| Round | SBP offset | DBP offset |
| --- | --- | --- |
| 1 | 1.2500 | 0.2500 |
| 2 | 0.1250 | 0.1250 |
| 3 | -0.5625 | -0.1250 |
| 4 | -0.8750 | -0.2500 |
| 5 | -1.3500 | -0.9500 |

Subject averaging and correction assume access to multiple recordings and their subject/round identities. They may use recordings later in a session, so these results are not an estimate of immediate single-recording or causal real-time performance.

### Metrics and uncertainty

SBP and DBP MAE weight recordings equally. The primary weighted metric is `0.6 × SBP MAE + 0.4 × DBP MAE`. Clean training errors use fixed-checkpoint evaluation-mode predictions; they are descriptive fit errors, not generalisation estimates. C09 training errors use its final inference pipeline, rather than its construction-time out-of-fold feature arrays.

Uncertainty uses 10,000 paired whole-subject bootstrap draws from the 180 validation subjects, sorted before sampling, with NumPy generator seed 20261022. Each draw samples 180 subjects with replacement, retaining every selected subject's recordings and sampled multiplicity. Errors are summed over sampled recordings and divided by their total count, preserving the recording-weighted estimand. The same draws serve every method, target and contrast. Intervals are the linear-interpolated 2.5th and 97.5th percentiles. Signed differences are left-method error minus right-method error, so a negative value favours the left method.

All models, checkpoints, ensemble members, the component pair, blend weight and training calibration remain fixed during bootstrap sampling. These are **conditional, pointwise development intervals**, not selection-adjusted intervals, training-uncertainty intervals, multiplicity-adjusted comparisons or independent test evidence. Original neural ablation intervals retain their archived analyses and seed 20261012; they are not silently replaced by this Phase 4 bootstrap.

## Results

### Classical methods

**Table 1. Raw classical validation errors and conditional WMAE intervals.** All learned rows are equal three-seed ensembles. Feature count is before SBP-to-DBP chaining; C09 adds one further DBP predictor.

| ID | Method | Features | SBP MAE | DBP MAE | WMAE | WMAE 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| C00 | Training-target medians | 0 | 12.9862 | 7.4530 | 10.7729 | [9.7976, 11.7956] |
| C01 | Metadata | 9 | 8.0885 | 6.3540 | 7.3947 | [6.6461, 8.1785] |
| C02 | Signals + recording round | 153 | 9.7208 | 6.2252 | 8.3226 | [7.5674, 9.1275] |
| C03 | Metadata + PPG | 125 | 7.7818 | 5.4870 | 6.8639 | [6.1876, 7.5583] |
| C04 | Metadata + ECG | 37 | 7.7620 | 6.3850 | 7.2112 | [6.5433, 7.9204] |
| C05 | Metadata + accelerometry | 17 | 8.0943 | 6.5380 | 7.4717 | [6.7366, 8.2411] |
| C06 | Metadata + PPG + ECG | 153 | 7.5402 | 5.5532 | 6.7454 | [6.0984, 7.4313] |
| C07 | All original features | 161 | 7.6493 | 5.5771 | 6.8204 | [6.1661, 7.5086] |
| C08 | C07 + ECG shape | 171 | 7.5111 | 5.4760 | 6.6971 | [6.0434, 7.3777] |
| C09 | Updated full model, training-only adaptation | 175 | 7.3362 | 5.3767 | 6.5524 | [5.9042, 7.2372] |

C09 has the lowest observed classical WMAE. Relative to C07, its WMAE difference is −0.2681 [−0.4361, −0.0894]; relative to C08 it is −0.1447 [−0.2616, −0.0228]. These are descriptive conditional contrasts on the development cohort. C08 isolates the addition of ECG-shape columns to the common original features; the C08-to-C09 comparison bundles vascular-age construction, medication interactions and chaining, so it cannot attribute the change to each addition separately. Adding accelerometry does not uniformly lower error: C06 has lower observed WMAE than C07. This is retained as a negative result rather than used to initiate a new feature search.

### DNN methods and preserved ablation findings

**Table 2. Best eligible condition within each DNN architecture.** Selection is on raw validation WMAE. All sixteen candidate conditions and thirteen fixed-final supplements are retained in the [complete tables](../../reports/track1/report_comparison_v1/20261023_final/tables.md).

| Condition | Architecture | Main policy | SBP MAE | DBP MAE | WMAE | WMAE 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| N01-01 | Supplied CNN–BiLSTM | Validation selected | 8.0805 | 6.1282 | 7.2996 | [6.5574, 8.0972] |
| N02-01 | Original upstream four-branch FusionNet | Fixed epoch 8 | 7.9772 | 5.4224 | 6.9553 | [6.2694, 7.6727] |
| N03-02 | Global tokens + CLS and global summaries | Validation selected | 7.7978 | 5.2701 | 6.7867 | [6.1244, 7.4853] |
| N04-02 | Temporal tokens + CLS and global summaries | Validation selected | 7.8344 | 5.3605 | 6.8448 | [6.2038, 7.5179] |
| N05-01 | Global tokens + CLS-only | Validation selected | 7.7765 | 5.4274 | 6.8369 | [6.1768, 7.5433] |
| N06-01 | Temporal tokens + CLS-only | Validation selected | 7.9252 | 5.3060 | 6.8775 | [6.2248, 7.5659] |
| N07-01 | A: averaged waveforms | Validation selected | 7.7266 | 5.3063 | 6.7585 | [6.1345, 7.4247] |
| N08-01 | B: mean beat embeddings | Validation selected | 7.7120 | 5.3164 | 6.7537 | [6.1174, 7.4242] |
| N09-01 | C: unordered beat attention | Validation selected | 7.8798 | 5.3178 | 6.8550 | [6.2049, 7.5511] |
| N10-01 | D: timestamped beat attention | Validation selected | 7.7986 | 5.3852 | 6.8333 | [6.1966, 7.5067] |

Mean Beats (N08-01) has the lowest observed DNN WMAE, 6.7537, only about 0.0048 below N07's averaged-waveform result. N08's clean training WMAE is 4.1538 at its selected checkpoints; its fixed-epoch-32 training and validation WMAEs are 2.9592 and 7.0465. Lower later training error alongside worse final validation error is consistent with overfitting during the fixed 32-epoch schedule, but is not a causal diagnosis. The supplied CNN–BiLSTM has selected-ensemble WMAE 7.2996. These comparisons also reflect differences in available modalities and metadata.

The original matched ablation conclusions are retained below. These fixed-final contrasts answer different questions from the retrospective component selection in Table 2. Intervals including zero do not establish equivalence.

| Original primary contrast | WMAE difference | Archived 95% interval | Interpretation |
|---|---:|---|---|
| Temporal minus global tokens, eight epochs | +0.0048 | [−0.1061, +0.1161] | Inconclusive |
| Temporal minus global, 32 epochs, LR 0.002 | +0.0016 | [−0.1435, +0.1507] | Inconclusive |
| Global CLS-only minus CLS-plus-global, 32 epochs | −0.0104 | [−0.1860, +0.1654] | Inconclusive weighted result |
| Temporal CLS-only minus CLS-plus-global, 32 epochs | +0.1401 | [−0.0558, +0.3354] | Inconclusive |
| Mean beat embeddings minus averaged waveforms, epoch 32 | +0.0933 | [−0.0150, +0.2028] | No established gain from retaining separate beats |
| Timestamped minus unordered beat attention, epoch 32 | −0.0383 | [−0.1463, +0.0680] | No established gain from timestamps |

The additional 32-epoch temporal/global contrasts at learning rates 0.004 and 0.008 were +0.0958 [−0.0439, +0.2325] and +0.0595 [−0.0796, +0.1908]. Duration is not isolated by comparing eight- and 32-epoch schedules because their OneCycle trajectories differ. The global CLS-only readout worsened DBP MAE by +0.2325 [+0.0790, +0.3953], despite its inconclusive weighted contrast; there is no demonstrated both-target gain. Mean Beats improved on waveform averaging in zero of three seeds at the original fixed-final endpoint; timestamped attention improved on unordered attention in one of three. Source analyses: [M4](../att_fusion/04_development_comparison.md), [M4-extra](../att_fusion/04c_lr_and_duration_results.md), [M5](../att_fusion/05b_readout_results.md), [individual beats](../att_fusion/beat_sequence_v1/04_development_comparison.md).

### Raw hybrid and multi-recording stages

**Table 3. Selected pipelines with the original pair and 60/40 weight held fixed.** Train WMAE is clean inference error; validation intervals are conditional subject-bootstrap intervals. The first three stages are the standard comparison. Stretching is exploratory.

| Stage | Pipeline | Train WMAE | Validation SBP MAE | Validation DBP MAE | Validation WMAE | Validation WMAE 95% interval |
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

The raw hybrid achieves SBP MAE 7.2872, DBP MAE 5.2381 and WMAE 6.4675 [5.8425, 7.1280]. Its WMAE difference from raw C09 is −0.0848 [−0.2538, +0.0829], leaving the small improvement over the classical model uncertain. Its difference from raw Mean Beats is −0.2862 [−0.5290, −0.0381]. These conditional comparisons do not correct for choosing the components and α on this cohort.

Subject averaging lowers hybrid WMAE by −0.1204 [−0.1802, −0.0656]; round correction adds a further change of −0.0220 [−0.0414, −0.0023]. The standard corrected hybrid's WMAE is 6.3252 [5.6877, 6.9936], with SBP/DBP MAEs 7.1422/5.0995. At the same corrected stage, differences from C09 and Mean Beats are respectively −0.1137 [−0.2867, +0.0561] and −0.1372 [−0.3830, +0.1143]. Both intervals include zero. Mean Beats alone has slightly lower corrected DBP MAE (5.0653), so the hybrid does not dominate every target.

Fixed stretching worsens every pipeline's WMAE point estimate relative to standard correction. Hybrid WMAE rises to 6.4145 at factor 1.3 and 6.9716 at factor 1.7; corresponding changes are +0.0894 [−0.1639, +0.3404] and +0.6465 [+0.1140, +1.1969]. We retain both exploratory results and do not promote either factor to the main pipeline. The [paired contrast table](../../reports/track1/report_comparison_v1/20261023_final/tables/paired_contrasts.csv) includes SBP, DBP and WMAE for all 24 declared contrasts, with ten contrasts explicitly exploratory.

### Figures and supplementary tables

![Raw pipeline comparison with conditional bootstrap intervals](../../reports/track1/report_comparison_v1/20261023_final/figures/raw_family_comparison.png)

**Figure 1.** Raw development comparison: ten classical/reference rows, the selected condition for each of ten neural architectures, and the fixed raw hybrid. Intervals describe validation-subject sampling conditional on the chosen fitted pipelines and selections. Compare paired contrasts rather than using overlap of separate intervals as a test of differences.

![Training and validation errors across the selected pipelines](../../reports/track1/report_comparison_v1/20261023_final/figures/selected_pipeline_stages.png)

**Figure 2.** Training and validation SBP, DBP and weighted MAE across the three standard stages: raw, subject-averaged and round-corrected. The corrected stage follows averaging. Subject processing changes the prediction-time information setting. Exploratory stretch results appear in Table 3 and are omitted from this figure.

![Selected model learning histories](../../reports/track1/report_comparison_v1/20261023_final/figures/learning_curves.png)

**Figure 3.** Supplied CNN–BiLSTM and Mean Beats learning histories, with selected and final checkpoints. History curves summarise individual-seed errors and are not ensemble MAEs. CNN optimiser-time training errors differ in evaluation conditions from clean fixed-checkpoint training errors; Mean Beats clean training histories are labelled separately.

![Selected corrected hybrid prediction and error distributions](../../reports/track1/report_comparison_v1/20261023_final/figures/selected_hybrid_agreement.png)

**Figure 4.** Hexbin summaries of predictions, references and errors for the standard corrected hybrid. All 724 recordings remain represented. Error summaries and bias ± 1.96 × recording-error SD bands are descriptive: repeated recordings within subjects and prior development selection preclude interpreting this plot as independent clinical agreement validation.

![Paired standard SBP, DBP and WMAE differences](../../reports/track1/report_comparison_v1/20261023_final/figures/standard_paired_contrasts.png)

**Figure 5.** Fourteen non-stretch paired contrasts for SBP, DBP and WMAE. Negative differences favour the left-hand method/stage. Intervals are pointwise and conditional; no multiple-comparison adjustment is applied.

The [generated tables and captions](../../reports/track1/report_comparison_v1/20261023_final/tables.md) provide all sixteen DNN conditions, thirteen final-epoch supplements, the complete raw classical comparison, all selected stages, paired differences, coverage, method/input mapping, descriptive seed variability and all eleven Phase 3 blend weights. Figure PDFs accompany each PNG. Individual predictions and bootstrap arrays remain in local run artifacts; the [aggregate results](phase4_results.json) contain no individual reference targets.

## Discussion

The main result is a reproducible comparison under a common subject split and equal three-seed budgets. The training-only updated LightGBM is the strongest observed raw standalone pipeline in the declared pool. Blending it with selected Mean Beats gives a modest additional raw improvement; its interval relative to LightGBM spans zero. There is therefore insufficient evidence here to claim a reliable advantage of the hybrid over LightGBM on new subjects. The components are individually selected, so another pairing could be more complementary, but that question was outside the frozen search.

The multi-recording pipeline yields a larger observed gain than raw blending alone. Averaging reduces within-subject prediction variation, and a small training-derived round adjustment adds an expected round pattern. This usefulness depends on having a set of recordings from the same subject. It does not show better single-recording tracking of changing BP and should not be described as immediate cuffless monitoring performance. The sparse fifth-round calibration and any change in measurement schedule are further generalisation limitations.

The neural evidence does not establish that more detailed temporal attention or individual-beat modelling improves this task. Mean Beats is the selected DNN for the hybrid, yet its original fixed-final comparison with waveform averaging was unfavourable in point estimate and inconclusive in uncertainty. Likewise, timestamped attention did not establish a gain over unordered attention. Reporting both selection and matched ablations avoids treating a chosen checkpoint as proof of an architectural mechanism. The exploratory stretch results also provide a useful negative finding: a public-leaderboard-derived factor did not improve the frozen development pipelines.

Several limitations bound interpretation. First, the same validation cohort has informed earlier experiments, checkpoint selection, condition selection and blending. The bootstrap conditions on all those choices and does not measure resulting selection optimism. Second, input modalities, metadata, feature engineering, training duration and tuning budgets differ across families; this is not a controlled architecture-only contest. Third, three seeds provide limited information on training randomness, and their descriptive spread is distinct from validation-subject uncertainty. Fourth, C09 adapts the author's transductive feature construction to training-only fitting and combines multiple additions, so neither exact author-score reproduction nor individual attribution of each addition is claimed. Fifth, all results come from one development holdout without an untouched external cohort; the report provides no independent clinical-compliance evidence. Finally, exploratory intervals are pointwise across multiple comparisons.

The agreed report is complete without further fitting. A future generalisation study should freeze the full inference setting and assess it on an untouched subject cohort, or use a separately specified nested subject-level evaluation. New architectural ablations, component-wise C09 ablations, full-data refits and iPhone deployment remain separate optional workstreams.

## Reproducibility and evidence

Phase 2 performed 26 new primary classical configuration-seed jobs and reused the accepted C07 seed-0 job. Nested construction required 142 new LightGBM fits: 64 BP regressors and 78 auxiliary age regressors. Including two reused C07 boosters, the accepted artifact contains 144 native models. Phase 3 reused 46 DNN fits and completed two additional CNN fits, yielding 48 distinct completed DNN fits. An earlier CNN attempt stopped after 25 optimiser updates before a completed epoch; its partial work and two separate zero-fit stops are preserved in the [execution note](phase3_input_provenance.md), not counted as completed training runs. Accepted replays verified the final model outputs.

Phase 4 uses only accepted saved arrays. It performs no BP training, checkpoint loading, model forward passes or raw-signal reads. One training-only calibration fit supplies all three pipelines. The result contains 39 raw comparison rows and fifteen selected pipeline-stage rows, for 54 table rows; duplicated raw selected-component rows are not new models. It includes 24 paired contrasts and 10,000 shared bootstrap draws. An independent implementation reconstructs the processing, recording-weighted bootstrap, metrics and intervals; its maximum arithmetic difference is 2.84 × 10⁻¹⁴ mmHg within the declared 1e−9 tolerance.

The [Phase 4 completion record](06_phase4_results.md) supplies commands, checks and artifact links. The [analysis configuration](../../configs/methods/report_final_v1.json) binds the accepted Phase 3 inputs and frozen protocol by SHA-256. The [independent acceptance](../../results/track1/report_comparison_v1/20261023_final_verification/verification.json) and [implementation/presentation audit](phase4_verification.json) separate numerical verification from substantive interpretation. Existing Phase 1–3 artifacts remain unchanged. Generated predictions, models and figures follow the repository's existing local-artifact exclusions; source, configuration, aggregate results and this draft can be versioned.
