# BHI 2026 Cuffless Blood Pressure Project

> Living project overview, decision record and progress tracker.
> Last updated: **2026-10-06** (Europe/London).
> Competition information reflects sources reviewed on 1-2 October 2026, with the conference page and Track 1 source study revisited on 5 October; recheck rules before submission.

## 1. Purpose and current status

Develop and evaluate an AI model for **Track 1** of the BHI 2026 Kaggle competitions, selected by the team on 5 October 2026. Track 2 material is retained as background; it is outside the active project scope.

| Item | Current position |
|---|---|
| Team | Two researchers; collaboration planning assumes equal skills and computing resources. |
| Selected competition | **Track 1 — confirmed 2026-10-05.** |
| Phase | Baseline and core features established; the first conventional-model study is complete on a fixed subject-held-out development split. |
| Materials available | This checkout contains the Track 1 MAT files, official baseline/loader and sample submission. Track 2 and participant-guide descriptions below retain evidence from the earlier workspace review; those materials are not present in this checkout. |
| Experimental status | Core extraction contains 1,576 features for each of 3,620 training and 401 test recordings. The classical study completed 385 candidates across seven feature sets and three models. LightGBM with all features achieved 6.8426 mmHg weighted development-validation MAE; its refit on all 900 training subjects produced 401 test predictions. Validation was reused for selection; no Kaggle/test score is available. The historical full-training CNN–BiLSTM run is preserved. |
| Application interests | Private, efficient, offline BP estimation; possible collaborative training on personal devices. |
| Proposed priority | Establish reliable predictive performance and reproducibility, then investigate compact local inference. Federated training is a possible later research extension. |

**Status convention:** “Confirmed” records an explicit team decision or verified observation. “Proposed” records a recommendation that the team has not yet adopted. “Open” identifies an unresolved question.

The [versioned results index](docs/results/track1/README.md) contains the reviewed
aggregate reports, tables and figures for GitHub. The [reproduction guide](docs/REPRODUCIBILITY.md)
describes external downloads, checksum verification, the frozen split and portable
training/refit/evaluation commands. Code-formatted artifact paths below refer to
local generated files excluded from Git; report links point to versioned exports.

## 2. Competition tracks

Both tracks predict **systolic BP (SBP)** and **diastolic BP (DBP)** in mmHg from wearable signals. PPG (photoplethysmography) records optical changes associated with the pulse; ECG records cardiac electrical activity. The models infer BP from these signals, using cuff measurements as reference labels.

### 2.1 Problem, data and prediction task

| Aspect               | Track 1: Snapshot estimation                                                                                       | Track 2: Ambulatory and circadian estimation                                                                                    |
| -------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| Intended scenario    | A deliberate, short BP check under relatively controlled conditions.                                               | Repeated BP estimation during daily activities and sleep, including day/night patterns.                                         |
| Dataset              | MISSION1BP-GMU-KIME; advertised population of 1,000 adults.                                                        | Microsoft Aurora-BP ambulatory BP monitoring subset; advertised source population of 525 participants.                          |
| Signals supplied     | Sixteen PPG channels: four detector positions across infrared, red, green and blue; ECG; three-axis accelerometry. | Single-channel PPG.                                                                                                             |
| Record duration      | One minute. PPG/ECG: 500 Hz; accelerometry: 100 Hz.                                                                | Five seconds, 50 Hz, 250 PPG samples. Already baseline-corrected, bandpass-filtered and z-score-normalised.                     |
| Metadata             | Locally verified: age, sex, height, weight, medication history/today/type and administrative fields. Medication type is mostly empty. | Baseline SBP/DBP, age, height, weight, gender, subject ID and timestamp.                                                        |
| Targets              | Average of cuff readings immediately before and after each signal recording. Approximately 4-5 rounds per subject. | Current ambulatory cuff SBP/DBP associated with each record.                                                                    |
| Published split      | 900 training subjects and 100 test subjects; one MATLAB file per subject.                                          | Separate training, validation and test subjects; JSON records organised by subject. Exact released counts remain to be audited. |
| Required predictions | One SBP/DBP pair per record.                                                                                       | One SBP/DBP pair per record. Period means and dipping are derived from those predictions.                                       |
| Key distinction      | No subject-specific calibration. Any permitted subset of channels can be used.                                     | Supplied baseline BP is a potential input; it is not permission to use hidden current BP labels.                                |

Both competitions separate subjects across published splits. Source-study populations and protocols must not be confused with the exact files released for the challenge. Sources: [Track 1 data][t1-data], [Track 2 data][t2-data], [official challenge description][conference].

### 2.2 Evaluation

For a predicted BP pair, define the weighted absolute error:

```text
weighted_error = 0.6 * abs(SBP_true - SBP_pred)
               + 0.4 * abs(DBP_true - DBP_pred)
```

**Track 1:** average this error across test records.

**Track 2:** combine three components:

```text
Overall_MAE = 0.4 * Segment_MAE
            + 0.3 * Period_MAE
            + 0.3 * Dip_MAE
```

- `Segment_MAE`: weighted BP error averaged across records.
- `Period_MAE`: each subject's daytime and nighttime mean-BP errors, weighted equally, then averaged across subjects.
- `Dip_MAE`: error in each subject's absolute day/night mean difference, averaged across subjects. SBP and DBP again receive weights of 0.6 and 0.4.
- The published dip formula is `abs(day_mean - night_mean)` in mmHg, **not percentage dipping**.

Both leaderboards display `1 / (1 + error)`: lower raw error produces a higher displayed score. Final Kaggle ranking uses the private leaderboard. Sources: [Track 1 evaluation][t1], [Track 2 evaluation][t2].

### 2.3 Hardware and application context

The intended application is user-operated BP estimation without a specialist or cuff inflation for every reading. Reference cuffs remain necessary for developing and validating the models; baseline-dependent deployment may also require initial cuff readings.

- **Track 1 source study:** a custom Honor smartwatch prototype with a 16-channel optical array, ECG electrodes and accelerometer. ECG acquisition involves touching a side electrode with the opposite hand. The paper identifies an OMRON 7132 reference cuff. This supports an intentional spot-check interaction. [Source study][t1-paper]
- **Track 2 source study:** a custom watch-like device with a MAX30101 optical sensor near the wrist, and an opposite-arm Spacelabs OnTrak 90227 ambulatory reference cuff. The full Aurora study also used tonometry, ECG and accelerometry; those extra waveforms are **not Track 2 competition inputs**. [Source study][t2-paper]

These are dataset-generating research devices, not hardware the team must purchase. Competition accuracy does not by itself establish clinical readiness or compatibility with arbitrary commercial smartwatches.

### 2.4 Track 1 local data audit and interpretation — 5 October 2026

The downloaded release contains **900 training subjects / 3,620 recordings** (880 subjects with four rounds, 20 with five) and **100 test subjects / 401 recordings** (95 with four rounds, four with five, one with one). There are no overlapping subject filenames. All 401 sample-submission IDs match the supplied loader's expected IDs and order. Every test file omits `sbpdbp`.

Each recording has 16 PPG channels (`PPG_{IR,R,G,B}_{1,2,3,4}`) and ECG, each with 30,000 samples, plus `Acc_x`, `Acc_y`, `Acc_z`, each with 6,000 samples. The official loader specifies 500 Hz for PPG/ECG and 100 Hz for acceleration, giving one minute for each modality. All expected channels are present with the expected lengths and finite values. **Twelve training recordings have all three acceleration axes entirely zero**; treat these as unavailable/invalid motion information pending clarification. A structural pass does not establish clean waveforms or calibrated physical units.

Training files contain `data`, `DemoInfo` and `sbpdbp`. For each subject, the cuff matrix has one more row than signal recordings. Its columns are **[SBP, DBP]**. Following the official loader, recording ordinal `i` uses the mean of cuff rows `i-1` and `i` with zero-based row indexing. The returned model target is **[DBP, SBP]**, while the submission columns are **ID, Predicted_SBP, Predicted_DBP**. Cast raw cuff integers to floating point before averaging to avoid unsigned-integer overflow. Use the loader's sorted-round and enumerated-ID convention; some round names have timestamp/status suffixes. All leading round numbers are consecutive and the official sort agrees with their order in this release.

Age, height, weight, sex and medication-history/today fields are populated for all subjects. Training ages range from 18 to 93 (median 32). `medicationType` is empty for 888 of 900 training subjects and needs a codebook before interpretation; `testCount` is uniformly 1. An additional `testArm` field occurs in 783 training and 82 test files, but is omitted by the supplied loader. The minimum recorded training height is 100 cm; review unusual entries against source documentation without assuming they are errors.

| Training recording targets (mmHg) | Mean | Population SD | Minimum | Maximum |
|---|---:|---:|---:|---:|
| SBP | 115.96 | 14.91 | 86.0 | 178.0 |
| DBP | 75.62 | 9.25 | 43.5 | 107.0 |

The mean of subjects' within-subject target SDs is only 2.02 mmHg for SBP and 1.33 for DBP. Adjacent targets also share a cuff reading. Therefore, recordings and subwindows from one person are not independent: create development splits by subject **before** cropping signals. These cuff-pair averages are sparse reference labels, not beat-by-beat arterial pressure or proven exact averages of pressure throughout the minute.

PPG measures optical changes related to pulsatile blood volume; its shape can carry information about vascular compliance, pulse propagation and reflections, but also sensor contact, tissue optics and motion. ECG provides electrical timing: the interval from an ECG R wave to a peripheral pulse is pulse arrival time (PAT), which includes both pre-ejection delay and pulse transit time. It is not a direct pressure measurement. Acceleration mainly supplies motion/quality context. Demographics may help account for population differences; identifiers are for grouping and alignment. [PAT study][pat-study], [contact-pressure experiment][ppg-contact]

As descriptive training-cohort observations, Pearson correlations between age and each subject's mean BP are 0.60 for SBP and 0.25 for DBP; weight correlations are approximately 0.39 for both. These are confounded associations, not causal effects or held-out predictive results. A metadata-only baseline is needed to test whether waveforms add information. No feature-to-BP waveform correlations have yet been estimated.

**Supplied-code findings:** the local `Baseline.py` implements a CNN–BiLSTM with age/sex/height/weight features. Its default 17 waveform channels exclude accelerometry. The loader's generic length-fixing function pads accelerometry if added directly; use a separate branch or explicit time-aligned resampling. Its default validation dataset points to the unlabelled test dataset, so establish a labelled, subject-held-out split from training subjects before model selection. Refit target normalisation inside each training fold instead of borrowing the baseline's full-training-set constants.

Artifacts: `reports/track1_data_profile.json`, [reproducible audit script](scripts/inspect_track1.py), `reports/track1_signal_example.png`, [figure script](scripts/plot_track1_signals.py). Original competition files were not modified. No model was trained during this inspection.

## 3. Judging, deliverables and unresolved requirements

### 3.1 What is explicitly rewarded

- Predictive error determines the published leaderboard scores.
- Awards also require reproducibility, code and data-compliance reviews. [Track 1 rules][t1-rules], [Track 2 rules][t2-rules]
- The conference requests a 4-7-page report and finalist preprocessing, training and inference code with reproduction instructions. It mentions qualitative and quantitative evaluation without publishing a detailed qualitative weighting. [Conference requirements][conference]
- No explicit efficiency score, latency/energy/memory budget, or bonus for on-device or federated execution was found in the reviewed public materials. Efficiency may strengthen the research contribution; a formal judging advantage remains unconfirmed.
- The local participant guide describes joining and submitting, including the package name `TeamID_TeamName_v{Version}.zip`. It supplies no additional efficiency rubric. Confirm the live upload procedure before submission. `Kaggle User Guide Track1&2.pdf`

The public conference timeline lists registration through **11 October 2026**, predictions/reports by **31 October**, finalist notification on **10 November**, reproduction packages by **15 November**, and presentations/awards on **14 December**. Verify exact cut-off times on Kaggle; plan to finish before the final day. [Timeline][conference]

### 3.2 Rules affecting experiments and future applications

The reviewed Kaggle rules require reproducible use of official training data, prohibit leakage and unapproved external data, and require internet-disabled submitted notebooks. They also restrict challenge data to research, excluding diagnostic use, commercial product development, redistribution and re-identification. Future product work must not assume these datasets are licensed for deployment development. [Track 1 rules][t1-rules], [Track 2 rules][t2-rules]

| Open issue | Evidence and interim approach |
|---|---|
| Track 2 daytime boundary | Evaluation says 08:00-20:00; the data page describes daytime acquisition through 22:00. Both give nighttime as 22:00-08:00. Obtain clarification on 20:00-22:00 before finalising the scorer. |
| Track 2 validation-label use | The data page describes validation labels for tuning, while the rules prohibit designated validation/test labels for training or tuning. Pending clarification, develop and tune using subject-held-out folds created only from official training data. |
| Final award criteria | Qualitative judging is mentioned, but its effect on award placement and any efficiency credit are unspecified. |
| Submission procedure | Reconcile the guide's ZIP packaging instruction with current Kaggle upload requirements and required report/code contents. |

Sources: [Track 2 overview][t2], [data][t2-data], [rules][t2-rules], [conference][conference], `Kaggle User Guide Track1&2.pdf`. The guide's illustrative screenshots are not authoritative evidence of current deadlines or dataset versions.

Since Track 1 is selected, the Track 2-specific questions above are retained for reference and do not block current work.

## 4. On-device inference and training

Training location and inference location are independent choices. Central training can produce a model that runs entirely offline on a personal device.

| Approach | Benefits | Constraints and proposed role |
|---|---|---|
| Central training + watch inference | Local signals/results, offline operation, no phone required for a reading. | Tight memory, computing and battery budgets; target sensor access must be verified. A plausible eventual deployment option. |
| Central training + phone inference | Local operation without cloud processing; greater resources for signal processing and modelling. | Requires watch-to-phone transfer and phone availability. **Proposed first deployment prototype.** |
| Local personalisation | Adapt a model for one user without sharing updates. | Needs trustworthy reference information and protection against overfitting/drift. Subject-specific calibration is incompatible with Track 1's task. |
| Federated training + local inference | Devices collaboratively improve a model while retaining raw recordings locally. | Requires communication, aggregation, privacy safeguards, labelled data and update validation. **Possible later research extension.** |
| Federation across clinical/research sites | Train where reference-labelled datasets already reside. | Requires participating sites and data-use permission; an alternative to training on consumer devices. |
| Local inference + optional remote services | Core readings remain offline; users may choose reporting or clinician sharing. | Each remote feature changes data flows and dependencies and needs an explicit design. |

### 4.1 Practicality and priorities

Compact BP inference on constrained hardware is technically feasible, but resource results are model/device-specific. Evaluate the **deployed** model after compression or quantisation, including preprocessing, memory, energy and predictive error. [Embedded BP inference study][edge-paper][paper](https://pubmed.ncbi.nlm.nih.gov/42122397/)

Local execution does not automatically make the application private: logs, backups, analytics and stored results also matter. Inference speed is only part of response time; the model must first receive a usable signal window.

For collaborative learning, distinguish **raw data remaining local** from **no user information leaving the device**. Model updates can reveal training information. Secure aggregation protects individual updates from the coordinator; differential privacy can limit information leakage under a defined privacy model, with possible accuracy costs. Federated training usually needs periodic connectivity even when inference works offline. [NIST privacy analysis][fl-attacks], [update protection][fl-protection]

The BP-specific learning bottleneck is **reference labels**. More PPG does not automatically provide more known BP values. Supervised local updates require trustworthy paired references; unlabelled representation learning and self-generated predictions do not independently establish BP accuracy. Users also differ in physiology, BP range, device contact and data quality.

**Proposed priority:** establish adequate predictive reliability and privacy/resource constraints together. Among satisfactory candidates, prefer simpler, efficient deployment. For competition ranking, optimise the official metric; do not assume an efficiency bonus. For real-world assessment, also examine subgroup errors, BP changes, motion, sleep, calibration stability and rejected/low-quality readings. [Cuffless validation recommendations][validation]

## 5. Two-researcher collaboration options

The following plans apply to **one chosen track**. Researcher A/B are placeholders, not assigned names or seniority. Both own scientific work and participate in final integration.

### 5.1 Track 1 — active track; collaboration plan still open

| Candidate plan                                     | Researcher A                                                                       | Researcher B                                                                      | Trade-off                                                                                |
| -------------------------------------------------- | ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **T1-A: Features vs waveforms — proposed default** | Physiological PPG/ECG features and regression/tree models with permitted metadata. | Neural waveform representations with multimodal and metadata fusion.              | Independent model families may make complementary errors; requires identical evaluation. |
| **T1-B: Optical vs multimodal sensing**            | PPG-only models; wavelength, detector and channel selection.                       | PPG + ECG models; timing features and multimodal fusion.                          | Tests the value of additional sensors; some duplicated work.                             |
| **T1-C: Accuracy vs deployment**                   | Strongest reference model, including richer architectures or ensembles.            | Compact models, channel reduction, compression/distillation and device profiling. | Strong application contribution; efficiency credit in judging is unconfirmed.            |

For T1-A, jointly test whether learned waveforms add information beyond engineered features, which channels matter, and whether blending improves held-out predictions. Personal calibration remains excluded.

The [Track 1 methods survey](references/TRACK1_METHODS_SURVEY.md) (5 October 2026) supports this complementary approach. It compares analytical features, boosting, temporal CNNs, recurrent models, hybrid attention, self-supervised encoders and newer physical/state-space approaches, while separating calibration and participant-split protocols. The proposed first shortlist is feature boosting, a compact multichannel CNN, the supplied CNN–BiLSTM and a feature/waveform hybrid. External pretrained weights remain conditional on competition eligibility. These are research proposals, not a selected final model or reported project results.

### 5.2 Track 2 — retained alternatives, outside active scope

| Candidate plan | Researcher A | Researcher B | Trade-off |
|---|---|---|---|
| **T2-A: Structured predictors vs waveforms — proposed default** | Baseline BP, demographic and time models, then engineered PPG features. | Learned PPG representations with the same permitted metadata; direct vs residual BP prediction. | Tests whether waveforms improve on strong baseline/time information. |
| **T2-B: Segment vs composite training objectives** | Complete model trained mainly for per-record weighted BP error. | Complete model trained with subject-grouped data and segment/period/dip objectives. | Tests alignment with the official score; aggregate losses need careful implementation. |
| **T2-C: Accuracy vs deployment** | Strongest predictive reference model. | Compact local model; verify segment, period and dip accuracy after compression. | Fits wearable research; consumes time otherwise available for accuracy improvements. |

Proposed sequence: start with T2-A, then compare the T2-B objectives using the strongest architecture and fixed inputs/splits. A candidate architecture is a baseline/metadata/time prediction plus a PPG-derived correction; compare it against direct prediction rather than assuming it helps.

Both researchers predict per-record SBP/DBP. Do not divide the work into separate segment, period and dip submission outputs. Supplied baseline BP is an input, not access to repeated hidden labels.

### 5.3 Shared operating model

1. **Joint foundation:** agree on loaders, subject-based development folds, target construction, scoring and a reproducible baseline. Resolve relevant rule ambiguities.
2. **Parallel exploration:** each owns a complete candidate pipeline and a distinct hypothesis. Use equal access to resources, allocating actual computing time according to experiment value.
3. **Joint integration:** compare per-subject failures and saved held-out predictions, transfer useful ideas, and test blends. Recompute the complete metric from blended predictions; do not average model scores.
4. **Independent reproduction:** each runs the other's finalist pipeline. Complete reports and verify predictions and packaging before the deadline.

For every run, record hypothesis, owner, configuration, code/data/split versions, seed, computing time, metric components, saved predictions and artifact locations. Fit preprocessing only on the corresponding training fold. Use subject IDs for grouping and alignment, not predictive shortcuts or lookup tables. Choose blend weights using permitted internal development predictions.

Use brief asynchronous progress updates and two short decision meetings per week. Review decisions should identify what to continue, stop or test next. Start report notes with the first experiment. Neither researcher should permanently own only infrastructure or reporting.

## 6. Progress, decisions and next actions

### 6.1 Milestone tracker

| Milestone | Status | Evidence / next step |
|---|---|---|
| Summarise both tracks and application scenarios | Complete | Sections 2-4; linked sources. |
| Document collaboration alternatives | Complete | Section 5; selection remains open. |
| Locate supplied materials | Complete | Both archives/extracted directories, baseline scripts, loaders, sample submissions and guide observed locally. |
| Choose one track | Complete | Team selected Track 1 on 2026-10-05. |
| Choose collaboration plan and assign owners | Open | Select from Section 5.1 or adapt jointly. |
| Resolve organiser questions | Open | Section 3.2. |
| Initial Track 1 dataset audit | Complete | Section 2.4 and aggregate report; full waveform-quality assessment remains open. |
| Initial Track 1 methods survey | Complete | [Survey and primary references](references/TRACK1_METHODS_SURVEY.md); evidence gaps and a proposed experiment sequence recorded. |
| Establish a compliant baseline | Full-training and validation runs complete | `runs/baseline_20261005_145311_527137/summary.json`: 3,620 training recordings and 401 test predictions. Fresh [report](docs/results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/report.md): selected epoch 13 weighted MAE 7.4399 mmHg. |
| Core multimodal feature extraction | Complete | `results/track1/feature_extraction/20261005_224057_169632/status.json`, [report](docs/results/track1/feature_extraction/20261005_224057_169632/report.md) and [acceptance checks](docs/results/track1/feature_extraction/20261005_224057_169632/acceptance.json): all 4,021 recordings retained, 1,576 features per row, separate training targets. |
| Freeze internal evaluation protocol | Complete for classical v1 | Seed 42: 720 training / 180 validation subjects, 2,896 / 724 recordings. All tuning uses the development-validation split; official test labels remain hidden. |
| Run comparative experiments | Classical v1 and baseline comparison complete | [report](docs/results/track1/feat2lab_study/20261006_101137_376986/report.md): 385 candidate pairs, 21 selected comparisons. [report](docs/results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/report.md) uses the same validation subjects; LightGBM/all has 0.5973 mmHg lower weighted MAE than the selected CNN checkpoint. |
| Select and reproduce final model | Classical v1 winner refitted | LightGBM/all features refitted on 3,620 training rows; saved preprocessing and paired regressors support reproducible inference. Competition-wide model selection remains open. |
| Complete report and submission | Classical report and CSV ready | `results/track1/feat2lab_study/20261006_101137_376986/final_fit/final_submission.csv`. No upload performed; verify current competition requirements before submitting. |

### 6.2 Decision log

| Recorded date | Decision / proposal | Status |
|---|---|---|
| 2026-10-02 | Two researchers will collaborate on one competition, not split across both. | Confirmed scope |
| 2026-10-02 | Select Track 1 or Track 2. | Resolved 2026-10-05 |
| 2026-10-02 | Start with complementary feature-based and waveform models for the selected track. | Proposed |
| 2026-10-02 | Prioritise predictive validation, then compact local inference; defer federated training unless made an explicit research objective. | Proposed |
| 2026-10-05 | Focus the project on Track 1. Retain Track 2 notes as background only. | Confirmed team decision |
| 2026-10-05 | Compare engineered-feature boosting and compact waveform models before hybrid fusion; consider self-supervised encoders if eligible. | Proposed, supported by literature survey |
| 2026-10-05 | Implement the core multimodal feature extractor first, preserving existing baseline paths and outputs; organize new caches, configs, results and reports for later methods. | Confirmed implementation scope |
| 2026-10-06 | Use a fixed 720/180-subject development split, seven feature combinations, and compact Ridge/LightGBM/SVR grids. Select by record-weighted MAE, refit the winner on all 900 training subjects, and generate a CSV without uploading. | Confirmed and implemented |

### 6.3 Experiment register

Add one row per completed or abandoned experiment; link detailed artifacts rather than embedding logs here. The original baseline retains its outputs under `runs/`. New methods use `results/track1/<method>/<run_id>/`, matching `reports/` directories, and shared feature caches under `data/processed/`; see [repository organization](docs/REPOSITORY_STRUCTURE.md). Extraction checks are engineering evidence, not BP prediction results.

| Run ID | Track / owner | Hypothesis / model | Split / seed | Official error and components | Resources | Artifacts / outcome |
|---|---|---|---|---|---|---|
| `baseline_20261005_145311_527137` | Track 1 / local run | Supplied CNN–BiLSTM, 15 epochs | All 900 training subjects; seed 42; no validation | Held-out/test error unavailable. Final online training MAE: SBP 8.0653, DBP 6.1644, weighted 7.3049 mmHg | RTX 4090; 1,449.5 seconds | `runs/baseline_20261005_145311_527137/summary.json`, `runs/baseline_20261005_145311_527137/final_submission.csv`. Training metrics accumulate predictions during updates with dropout active. |
| `20261005_224057_169632` | Track 1 / local run | `track1_core_v1` feature extraction | Full release: 3,620 training / 401 test recordings; seed 42 for diagnostics | No BP predictions or score. Missing feature values: 6.3754% train / 6.4154% test; no entirely missing feature columns in either split | 4 CPU workers; 286.20 seconds | `results/track1/feature_extraction/20261005_224057_169632/status.json`, [report](docs/results/track1/feature_extraction/20261005_224057_169632/report.md), `data/processed/track1/features/track1_core_v1/843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e`. All rows retained; 12 training records with zero acceleration marked unavailable. |
| `20261006_101137_376986` | Track 1 / local run | Seven feature sets × Ridge/LightGBM/SVR; 385 candidates | Seed 42; 720/180 development subjects; final refit on all 900 | Selected LightGBM/all-feature validation MAE: SBP 7.7061, DBP 5.5473, weighted 6.8426 mmHg. Selection result, not a Kaggle/test score. | CPU; started with 4 workers, resumed with 8; execution history retained | [report](docs/results/track1/feat2lab_study/20261006_101137_376986/report.md), [comparisons](docs/results/track1/feat2lab_study/20261006_101137_376986/comparison.csv), `results/track1/feat2lab_study/20261006_101137_376986/final_fit/final_submission.csv`, [acceptance](docs/results/track1/feat2lab_study/20261006_101137_376986/acceptance.json). No upload. |
| `20261006_114047_904409_holdout_seed42` | Track 1 / local run | Fresh supplied CNN–BiLSTM; 15 epochs; no additional hyperparameter search | Seed 42; same 720/180 development subjects and 2,896/724 recordings | Selected epoch 13 validation MAE: SBP 8.1980, DBP 6.3026, weighted 7.4399 mmHg; epoch 15 weighted 7.5228. Development-selection scores. | RTX 4090; 4 loader workers; 353.0 seconds | [report](docs/results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/report.md), `results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/best_val_predictions.csv`, [acceptance](docs/results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/acceptance.json). Saved checkpoint reproduces all 724 predictions exactly. |

Additional user-requested refit: the selected **PPG + demographics LightGBM**
configuration from the same study was fitted on all 900 subjects with its fixed
570 SBP / 617 DBP boosting rounds. Its separate `results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_demo/final_fit/final_submission.csv`
and [report](docs/results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_demo/final_fit/report.md)
are ready. Its 6.8967 mmHg score is the earlier development-validation result;
no test score or upload is recorded. The original all-feature winner is preserved.

The selected **PPG + ECG + PAT + demographics LightGBM** configuration was also
refitted on all 900 subjects, using fixed 373 SBP / 595 DBP boosting rounds.
Its `results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/final_fit/final_submission.csv`
and [report](docs/results/track1/feat2lab_lgbm/20261006_101137_376986/ppg_ecg_pat_demo/final_fit/report.md)
are ready. The earlier 6.8457 mmHg development-validation score is not a test
score. All previous models and submissions are preserved; no upload performed.

### 6.4 Immediate next actions

- [x] Select the track: Track 1, confirmed 2026-10-05.
- [ ] Select the candidate collaboration plan and assign named owners.
- [ ] Confirm team registration and access for the selected competition.
- [ ] Resolve Track 1 submission and final judging requirements; archived Track 2 questions are outside current scope.
- [x] Audit Track 1 file structure, labels, signal shapes and official baseline/loader defaults.
- [x] Survey relevant analytical and learning methods, separating calibrated results from unseen-participant evaluation.
- [x] Complete the supplied full-training CNN–BiLSTM run and retain its predictions and provenance.
- [x] Validate core multimodal extraction on a training-only pilot, freeze its configuration, then extract reusable full-release features.
- [x] Train and compare Ridge, LightGBM and SVR with seven fixed feature combinations.
- [x] Compare the classical study with an adapted CNN–BiLSTM on the same subject holdout.
- [x] Agree the first model shortlist and compact tuning budget.
- [ ] Obtain missing methodological supplements or external-pretraining clarification where needed.
- [ ] Assess signal quality, synchronization and physical-unit metadata; review zero acceleration and unusual demographic values without silently correcting them.
- [x] Run the baseline using the same 720/180-subject holdout. Document changes to the supplied setup and label the result as an adapted baseline.
- [x] Agree on the development split, experiment budget and weighted-MAE selection criterion for classical v1.
- [ ] Set an internal completion date before the official cut-off, including report and reproduction time.

## 7. Maintaining this file

- Update status, decisions, open issues and results whenever substantive progress occurs.
- Keep recommendations separate from accepted decisions; date changes and record their rationale.
- Record results with split, seed and artifact evidence. Do not mark a milestone complete solely because it was planned.
- Recheck changing competition requirements before submission. Record resolved ambiguities with the organiser's source and date.
- Keep participant invitation links, credentials and individual-level health data out of this overview.

| Date | Change |
|---|---|
| 2026-10-02 | Initial overview distilled from project discussions; local materials and participant guide checked. No model training or deployment performed as part of this documentation task. |
| 2026-10-05 | Recorded Track 1 selection; audited all Track 1 MAT files and submission IDs; added target/demographic summaries, signal interpretation, loader caveats and an illustrative waveform figure. No model training or submission performed. |
| 2026-10-05 | Added a methods survey with 21 primary references, source-paper calibration comparisons, evidence limitations and proposed two-researcher experiments. No model training or external model-weight use performed. |
| 2026-10-05 | Verified the `bp-monitor` environment on the RTX 4090 and added a baseline runner with tqdm progress, persistent records, checkpoints, checked prediction export and optional subject-held-out validation. Full experiments remain pending. |
| 2026-10-05 | Recorded the completed 15-epoch baseline and its metric limitations; added the core-feature implementation scope and method/config/result/report organization while preserving historical paths. |
| 2026-10-05 | Completed and checked `track1_core_v1` extraction after the training-only pilot: 1,576 features for all 4,021 released recordings, separate training targets, resumable artifacts and quality reports. Conventional-model fitting and held-out BP performance evaluation remain future work. |
| 2026-10-06 | Completed the classical feature-to-label study: 385 candidate pairs, 21 comparisons, preserved source/provenance, model refit on all 900 subjects and 401 submission predictions. Validation scores support selection only; no submission uploaded. |
| 2026-10-06 | Prepared portable aggregate report exports and reusable refit/checkpoint-verification entry points; recorded frozen split and external input checksums for GitHub reproduction. Historical run artifacts remain unchanged. |

## 8. Sources and local materials

- [Official BHI 2026 challenge page][conference]
- [Track 1 overview/evaluation][t1], [data][t1-data], [rules][t1-rules]
- [Track 2 overview/evaluation][t2], [data][t2-data], [rules][t2-rules]
- `Kaggle User Guide Track1&2.pdf` (two pages; reviewed 2026-10-02 in the earlier workspace; absent from this checkout)
- `data/bhi-2026-data-challenge-competition-track1` (initial structural audit complete). The `data/bhi-2026-data-challenge-competition-track2` is retained from the earlier workspace and is absent from this checkout.
- `reports/track1_data_profile.json`, [audit script](scripts/inspect_track1.py), `reports/track1_signal_example.png` and [plot script](scripts/plot_track1_signals.py)
- [Track 1 methods survey and reading list](references/TRACK1_METHODS_SURVEY.md)
- [Track 1 hardware/source-study preprint][t1-paper] and [Aurora-BP source study][t2-paper]
- [Embedded BP inference study][edge-paper], [NIST federated privacy analysis][fl-attacks], [NIST update protection][fl-protection], [ESH cuffless validation recommendations][validation]

[conference]: https://bhi.embs.org/2026/data-competition/
[t1]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track1
[t1-data]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track1/data
[t1-rules]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track1/rules
[t2]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track2
[t2-data]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track2/data
[t2-rules]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track2/rules
[t1-paper]: https://assets-eu.researchsquare.com/files/rs-9176759/v1_covered_15f30e26-e786-4174-aeee-fe2fbed96fa1.pdf
[t2-paper]: https://www.microsoft.com/en-us/research/wp-content/uploads/2022/07/A_Comparison_of_Wearable_Tonometry_Photoplethysmography_and_Electrocardiography_for_Cuffless_Measurement_of_Blood_Pressure_in_an_Ambulatory_Setting.pdf
[edge-paper]: https://pubmed.ncbi.nlm.nih.gov/42122397/
[fl-attacks]: https://www.nist.gov/blogs/cybersecurity-insights/privacy-attacks-federated-learning
[fl-protection]: https://www.nist.gov/blogs/cybersecurity-insights/protecting-model-updates-privacy-preserving-federated-learning
[validation]: https://pubmed.ncbi.nlm.nih.gov/37303198/
[pat-study]: https://www.nature.com/articles/s41598-021-01358-4
[ppg-contact]: https://pmc.ncbi.nlm.nih.gov/articles/PMC8706036/
