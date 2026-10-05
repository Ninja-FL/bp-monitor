# BHI 2026 Cuffless Blood Pressure Project

> Living project overview, decision record and progress tracker.
> Last updated: **2026-10-05** (Europe/London).
> Competition information reflects sources reviewed on 1-2 October 2026, with the conference page and Track 1 source study revisited on 5 October; recheck rules before submission.

## 1. Purpose and current status

Develop and evaluate an AI model for **Track 1** of the BHI 2026 Kaggle competitions, selected by the team on 5 October 2026. Track 2 material is retained as background; it is outside the active project scope.

| Item | Current position |
|---|---|
| Team | Two researchers; collaboration planning assumes equal skills and computing resources. |
| Selected competition | **Track 1 — confirmed 2026-10-05.** |
| Phase | Data understanding, literature review and experimental planning. Initial structural audit and methods survey complete. |
| Materials available | Both dataset archives and extracted directories are present locally, with official baseline scripts, loaders and sample submissions. A participant guide is also present. |
| Experimental status | All 1,000 Track 1 MAT files structurally audited. The `bp-monitor` Conda environment passed real-data GPU compatibility checks. A baseline runner with progress, logging and checkpoints is implemented; only bounded verification runs have been performed, with no full baseline result or submitted entry. Full physiological signal-quality assessment remains open. |
| Application interests | Private, efficient, offline BP estimation; possible collaborative training on personal devices. |
| Proposed priority | Establish reliable predictive performance and reproducibility, then investigate compact local inference. Federated training is a possible later research extension. |

**Status convention:** “Confirmed” records an explicit team decision or verified observation. “Proposed” records a recommendation that the team has not yet adopted. “Open” identifies an unresolved question.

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

Artifacts: [aggregate audit report][t1-profile], [reproducible audit script][t1-audit-script], [example waveform figure][t1-signal-figure], [figure script][t1-plot-script]. Original competition files were not modified. No model was trained during this inspection.

## 3. Judging, deliverables and unresolved requirements

### 3.1 What is explicitly rewarded

- Predictive error determines the published leaderboard scores.
- Awards also require reproducibility, code and data-compliance reviews. [Track 1 rules][t1-rules], [Track 2 rules][t2-rules]
- The conference requests a 4-7-page report and finalist preprocessing, training and inference code with reproduction instructions. It mentions qualitative and quantitative evaluation without publishing a detailed qualitative weighting. [Conference requirements][conference]
- No explicit efficiency score, latency/energy/memory budget, or bonus for on-device or federated execution was found in the reviewed public materials. Efficiency may strengthen the research contribution; a formal judging advantage remains unconfirmed.
- The local participant guide describes joining and submitting, including the package name `TeamID_TeamName_v{Version}.zip`. It supplies no additional efficiency rubric. Confirm the live upload procedure before submission. [Local participant guide][guide]

The public conference timeline lists registration through **11 October 2026**, predictions/reports by **31 October**, finalist notification on **10 November**, reproduction packages by **15 November**, and presentations/awards on **14 December**. Verify exact cut-off times on Kaggle; plan to finish before the final day. [Timeline][conference]

### 3.2 Rules affecting experiments and future applications

The reviewed Kaggle rules require reproducible use of official training data, prohibit leakage and unapproved external data, and require internet-disabled submitted notebooks. They also restrict challenge data to research, excluding diagnostic use, commercial product development, redistribution and re-identification. Future product work must not assume these datasets are licensed for deployment development. [Track 1 rules][t1-rules], [Track 2 rules][t2-rules]

| Open issue | Evidence and interim approach |
|---|---|
| Track 2 daytime boundary | Evaluation says 08:00-20:00; the data page describes daytime acquisition through 22:00. Both give nighttime as 22:00-08:00. Obtain clarification on 20:00-22:00 before finalising the scorer. |
| Track 2 validation-label use | The data page describes validation labels for tuning, while the rules prohibit designated validation/test labels for training or tuning. Pending clarification, develop and tune using subject-held-out folds created only from official training data. |
| Final award criteria | Qualitative judging is mentioned, but its effect on award placement and any efficiency credit are unspecified. |
| Submission procedure | Reconcile the guide's ZIP packaging instruction with current Kaggle upload requirements and required report/code contents. |

Sources: [Track 2 overview][t2], [data][t2-data], [rules][t2-rules], [conference][conference], [local guide][guide]. The guide's illustrative screenshots are not authoritative evidence of current deadlines or dataset versions.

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

The [Track 1 methods survey][methods-survey] (5 October 2026) supports this complementary approach. It compares analytical features, boosting, temporal CNNs, recurrent models, hybrid attention, self-supervised encoders and newer physical/state-space approaches, while separating calibration and participant-split protocols. The proposed first shortlist is feature boosting, a compact multichannel CNN, the supplied CNN–BiLSTM and a feature/waveform hybrid. External pretrained weights remain conditional on competition eligibility. These are research proposals, not a selected final model or reported project results.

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
| Initial Track 1 methods survey | Complete | [Survey and primary references][methods-survey]; evidence gaps and a proposed experiment sequence recorded. |
| Establish a compliant baseline | Runner implemented; full experiment pending | [Runner](scripts/run_track1_baseline.py) and [usage](scripts/README.md). Preserves supplied full-training defaults; optional subject-held-out validation refits target statistics on fitting subjects only. |
| Freeze internal evaluation protocol | Open | Subject-held-out folds from permitted training data; verified scorer. |
| Run comparative experiments | No results recorded | Use the run register below. |
| Select and independently reproduce final model | Pending | Requires experimental evidence. |
| Complete report and submission | Pending | Verify current requirements and exact deadlines. |

### 6.2 Decision log

| Recorded date | Decision / proposal | Status |
|---|---|---|
| 2026-10-02 | Two researchers will collaborate on one competition, not split across both. | Confirmed scope |
| 2026-10-02 | Select Track 1 or Track 2. | Resolved 2026-10-05 |
| 2026-10-02 | Start with complementary feature-based and waveform models for the selected track. | Proposed |
| 2026-10-02 | Prioritise predictive validation, then compact local inference; defer federated training unless made an explicit research objective. | Proposed |
| 2026-10-05 | Focus the project on Track 1. Retain Track 2 notes as background only. | Confirmed team decision |
| 2026-10-05 | Compare engineered-feature boosting and compact waveform models before hybrid fusion; consider self-supervised encoders if eligible. | Proposed, supported by literature survey |

### 6.3 Experiment register

No full modelling experiments recorded yet. Environment/runner smoke checks are engineering verification, not performance results. Add one row per completed or abandoned experiment; link detailed artifacts rather than embedding logs here. The runner saves per-run configuration, sources, environment, subject splits, batch/epoch metrics, checkpoints and predictions under `runs/`.

| Run ID | Track / owner | Hypothesis / model | Split / seed | Official error and components | Resources | Artifacts / outcome |
|---|---|---|---|---|---|---|

### 6.4 Immediate next actions

- [x] Select the track: Track 1, confirmed 2026-10-05.
- [ ] Select the candidate collaboration plan and assign named owners.
- [ ] Confirm team registration and access for the selected competition.
- [ ] Resolve Track 1 submission and final judging requirements; archived Track 2 questions are outside current scope.
- [x] Audit Track 1 file structure, labels, signal shapes and official baseline/loader defaults.
- [x] Survey relevant analytical and learning methods, separating calibrated results from unseen-participant evaluation.
- [ ] Agree the first model shortlist and obtain missing methodological supplements or external-pretraining clarification where needed.
- [ ] Assess signal quality, synchronization and physical-unit metadata; review zero acceleration and unusual demographic values without silently correcting them.
- [ ] Run the baseline using subject-held-out folds from permitted training data. Document changes to the supplied setup and label the result as an adapted baseline rather than an exact reproduction when appropriate.
- [ ] Agree on development folds, experiment budgets and criteria for promoting candidates.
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

## 8. Sources and local materials

- [Official BHI 2026 challenge page][conference]
- [Track 1 overview/evaluation][t1], [data][t1-data], [rules][t1-rules]
- [Track 2 overview/evaluation][t2], [data][t2-data], [rules][t2-rules]
- [Local Kaggle participant guide][guide] (two pages; reviewed 2026-10-02)
- [Local Track 1 files][local-t1] (initial structural audit complete) and [local Track 2 files][local-t2] (presence checked; contents not fully audited)
- [Track 1 aggregate audit][t1-profile], [audit script][t1-audit-script], [signal figure][t1-signal-figure] and [plot script][t1-plot-script]
- [Track 1 methods survey and reading list][methods-survey]
- [Track 1 hardware/source-study preprint][t1-paper] and [Aurora-BP source study][t2-paper]
- [Embedded BP inference study][edge-paper], [NIST federated privacy analysis][fl-attacks], [NIST update protection][fl-protection], [ESH cuffless validation recommendations][validation]

[conference]: https://bhi.embs.org/2026/data-competition/
[t1]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track1
[t1-data]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track1/data
[t1-rules]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track1/rules
[t2]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track2
[t2-data]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track2/data
[t2-rules]: https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track2/rules
[guide]: </Users/jimmyshi/Documents/MyRepos/bp-monitor/Kaggle User Guide Track1&2.pdf>
[local-t1]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/data/bhi-2026-data-challenge-competition-track1
[local-t2]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/data/bhi-2026-data-challenge-competition-track2
[t1-paper]: https://assets-eu.researchsquare.com/files/rs-9176759/v1_covered_15f30e26-e786-4174-aeee-fe2fbed96fa1.pdf
[t2-paper]: https://www.microsoft.com/en-us/research/wp-content/uploads/2022/07/A_Comparison_of_Wearable_Tonometry_Photoplethysmography_and_Electrocardiography_for_Cuffless_Measurement_of_Blood_Pressure_in_an_Ambulatory_Setting.pdf
[edge-paper]: https://pubmed.ncbi.nlm.nih.gov/42122397/
[fl-attacks]: https://www.nist.gov/blogs/cybersecurity-insights/privacy-attacks-federated-learning
[fl-protection]: https://www.nist.gov/blogs/cybersecurity-insights/protecting-model-updates-privacy-preserving-federated-learning
[validation]: https://pubmed.ncbi.nlm.nih.gov/37303198/
[pat-study]: https://www.nature.com/articles/s41598-021-01358-4
[ppg-contact]: https://pmc.ncbi.nlm.nih.gov/articles/PMC8706036/
[t1-profile]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/reports/track1_data_profile.json
[t1-audit-script]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/scripts/inspect_track1.py
[t1-signal-figure]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/reports/track1_signal_example.png
[t1-plot-script]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/scripts/plot_track1_signals.py
[methods-survey]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/references/TRACK1_METHODS_SURVEY.md
