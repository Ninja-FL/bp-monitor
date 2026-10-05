# Methods for cuffless blood pressure estimation in Track 1

> Literature reviewed on 5 October 2026. Living research survey for the BHI 2026 Track 1 project.
> This is a targeted narrative survey, not an exhaustive systematic review. Published papers and preprints are distinguished. Recommendations are proposals; no model results in this document were produced by our team.

## Scope and main findings

The project predicts one systolic and diastolic blood pressure pair from a minute of multichannel wrist PPG, ECG and permitted metadata, without personal BP calibration. The local training release contains 900 participants and 3,620 recordings. It supplies cuff-derived scalar targets, not continuous arterial-pressure waveforms. See the [project overview][overview] and [data audit][audit].

The strongest practical starting points are **physiological features with regularised or boosted-tree regression**, and **compact convolutional waveform models with multimodal and demographic fusion**. A hybrid can then test whether these representations provide complementary information. Self-supervised learning and pretrained physiological encoders are an important frontier, subject to competition rules on external data and weights.

There is no defensible single worldwide accuracy ranking for this problem. Sensor location, reference measurement, BP range, personal calibration and participant overlap change the task substantially. A newer architecture or lower published MAE does not establish superiority for Track 1.

## How to compare the evidence

Record these distinctions before comparing any two results:

| Question | Why it matters for this project |
|---|---|
| Are test participants absent from every training and tuning stage? | New segments from familiar people test a different capability from generalisation to new people. |
| Is personal reference BP supplied at inference or used for fine-tuning? | A participant-held-out study can still use personal cuff calibration. Track 1 excludes it. |
| Does the paper call participant overlap “calibration-based”? | That terminology sometimes means a data split, rather than a deployable calibration procedure. |
| Is the input wrist PPG, finger PPG, ECG, tonometry or bioimpedance? | Hardware and measurement-site differences can dominate architectural improvements. |
| Are targets cuff snapshots or invasive arterial waveforms? | They provide different supervision and have different reference errors. |
| How broad is the BP distribution? | A restricted target range can yield a small MAE with little explanatory power. |
| Is the reported number MAE, RMSE, signed mean error or error SD? | These metrics cannot be interchanged. Small signed bias can coexist with large absolute error. |
| Is performance measured at rest, under perturbation or during daily life? | Good resting estimates do not establish BP-change tracking or ambulatory performance. |
| Are code, preprocessing and split definitions available? | Reproducibility determines how confidently we can transfer an idea. |

The most relevant evidence uses unseen participants, no personal reference BP, wrist signals and cuff targets. Closely controlled public-data benchmarks remain valuable for architecture comparison, but their absolute errors are not predictions of our competition score. Meeting a numerical error threshold alone is not equivalent to clinical device validation.

## What the supplied paper contributes

The [supplied March 2026 Research Square preprint][seed-local] is particularly useful because it studies multispectral wrist PPG and provides both non-calibrated and calibrated comparisons. Its full study and analysed subsets differ from the released Kaggle cohort.

Its analytical pipeline starts with **1,446 features** covering pulse morphology, derivatives, timing, spectral content, entropy, ECG and cross-channel information, together with contextual variables. Hierarchical channel and physiological-domain selection, stability selection and recursive feature elimination reduce this to **60 features**. It compares linear regression, random forests, support vector regression, AdaBoost and LightGBM against several neural architectures. The virtual/reconstructed channels described in the paper are derived features; they are not four additional raw channels in our download.

### Results relevant to the no-calibration task

The following are visually verified entries from Table 2, manuscript page 18 / PDF page 19. All numbers are **MAE in mmHg**.

| Model | Personal calibration in this table section | SBP MAE | DBP MAE |
|---|---|---:|---:|
| Linear regression | No | 12.70 | 8.78 |
| Random forest | No | 11.85 | 8.48 |
| Support vector regression | No | 12.17 | 8.45 |
| AdaBoost | No | 11.82 | **8.02** |
| LightGBM | No | **11.44** | 8.45 |
| BiLSTM | No | 12.76 | 8.22 |
| AdaBoost | Yes | **5.42** | **4.15** |

The calibrated AdaBoost result is the headline result. Its non-calibrated counterpart is the appropriate starting point for interpreting relevance to our task. The table supports taking boosting seriously; it does not prove that boosting will outperform a carefully tuned neural model on the competition release.

Table 3's related-work entries all carry individual or single-calibration labels. It is therefore not a ranking of strictly calibration-free methods. The main paper describes seated-rest evaluation, despite an “Ambulatory” label in that comparison table. Supplementary notes needed for exact feature definitions, calibration and some hyperparameters are absent from the supplied PDF. Its cohort accounting and reported runtime reduction also need the supplements before exact reproduction. These are reproducibility gaps, not reasons to discard the useful methodological ideas.

## Analytical approaches and model families

Architecture, representation and learning strategy are separate choices. For example, a CNN can be trained directly on BP labels, pretrained without BP labels, or used as one branch of a hybrid model.

| Family | What it does | Representative evidence | Proposed role in Track 1 |
|---|---|---|---|
| Physiological timing models | Relate PAT/PTT and pulse-wave propagation to pressure using fitted equations. | [Finnegan 2021][pat] | Interpretable timing features and simple comparators; avoid a universal PAT-to-BP conversion. |
| Engineered features and regression | Calculate pulse landmarks, widths, areas, derivatives, spectra and statistics; fit ridge, SVR, forests or boosting. | [Seed paper][seed-local]; [González 2023][benchmark2023] | High priority, especially with only 900 training participants. |
| Direct waveform CNNs | Learn local pulse patterns with temporal convolutions; residual or multiscale blocks expand context. | [González 2023][benchmark2023]; [Moulaeifard 2025][benchmark2025] | High priority: a compact 1D ResNet or Inception-style model. |
| CNN and recurrent models | Convolutions extract local patterns; LSTM/GRU layers model temporal dependence. | [Seed paper][seed-local]; [downloaded baseline][baseline] | Reproduce the provided CNN–BiLSTM as a controlled reference, not an assumed winner. |
| Attention and hybrid fusion | Combine learned waveforms, engineered features, modalities and metadata; attention can weight channels or intervals. | [HGCTNet 2024][hgct]; [Pixel Watch 2026 preprint][pixel] | High priority after separate feature and waveform models work. |
| Transformers and state-space models | Model longer sequences or patch relationships; state-space models offer alternatives to full attention. | [STP 2024][stp]; [Physio-Mamba 2026][mamba] | Secondary architecture experiments; require evidence of gains over compact CNNs. |
| Waveform reconstruction | Predict an entire arterial-pressure curve, then derive SBP/DBP. | [rU-Net 2025][runet]; [CSFM 2026][csfm] | Cannot reproduce the supervised task directly with Track 1's scalar cuff labels. Encoders may still be reusable. |
| Physics-informed models | Add constraints from arterial mechanics, flow equations or Windkessel models to learning. | [BP-DeepONet 2024][deeponet]; [Crandall 2026][bioz] | Research extension; check missing physical inputs, waveform supervision and calibration. |
| Feature-to-text LLM models | Turn physiological features and user context into prompts and tune a language model. | [Liu 2024][llm] | Low initial priority; published calibration and model size weaken the case for direct adoption. |

### Feature engineering that merits testing

Proposed feature groups are pulse timing and morphology, robust summaries across beats, first/second PPG derivatives, spectral shape, ECG-derived heart rate, ECG-to-PPG PAT, cross-channel agreement and signal-quality indicators. Summarise distributions across the recording rather than treating every detected beat as an independent labelled sample.

Preserve the physiological distinction between PAT and PTT. ECG-to-PPG delay includes pre-ejection time; nearby optical channels do not automatically define a known arterial transit path. Finnegan's human intervention study found substantially different timing-to-BP relationships across people, making individually fitted results inappropriate as evidence for a universal conversion. [Primary study][pat]

Feature selection, scaling and imputation must be fitted within each training fold. Selecting features once using all 900 participants would contaminate subsequent internal validation. Interpretation tools such as SHAP can help describe model reliance, but do not establish causal physiological mechanisms.

### Direct regression and fusion

For Track 1, direct SBP/DBP regression matches the available supervision. A practical proposed neural design is a shared or grouped PPG encoder, a separate ECG encoder, aggregation across clean intervals, and a small metadata branch. Compare simple concatenation against attention or conditioning only after establishing the simpler model.

HGCTNet is a relevant hybrid reference: engineered features guide attention over CNN/transformer representations, followed by fusion with demographics. Its accessible primary abstract does not establish the calibration and split details sufficiently for us to rank its reported accuracy. It is an architectural lead, not a verified no-calibration benchmark. [Primary abstract][hgct]

A U-Net producing a visually plausible pressure curve is not automatically more informative than scalar regression. Our labels cannot directly supervise its beat-by-beat shape, and matching the predicted maximum and minimum to a cuff pair leaves most of that waveform unconstrained. This is a limitation of the available supervision, not a general criticism of reconstruction methods.

## Learning methods at the current frontier

### Self-supervised learning and foundation encoders

Self-supervised learning first learns a representation using tasks derived from the signals themselves, such as reconstructing masked intervals or matching related views. BP-labelled training then teaches a small prediction head or fine-tunes the encoder. It may improve label efficiency, but useful generic representations are not guaranteed to preserve the information needed for BP.

**PaPaGei**, published at ICLR 2025, is an open CNN-based PPG foundation model, not an LLM. It uses large-scale pretraining and morphology-aware or participant-contrastive objectives. Its BP evaluations use participant-separated finger-PPG datasets and frozen representations with regression. The reported PaPaGei-S PPG-BP result, 14.39/8.71 mmHg SBP/DBP MAE, also shows why broad foundation-model success should not be equated with solved BP estimation. [Paper][papagei]; [official implementation][papagei-code]

**CSFM**, published in Nature Machine Intelligence in February 2026, learns multimodal ECG/PPG representations with masked modelling. Its BP reconstruction experiment explicitly shares participants between training and testing under a calibration-based protocol. Its subject-disjoint demographic experiments must not be mistaken for the BP evaluation. It is a useful pretraining design reference, but its BP result does not establish unseen-person Track 1 performance. [Paper][csfm]

**STP** applies transformer-based self-supervised transfer learning to PPG. The accessible publisher material reports subject-wise evaluation, but the complete adaptation/calibration protocol was not verified in this survey. Its transformation-based pretraining is worth studying; its numerical claims are not used here to rank models. [Publisher record][stp]

For our project, proposed options are pretraining solely within each allowed training fold, or testing a published encoder if external weights are explicitly permitted. Do not silently include internal validation people during self-supervised pretraining. External pretraining eligibility and provenance must be resolved before downloading or using weights for competition experiments.

### Multichannel and multimodal learning

The learning problem includes deciding which wavelengths, positions and intervals to trust. Candidate mechanisms include shared encoders, separate modality branches, channel attention, quality-weighted pooling and channel dropout. These are proposed design choices, not proven improvements for this release.

A 2026 Pixel Watch preprint uses separate dilated CNN ECG/PPG branches, fusion and demographic conditioning, evaluated with leave-one-person-out validation on 40 participants and 200 recordings. It is closely matched in application but remains preliminary. Its tabulated MAE, signed bias and SD require clarification about aggregation; the survey does not adopt its clinical-standard claims. [Preprint][pixel]

The multisite wrist study **3M-BPNet** provides another channel-selection lead, combining channel-weight optimisation and random forests with personal calibration. Its relevance is the sensor-selection idea; its calibrated small-cohort accuracy is not a Track 1 target. [Author-institution record][multisite]

### Learning to generalise across people and BP ranges

Domain-adversarial training tries to make a representation less informative about participant identity while retaining BP information. Curriculum learning changes the task during training, for example from coarse BP classification to regression. Liang and colleagues combine both with multichannel attention, using 180 participants and four-wavelength fingertip PPG under subject-separated evaluation; they report 14.2/6.4 mmHg SBP/DBP MAE. [BSN 2025 paper][curriculum]

This is a useful strategy to test, not an automatic remedy for overfitting. In our release, much of the target variation lies between people; suppressing every identity-related feature could also discard useful vascular information. Compare the BP objective alone with each added training component on the same folds.

**Robust optimization for PPG-based blood pressure estimation** combines a ConvTransformer with Time-CutMix and a group-aware objective addressing imbalanced BP distributions. It motivates checking errors across BP ranges. Full participant-split details were not verified from the accessible publisher text, so no accuracy ranking is inferred. [Lim 2025][robust]

Reweighting rare BP ranges may improve tail errors while worsening the competition's record-averaged score. Treat this as an explicit trade-off. Never use hidden test labels or their distribution to construct weights.

### State-space and physics-informed models

**Physio-Mamba**, an ICASSP 2026 paper, combines PPG and its second derivative with bidirectional state-space modelling and a pressure-dynamics loss for full ABP reconstruction. The publisher abstract reports subject-independent and cross-dataset experiments. Detailed numeric/protocol replication remains unverified here. Its APG input means acceleration photoplethysmogram, not the wrist accelerometer. Track 1 does not provide its required pressure-waveform supervision. [Publisher abstract][mamba]

**BP-DeepONet** constrains predicted pressure and flow using arterial equations and Windkessel boundary conditions. The inspected 2024 preprint uses the first 15% of each test participant's recording for personal calibration. This prevents treating its clinical experiment as a no-calibration benchmark. [Full methods][deeponet]

The 2026 **signal-tagged physics-informed neural network** study links bioimpedance to hemodynamics and evaluates a custom BioZ watch. It is an important adjacent direction, but BioZ is absent from Track 1. Its main population-model figures also exclude the separate test-exclusive participants; detailed unseen-person evidence should not be inferred from those plots. [Crandall 2026][bioz]

### Personalisation, federated training and LLMs

Personal calibration and labelled fine-tuning can improve prediction but change the task. Federated learning changes where training occurs and what is exchanged; it does not itself define the representation or solve missing cuff labels. These remain separate application research directions, rather than the first experiments for this competition.

The LLM paper cited by the seed converts 31 engineered ECG/PPG features and context into prompts and tunes models including Llama3-8B. Crucially, its final output blends **30% model prediction with 70% individual basal cuff BP**. Its reported result therefore does not establish calibration-free LLM superiority. A numerical feature regressor should be compared before accepting the cost of an LLM. [Original methods][llm]

## Benchmark evidence that changes how we interpret progress

| Study | Verified contribution | Consequence for Track 1 |
|---|---|---|
| González et al., Scientific Data, 2023 | Compares 11 methods across four datasets. Feature-based SVR/LightGBM remain competitive, while ResNet and U-Net are strong in their respective direct-regression/reconstruction categories. Participant identity is unavailable in its UCI source, limiting verification of subject independence there. | Maintain both feature and waveform branches; these rankings are specific to the benchmark. |
| PulseDB, 2023 | Cleaned ECG, finger PPG and invasive ABP from 5,361 people; distinguishes participant-overlapping and participant-disjoint evaluation. Its ResNet example illustrates improving familiar-person performance while unseen-person generalisation deteriorates. | Split by person and select training duration using held-out people. Segments are not independent participants. |
| Moulaeifard et al., 2025 final publication | Table 3's matched XResNet1d101 rows give 9.43/5.98 MAE with overlapping participants versus 13.97/8.51 without overlap. Inception1D reaches 13.71/8.27 in the latter setting. | The split can matter more than architecture. Neither XResNet nor S4 is a universal winner; these are clinical finger-PPG results. |
| Aurora, Mieloszyk et al., 2022 | In 1,125 adults, optical features added only marginal benefit over a strong calibrated baseline; ridge was competitive with more complex regressors. The baseline includes personal cuff BP and time of day. | Test incremental signal value over our legal metadata-only baseline. Do not import Aurora's calibrated baseline into Track 1. |
| Weber-Boisvert et al., 2023 | Morphological feature associations and SVR performance do not reliably transfer between two clinical PPG datasets. | Physiology-inspired features still require validation in the target sensor/population domain. |
| NBPDB benchmark, 2026 preprint | Restricts SBP to 90–130, DBP to 60–85 and BMI to 18.5–25. A calibration-free Inception+metadata row gives 6.34/4.34 MAE, but DBP R² is 0.00. | A low MAE on a narrow distribution is not sufficient evidence of useful general BP estimation. |

Sources: [González][benchmark2023], [PulseDB][pulsedb], [Moulaeifard final paper][benchmark2025], [Aurora][aurora], [cross-dataset feature study][domainshift], [NBPDB][nbpdb]. Use the detailed 2025 benchmark table for the matched numerical comparison above; its rounded abstract and earlier preprint differ.

## Proposed experiments for the two researcher team

These priorities are a synthesis for our data and constraints, not decisions already accepted by the team.

### Shared evaluation foundation

Use fixed participant-disjoint development folds drawn from official training subjects. Fit preprocessing, feature selection and model selection within those folds. All crops from one recording and all recordings from one participant stay together. Aggregate crop/beat outputs to one prediction per recording before calculating the official metric.

Report **0.6 × SBP MAE + 0.4 × DBP MAE**, its two components, signed bias, error SD and subgroup/range errors. Confidence intervals should account for repeated records from the same participant. Validation error differences need consistency across people/folds; a single best seed is weak evidence.

Maintain a constant predictor and metadata-only models as references. Compare signal-only against signal-plus-metadata models to establish incremental signal information. Optimise losses in mmHg or account explicitly for differing target normalisation scales. Do not label the download's default unlabelled test dataset as a usable validation set.

### Researcher A and Researcher B

| Stage | Researcher A | Researcher B | Joint decision |
|---|---|---|---|
| Foundation | Signal-quality checks and a small interpretable feature set; ridge/SVR/boosting comparisons. | Reproduce the supplied CNN–BiLSTM with proper development folds; compare a compact residual CNN. | Verify identical targets, folds and record-level scoring. |
| Representation comparison | Expand morphology/PAT/cross-channel features only when held-out results justify it. | Compare PPG-only, PPG+ECG and metadata fusion; consider pretrained embeddings only if eligible. | Identify complementary errors and robust subgroup performance. |
| Integration | Supply stable features and quality measures to a hybrid model. | Fuse engineered features with learned representations; test simple aggregation before complex attention. | Evaluate a blend or hybrid using held-out predictions. |
| Application study | Evaluate channel reduction and feature-extraction cost. | Evaluate model compression and actual-device inference cost. | Choose an accuracy/resource trade-off, with the competition score remaining explicit. |

The first shortlist is therefore **feature boosting**, **compact multichannel CNN**, **the supplied CNN–BiLSTM**, and **a feature/waveform hybrid**. A self-supervised encoder is the next conditional candidate. Transformers, state-space models, elaborate physical models and LLMs should earn their extra complexity in controlled comparisons.

For local inference, measure preprocessing plus model latency, memory and energy on the intended device. Parameter count alone does not capture the cost of extracting hundreds of features or retaining a minute of signals. A bidirectional or whole-window model can still run on-device, but requires the complete input window before producing its output.

## Reading order and unresolved evidence

Start with the seed paper's **Table 2 and methods**, then González's benchmark, the final 2025 generalisation benchmark and PulseDB. Next read HGCTNet for hybrid fusion and PaPaGei for representation learning. Use Aurora and the cross-dataset feature paper to challenge assumptions about what signals add.

Before implementation beyond the baseline, resolve:

- The seed paper's supplementary feature definitions and exact calibration/selection procedures.
- External-data and pretrained-weight eligibility under the current competition rules.
- Complete calibration and participant-split details for HGCTNet, STP and the robust-optimisation study.
- Whether rU-Net's labelled adaptation uses labels from evaluated individuals or a separate adaptation cohort. Its accessible abstract alone does not resolve this.
- The Pixel Watch preprint's metric aggregation/reporting details.
- Actual signal synchronisation, quality, and feature stability in our local release.

No single paper in this survey establishes the best model for the released Track 1 dataset. The proposed experiment sequence is designed to determine that empirically.

## Primary references

1. Zhang et al. **Equitable and Interpretable Cuffless Blood Pressure Monitoring Using Distributed Wearable Spectral Sensors in a Multi-Cohort Trial**. Research Square preprint, 2026. [Supplied PDF][seed-local]; [DOI][seed-web].
2. González, Hsieh and Chen. **A benchmark for machine-learning based non-invasive blood pressure estimation using photoplethysmogram**. Scientific Data, 2023. [Article][benchmark2023].
3. Wang et al. **PulseDB: A large, cleaned dataset based on MIMIC-III and VitalDB for benchmarking cuff-less blood pressure estimation methods**. Frontiers in Digital Health, 2023. [Article][pulsedb].
4. Moulaeifard, Charlton and Strodthoff. **Generalizable deep learning for photoplethysmography-based blood pressure estimation—A benchmarking study**. Machine Learning: Health, 2025; DOI 10.1088/3049-477X/ae01a8. [Final paper][benchmark2025].
5. Mieloszyk et al. **A Comparison of Wearable Tonometry, Photoplethysmography, and Electrocardiography for Cuffless Measurement of Blood Pressure in an Ambulatory Setting**. IEEE JBHI, 2022. [Author-hosted paper][aurora].
6. Weber-Boisvert, Gosselin and Sandberg. **Intensive care photoplethysmogram datasets and machine-learning for blood pressure estimation: Generalization not guarantied**. Frontiers in Physiology, 2023. [Article][domainshift].
7. Finnegan et al. **Pulse arrival time as a surrogate of blood pressure**. Scientific Reports, 2021. [Article][pat].
8. **HGCTNet: Handcrafted Feature-Guided CNN and Transformer Network for Wearable Cuffless Blood Pressure Measurement**. IEEE JBHI, 2024. [Primary abstract][hgct].
9. Pillai et al. **PaPaGei: Open Foundation Models for Optical Physiological Signals**. ICLR, 2025. [Paper][papagei]; [code and models][papagei-code].
10. Gu et al. **Cardiac health assessment across scenarios and devices using a multimodal foundation model pretrained on data from 1.7 million individuals**. Nature Machine Intelligence, 2026. [Article][csfm].
11. Ma et al. **STP: Self-supervised transfer learning based on transformer for noninvasive blood pressure estimation using photoplethysmography**. Expert Systems with Applications, 2024. [Publisher][stp].
12. Lim et al. **Robust optimization for PPG-based blood pressure estimation**. Biomedical Signal Processing and Control, 2025. [Publisher][robust].
13. Liang et al. **Generalizable Blood Pressure Estimation from Multi-Wavelength PPG Using Curriculum-Adversarial Learning**. IEEE BSN, 2025. [Full paper][curriculum].
14. Kim and Kim. **Physio-Mamba: Physiologically-Guided Mamba Network for Continuous Calibration-Free ABP Reconstruction from PPG**. ICASSP, 2026. [Publisher abstract][mamba].
15. Li, Tai and Chan. **BP-DeepONet: A new method for cuffless blood pressure estimation using the physcis-informed DeepONet**. Inspected arXiv preprint version, 2024. [Full methods][deeponet].
16. Crandall et al. **Cuffless hemodynamic monitoring with physics-informed machine learning models**. Nature Communications, 2026. [Article][bioz].
17. Liu et al. **Large Language Models for Cuffless Blood Pressure Measurement From Wearable Biosignals**. Inspected arXiv manuscript, 2024. [Full paper][llm].
18. **Calibration-Free Cuffless Blood Pressure Estimation Using Multimodal ECG-PPG Fusion on a Google Pixel Watch**. Preprint, August 2026. [Record and paper][pixel].
19. Mathew et al. **Benchmarking and Enhancing PPG-Based Cuffless Blood Pressure Estimation Methods**. Inspected preprint, February 2026. [Full paper][nbpdb].
20. Chen et al. **rU-Net, Multi-Scale Feature Fusion and Transfer Learning: Unlocking the Potential of Cuffless Blood Pressure Monitoring With PPG and ECG**. IEEE JBHI, 2025; online record 2024. [Primary abstract][runet].
21. **Utilizing Multi-PPG-Sensor Site Information in a Localized Wrist Area for Improving Cuffless Blood Pressure Estimation**. Online 2025 / issue 2026. [Author-institution record][multisite].

[overview]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/PROJECT_OVERVIEW.md
[audit]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/reports/track1_data_profile.json
[baseline]: /Users/jimmyshi/Documents/MyRepos/bp-monitor/data/bhi-2026-data-challenge-competition-track1/Baseline.py
[seed-local]: </Users/jimmyshi/Documents/MyRepos/bp-monitor/references/Equitable and Interpretable Cuffless Blood Pressure Monitoring Using Distributed Wearable Spectral Sensors in a Multi-Cohort Trial.pdf>
[seed-web]: https://doi.org/10.21203/rs.3.rs-9176759/v1
[benchmark2023]: https://www.nature.com/articles/s41597-023-02020-6
[pulsedb]: https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2022.1090854/full
[benchmark2025]: https://api.repository.cam.ac.uk/server/api/core/bitstreams/44b3ba9f-e4e5-4bff-b0ef-5c137c8dc143/content
[aurora]: https://www.microsoft.com/en-us/research/wp-content/uploads/2022/07/A_Comparison_of_Wearable_Tonometry_Photoplethysmography_and_Electrocardiography_for_Cuffless_Measurement_of_Blood_Pressure_in_an_Ambulatory_Setting.pdf
[domainshift]: https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2023.1126957/full
[pat]: https://www.nature.com/articles/s41598-021-01358-4
[hgct]: https://pubmed.ncbi.nlm.nih.gov/38687656/
[papagei]: https://proceedings.iclr.cc/paper_files/paper/2025/file/7871f51d332c8661cc729539d7987b21-Paper-Conference.pdf
[papagei-code]: https://github.com/nokia-bell-labs/papagei-foundation-model
[csfm]: https://www.nature.com/articles/s42256-026-01180-5
[stp]: https://www.sciencedirect.com/science/article/pii/S0957417424006754
[robust]: https://www.sciencedirect.com/science/article/pii/S1746809425000965
[curriculum]: https://arxiv.org/html/2509.12518v1
[mamba]: https://ieeexplore.ieee.org/abstract/document/11463566
[deeponet]: https://arxiv.org/html/2402.18886v1
[bioz]: https://www.nature.com/articles/s41467-026-72693-1
[llm]: https://arxiv.org/html/2406.18069v2
[pixel]: https://arxiv.org/abs/2608.26325
[nbpdb]: https://arxiv.org/html/2602.04725v1
[runet]: https://pubmed.ncbi.nlm.nih.gov/39423074/
[multisite]: https://research.cuhk.edu.hk/en/publications/utilizing-multi-ppg-sensor-site-information-in-a-localized-wrist-/
