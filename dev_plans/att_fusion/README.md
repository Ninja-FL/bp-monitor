# Attention-based fusion development guide

## Purpose and current status

This is the living method specification, milestone roadmap, implementation
contract, and progress index for **attention-based fusion (`att_fusion`)** in
the BHI Track 1 blood-pressure project. The first research direction is to let
ECG and PPG interact through local temporal tokens before global pooling.
The next exploration retains individual heartbeats and applies attention across
their embeddings, instead of first averaging the beats into a template.

Keep four things distinct throughout development: verified implementation facts,
completed experimental evidence, proposed designs, and the evidence still needed
to assess those designs. This guide governs the work; detailed protocols,
commands, results, and interpretation belong in linked milestone records.

| Field | Current value |
|---|---|
| Method family | Attention-based fusion, `att_fusion` |
| First candidate working name | Temporal patch attention fusion, `temporal_patch_v1` |
| Next exploration working name | Beat-sequence attention fusion, `beat_sequence_v1` |
| Task | Recording-level SBP and DBP regression |
| Historical neural reference | Pinned upstream four-branch FusionNet with global tokens |
| Development population | 720 training subjects / 2,896 recordings; 180 validation subjects / 724 recordings |
| Competition test | 401 recordings; reference BP unavailable locally |
| Environment | Existing `bp-monitor` environment |
| Current status | Updated-LightGBM/Mean-Beats saved-prediction baseline complete: selected neural weight 0.5, standard validation weighted MAE 6.3264, three verified 401-row submissions; zero new fits. M6 and all earlier results remain intact |
| Immediate next milestone | Review the new baseline report and local submissions; any further tuning or model-training integration needs a separately scoped experiment |
| Completed follow-up | M5 compared CLS-only and CLS-plus-global readouts in both token designs |
| Last updated | 2026-10-19 |

`att_fusion` is a family name, not a claim that attention is new to this project.
The upstream reference already uses attention. Variant names must state what
changes, such as global versus temporal tokens. In the first protocol,
"patch tokens" means overlapping local CNN features; it does not mean splitting
an existing 64-dimensional global embedding into pieces.

## Contents

- [Research question and expected outcome](#research-question-and-expected-outcome)
- [Established foundation and evidence](#established-foundation-and-evidence)
- [Signal and representation contract](#signal-and-representation-contract)
- [First experiment frozen at M1](#first-experiment-frozen-at-m1)
- [Scope and implementation principles](#scope-and-implementation-principles)
- [Milestone roadmap](#milestone-roadmap)
- [CLS-only readout study](#cls-only-readout-study)
- [Individual-beat sequence exploration](#individual-beat-sequence-exploration)
- [Evaluation and reporting](#evaluation-and-reporting)
- [Code and artifact organization](#code-and-artifact-organization)
- [Risks and interpretation](#risks-and-interpretation)
- [Progress ledger](#progress-ledger)
- [Detailed development records](#detailed-development-records)
- [Decision log](#decision-log)
- [Maintaining this guide](#maintaining-this-guide)
- [Immediate next action](#immediate-next-action)

## Research question and expected outcome

**Does retaining temporally ordered ECG and PPG features until after attention
fusion improve BP prediction compared with fusing one global vector per branch?**

The hypothesis is that local tokens make pulse shape and relative ECG–PPG timing
more accessible to fusion. Global embeddings can already encode useful temporal
patterns, and the upstream ECG/timing encoder already processes ECG and PPG
together. The proposed benefit is therefore more explicit temporal interaction,
not the introduction of timing information into an otherwise timing-free model.

A useful outcome is a reproducible answer under the fixed development split,
including a negative or inconclusive result. Scientific success requires a
credible gain over a matched global-token control, with seed variation, model
size, training cost, input differences, and selection history reported. Beating
only the historical model after changing several components cannot establish
that temporal tokens caused the improvement.

The validation set has already supported other method-development decisions.
Results from this exploration remain **development-selection evidence**. They
are not an independent estimate of the selected method's generalization.

## Established foundation and evidence

The existing reproduction uses upstream commit
`f6b0c58c47bd7a958dab013472b2908128d65020`. Its implementation and completed
artifacts remain the reference, with no retrospective changes:

- [Upstream reproduction and commands](../../docs/methods/hybrid_upstream_holdout_v1.md)
- [Aggregate results and acceptance evidence](../../docs/methods/hybrid_upstream_holdout_v1.results.json)
- [Pinned upstream source identity](../../src/bp_monitor_hybrid/upstream/manifest.json)
- [Upstream waveform encoders and FusionNet](../../src/bp_monitor_hybrid/upstream/03_train_fusion.py)
- [Frozen subject and recording assignments](../../reproducibility/track1/subject_holdout_80_20_seed42.json)
- [Original method reports](../../docs/results/track1/README.md)

The historical run is `20261012_holdout_v1` under
`results/track1/hybrid_upstream/`. It completed extraction, development fitting,
blend selection, full-data refitting, and saved-model prediction verification.
Its validation results on the same 724 recordings are:

| Historical output | Weighted MAE, mmHg | Role in this exploration |
|---|---:|---|
| FusionNet, raw recording predictions | 6.9553 | Main historical neural anchor |
| Upstream LightGBM, raw predictions | 6.8137 | Separate model reference |
| Selected neural/LightGBM blend, raw predictions | 6.7702 | Later pipeline comparison |
| Blend after subject averaging and round correction | 6.5876 | Separate postprocessed comparison |

These are not patch-model results or competition-test scores. The historical
reproduction selected only its blend weight on validation. This exploration
will also make neural-design choices; record that expanded validation use
explicitly instead of describing it as the same blend-only experiment.

Related research supports feasibility, with different evidential limits:

- [PatchTST, ICLR 2023](https://arxiv.org/abs/2211.14730) motivates local temporal
  patches, but studies forecasting with channel-independent processing.
- [Two-modality PatchTST for personalized BP, ICASSP 2024](https://research.samsung.com/research-papers/End-to-End-Personalized-Cuff-less-Blood-Pressure-Monitoring-using-ECG-and-PPG-Signals)
  applies patch-based modeling to ECG and PPG; subject-specific fine-tuning
  differs from our held-out-subject evaluation.
- [Tóth et al., 2025](https://arxiv.org/html/2502.17460v1) applies temporal
  patches and within/across-channel attention to ECG–PPG BP estimation. The
  inspected manuscript does not clearly establish subject-exclusive splits.
- [PhysioCAT, August 2026 preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7227883)
  proposes delay-constrained ECG–PPG patch attention. The accessible abstract
  supports considering timing-aware fusion; a fixed physiological delay mask
  is not adopted by this guide.

None of these studies demonstrates the proposed change on our dataset and split.

## Signal and representation contract

### Terms used here

| Term | Meaning in this project |
|---|---|
| ECG | Recorded electrical activity of the heart |
| R-peak | ECG landmark used as a heartbeat timestamp |
| PPG | Optical waveform related to peripheral blood-volume changes |
| Upstroke | Steeply rising region of a PPG pulse |
| Template | Waveform obtained by averaging consistently aligned heartbeat snippets |
| Global token | One learned vector summarizing a whole branch input |
| Temporal token | Learned features associated with a local position in a template |

Templates are signal-processing outputs, not learned embeddings. R-alignment
gives ECG and PPG a shared time origin; it must preserve the later PPG rise.
It does not shift the PPG upstroke onto the R-peak, and it assumes synchronized
source recordings. Template averaging retains typical within-beat shape and
timing while smoothing beat-to-beat variation.

### Existing cached views

Each recording has five views: one whole-minute template and four quarter-minute
templates. Every view contains 120 samples at 100 Hz, spanning 1.2 seconds.

| Cached input | Channels per view | Time reference |
|---|---:|---|
| `ppg` | 16: four wavelengths at four sites | Reference PPG upstroke, −0.3 to +0.9 seconds |
| `ecg` | ECG plus four site-averaged PPG wavelengths | Shared ECG R-peak, −0.2 to +1.0 seconds |
| `acc` | Three acceleration axes | ECG R-peak, −0.2 to +1.0 seconds |

In `ecg`, channel order is ECG, infrared PPG, red PPG, green PPG, blue PPG.
Each PPG wavelength averages four sensor sites. These five channels share the
same R-centered crops, retained beats, averaging, quarter selection, and
whole-minute fallback. The upstream method creates them; the official loader
provides the original recordings. See the
[reference extractor](../../src/bp_monitor_hybrid/upstream/01_extract.py).

The M1 cache-reuse contract is to select one view of this combined five-channel
array, then split it into one ECG channel and four R-aligned PPG channels.
Splitting into separate dictionary entries before the existing sampler would
allow independent view choices and break the intended pairing. Amplitude
normalization must preserve temporal positions and retain its documented
ECG-versus-PPG behavior.

The paired streams depend on usable R-peak extraction, including upstream's
PPG-guided fallback. If no usable R reference exists, both require explicit
missing-input handling. Keeping the original 16-channel PPG morphology branch
can retain PPG information when the paired streams are unavailable.

The original 16-channel PPG template has a different anchor and beat-selection
path. Equal indices across it and the R-aligned inputs are not the same cardiac
time. Exact 16-channel R-aligned templates require new extraction from raw
signals and a new cache identity; they cannot be recovered by shifting the
existing averaged templates.

### Temporal features already available in the CNN

The current PPG/ECG CNN produces a `96 × 30` feature map before temporal
mean/max pooling. Retaining its 30 positions and projecting each 96-dimensional
vector to 64 dimensions would produce `30 × 64` temporal tokens. Neighboring
positions are spaced about 40 ms apart and summarize overlapping regions;
40 ms is their spacing, not their receptive-field duration.

Add temporal-position information and distinct stream identities before fusion.
A shared time reference permits attention across different positions; it does
not require ECG and PPG tokens to attend only to equal indices.

The existing attention head concatenates the updated CLS vector with original
global branch vectors. With one Transformer layer, CLS does not read that
layer's already-updated patch outputs. A temporal variant therefore needs an
explicit readout decision: for example, two layers with CLS, or pooling updated
tokens after one layer. Depth and readout changes must also be represented in
the matched comparison.

## First experiment frozen at M1

The [M1 protocol and audit](01_protocol_and_alignment.md) and
[versioned configuration](../../configs/methods/att_fusion/temporal_patch_v1.yaml)
freeze the first bounded comparison. Its input adapter is implemented at M2
and both models at M3. M3 uses short training-only correctness fits; the full
six-fit development comparison is completed and independently verified in M4.

| Choice | Frozen decision |
|---|---|
| Paired waveforms | Cached ECG1 and jointly R-aligned PPG4; split after shared view sampling and noise |
| Context inputs | Same global PPG16, tabular309 and ACC3-plus-seven-scalars streams in both models |
| Local representation | Same per-position 96→64 projection and fixed shared sinusoidal positions in both models |
| Matched difference | Global control averages 30 position-encoded tokens before attention; temporal candidate retains all 30 per paired stream |
| Fusion and readout | Two attention layers; updated CLS plus identical five global summaries; sequence lengths 6 versus 64 |
| Capacity | 417,218 trainable parameters each, confirmed by M3 instantiation |
| Training | Six fits: two variants × seeds 0/1/2; eight fixed epochs, final checkpoints, matched augmentation draws |
| Targets | Training-only centering and common scale 12 |
| Primary endpoint | Raw recording-level weighted MAE on exactly 724 validation IDs |
| Advancement rule | Predeclared paired subject-bootstrap interval, seed agreement and no target degradation; see M1 protocol |

The [completed M4 comparison](04_development_comparison.md) gives ensemble
weighted MAE **6.9942 mmHg** for matched global and **6.9990 mmHg** for temporal
patches. Temporal minus global is **+0.0048 mmHg**, with a 95% subject-bootstrap
interval **[−0.1061, +0.1161]**. The predeclared result is **inconclusive**;
matched global remains the default comparator. This is development-selection
evidence, with no superiority or equivalence claim. M4 records one technical
same-seed restart and preservation of its original attempt; six accepted fits
and seven total full fits are accounted for separately.

The upstream tabular input contains 309 values, including engineered features,
demographics and missingness indicators. Retaining it is the frozen choice
for comparability. A waveform-only experiment is a separate declared input
comparison; do not silently drop it or substitute the project's 1,576-feature
bank. Upstream metadata, including medication and recording round, must remain
explicitly documented if retained rather than being mistaken for the earlier
core-feature policy.

Use this comparison ladder:

1. **Historical upstream reference:** retain its original four-branch design
   and saved results unchanged.
2. **Matched global control:** use the proposed paired ECG/PPG streams and
   context inputs, but pool each waveform branch to global tokens before
   fusion. This measures the effects of restructuring relative to the reference.
3. **Temporal-token candidate:** use the same input inventory, paired-view
   policy, data split and training budget, retaining local positions until
   after fusion. Match attention depth/readout where applicable and report
   remaining parameter and compute differences.

M1 retains identical projection modules and global bypasses in both models;
pre-attention compression and sequence length differ. M3 verifies the
parameter match and both projection paths. Large grids, cross-attention variants,
alternative patch scales, and physiological delay masks are follow-up options,
not an automatic expansion of the first study.

## Scope and implementation principles

- **Additive development.** Keep the original `bp_monitor` package, the entire
  `bp_monitor_hybrid` package, pinned upstream files, existing configurations,
  frozen manifests, and completed artifacts unchanged. Both packages include
  Python source in provenance fingerprints. New method code belongs in a
  sibling package; adding a module inside either existing package is not
  scientifically neutral for cache identity.
- **Reuse through verified boundaries.** Read compatible upstream caches through
  the unchanged verified loader. Record parent cache, source, numerical
  environment, input and split hashes. Give new adapters, model configurations
  and any derived caches their own identities. Do not disable an old provenance
  check to make a new method run.
- **Shared environment.** Use `bp-monitor`; no dependency changes are expected
  for the initial design. If additions become necessary, inspect a constrained
  resolution plan, preserve existing versions and historical snapshots, and
  record a new method-specific snapshot.
- **Training-only fitted state.** Fit learned weights, population normalization,
  imputation statistics and target means using development-training rows only.
  Use validation labels for declared selection and reporting. Preserve subject
  grouping across all views and channels; do not create an internal CV scheme
  as an incidental implementation choice.
- **Explicit scientific changes.** Resolve architecture, inputs, sampling,
  epochs, checkpoint rule and selection budget in a versioned protocol. A
  subsequent change creates a new recorded experiment, not a silent revision
  of a completed one. A new seed result must not replace an unfavorable result.
- **Repeatable operation.** Persist configurations, feature/channel order,
  masks, preprocessing, histories, models and unrounded predictions. Verify
  saved-model replay. Refuse incompatible or corrupt resume and overwriting
  completed outputs. Restart an interrupted seed deterministically unless
  exact training-state continuation is explicitly implemented and verified.
- **Focused verification.** Test pairing, timing, missingness, partition
  integrity, prediction replay and provenance. Run existing regression suites
  at integration milestones. Keep new method tests separate from the existing
  test-discovery trees.
- **Readable evidence.** Publish aggregate findings and source links; keep
  participant waveforms, per-record predictions, model binaries and submissions
  in the ignored local artifact trees.

Individual-beat modeling is outside the frozen first experiment and is now
planned as the separate `beat_sequence_v1` follow-up below. Continuous raw
segments, newly extracted 16-channel R-aligned inputs, broad hyperparameter
searches and automatic competition submissions remain outside its initial
scope. Within-beat patch attention is deferred until the simpler beat model
has been evaluated.

## Milestone roadmap

Statuses are **Planned**, **In progress**, **Complete**, **Blocked**, or
**Deferred**. Completion describes delivered work, not a positive scientific
outcome; a verified negative comparison can be Complete.

| Milestone | Deliverables | Completion evidence |
|---|---|---|
| **M0: Foundation and development guide** | Research question, historical anchors, representation explanation, roadmap and logs | This guide links existing source and aggregate evidence and clearly separates proposals from completed work |
| **M1: Input audit and first experiment protocol** | Cache/split audit; representative paired-template plots; exact candidate/control definitions; stream inventory, budget and selection rules | Verified common time/view/beat reference, missing-input behavior and exact membership; written protocol has no unresolved run-critical choices |
| **M2: Paired-input adapter and data checks** | New sibling package; verified parent-cache reader; same-view split; normalization/mask contract and isolated tests | Normal, missing-ECG and fallback cases preserve channel/time identity; synthetic known delays survive preparation; no old files or cache identities change |
| **M3: Matched global and temporal models** | Both model variants, training/inference interface, fitted-state persistence and training-only smoke runs | Token shapes, position handling, masking, finite gradients/predictions and checkpoint replay pass; parameter/compute differences are documented |
| **M4: Bounded development comparison** | All declared seed fits, raw validation predictions, matched comparisons, aggregate report and outcome | Exact 724 validation IDs; all declared results retained; metrics independently recomputed; seed variation and provenance verified |
| **M4 extra: Duration and learning-rate exploration** | Separate user-authorized 32-epoch grid, per-epoch clean training/validation curves, compact final/best/recovery checkpoint retention | All 18 declared fits and outcomes, exact recovery/monitoring checks, independent saved-model and statistical verification; original M4 remains intact |
| **M5: CLS-only readout study** | Separate protocol comparing CLS-only against CLS plus the five original global summaries in both matched-global and temporal models | Readout effects reported within each token design; parameter/cost differences, seed variation and uncertainty recorded; no physiological-mechanism claim from accuracy alone |
| **BS1: Individual-beat audit and protocol** | Training-partition beat-count/quality audit; paired examples and timestamp checks; exact extraction, sampling, normalization, model, controls and fit budget | Written protocol resolves all run-critical choices, distinguishes beat retention from chronological timing, and records input coverage and expected resource cost |
| **BS2: Beat cache and input adapter** | Separate raw-derived cache, timestamps, reference/quality provenance, masks, paired sampling and fitted preprocessing | Original beat windows and known ECG–PPG delays survive preparation; missing/few-beat cases, partition integrity, checksum resume and historical preservation pass |
| **BS3: Beat encoder and sequence attention** | Shared per-beat CNN, time encoding, across-beat attention, masked pooling, context fusion and matched controls | Training-only smoke fits verify masks, gradients, timing sensitivity/invariance, joint training, deterministic sampling and saved-model replay; active parameters/cost recorded |
| **BS4: Bounded beat-sequence comparison** | Declared GPU fits, per-epoch curves, per-seed/ensemble validation predictions, matched contrasts and report | All declared fits and outcomes retained; independent replay/metrics, subject-grouped uncertainty, coverage, compute/storage and preservation checks complete |
| **M6: Freeze, integration and final application** | Authorized first stage: saved mean-beat best ensemble plus upstream LightGBM, validation blend selection and postprocessing comparison; later final-refit recipe and application remain separate | Development stage: exact shared cohort/predictions/calibration, all stages and selection candidates, paired uncertainty, independent verification and preservation. Final application: separately frozen all-900-subject fit and 401-record prediction recipe; no automatic upload |

M1–M4 form the initial implementation and comparison path. The user authorized
the separately frozen M4 extra exploration before M5. M5's [separate protocol](05_mechanism_study.md)
froze six new CLS-only fits and reuse of six verified LR-0.002 controls;
the [completed results](05b_readout_results.md) retain all declared comparisons.
BS1–BS4 are the beat-sequence exploration preceding M6; they do not renumber
or revise M1–M5. The user authorized the first, development-only M6 comparison
after BS4; full-data refitting and test application were deferred at that stage.
D043 subsequently authorized the [separate full-data recipe](07_mean_beat_final_refit.md).
D044 retains the blocked v1 attempt; D045 authorizes a new execution policy
separating numerical diagnostics from ordinary fitting. Routine engineering
decisions within a milestone should be recorded without inventing a new
approval workflow.

M1 must specify the minimum worthwhile effect or the rule for reporting
promising, negative and inconclusive evidence before comparison results are
examined. This guide does not invent a numerical improvement threshold or
promise a gain. Failure of a correctness check blocks the affected experiment;
failure to improve BP accuracy does not invalidate a correctly completed study.

## CLS-only readout study

**Question:** Do the five direct global branch summaries improve prediction,
or is the updated CLS representation sufficient? Does the answer differ
between global-token and temporal-token fusion?

M5 compared both readouts within each token design:

| Attention design | CLS plus global summaries | CLS-only |
|---|---|---|
| Matched global | Updated CLS64 plus five original 64-value summaries; 384-value head input | Updated CLS64; 64-value head input |
| Temporal patch | Same 384-value head input | Updated CLS64; 64-value head input |

The global summaries are encoder outputs taken before attention, not the
Transformer's updated modality tokens. The CLS-only models still receive all
five input streams through the attention path; only the direct route from
global summaries to the regression head is removed. Each readout requires
its own training; dropping the summaries from an already-trained head at
inference is not this comparison.

Keep the input inventory, frozen split, encoder/attention design, positional
information, availability handling, preprocessing, seed set, training recipe
and five-view inference matched within each token design. Compare raw
recording-level SBP, DBP and weighted MAE, per seed and as prediction ensembles,
on the same 724 validation IDs. Report paired subject-bootstrap uncertainty,
the temporal-versus-global contrast under each readout, and whether the
readout effect differs between the two token designs. Results remain
development-selection evidence; no test predictions, blending or
postprocessing enter this study.

Removing the bypass changes the regression input width and eliminates modules
used only to produce bypass summaries. The frozen M5 protocol removes those
modules and reports active trainable parameters, training time and memory.
Do not claim equal capacity or retain unused parameters merely to make nominal
counts match. Accuracy differences alone cannot establish that attention has
learned a physiological mechanism.

M5 froze its separate protocol/configuration, exact heads, parameter accounting,
fit budget, paired comparisons and uncertainty procedure before fitting. It
verified matching input, recipe and provenance before reusing M4's six controls.
All six new fits completed without interruption; final epoch 32 is primary and
per-seed best-validation checkpoints are secondary. Other mechanism studies,
such as removing temporal positions, remain separately scoped possibilities.

The [M5 result](05b_readout_results.md) gives final weighted MAE **7.0064 global /
7.1585 temporal** for CLS-only, versus **7.0168 / 7.0184** with direct global
summaries. CLS-only has 13.28% fewer parameters. All ten weighted-MAE contrast
intervals include zero; some target-specific intervals exclude zero, including
increased global-token DBP error. This establishes neither equivalence nor CLS
sufficiency. Keep the existing matched-global comparator and record any later
recipe choice separately. The frozen M1/M3/M4 contracts remain unchanged.

## Individual-beat sequence exploration

**Question:** Does encoding individual, jointly aligned ECG–PPG beats preserve
useful information lost by waveform averaging, and does access to their actual
timing improve prediction beyond an unordered collection of beats?

M4/M5 tested local positions within averaged templates. Their results do not
establish that beat-to-beat information is unhelpful: averaging has already
removed much of that variation. This motivates a new experiment, without
assuming that variation predicts BP or that the new model will improve MAE.

### First model: one embedding per beat

The agreed direction is the simpler **`beat_sequence_v1`** model:

```text
Individual R-aligned windows: K beats × (ECG1 + PPG4) × 120 samples
    → same five-channel CNN applied separately to each beat
    → one embedding per beat + actual R-timestamp encoding
    → small self-attention module across beats
    → masked pooling of updated beat embeddings
    → one sequence-summary token
    → fusion with the existing five global branch representations
    → updated fusion CLS + the same five direct global summaries
    → recording-level SBP and DBP
```

Keep the existing `tab`, `ppg_morph`, `ecg_r`, `ppg_r` and `acc` context branches
and the CLS-plus-global regression path. The new sequence summary enters
through attention; it does not add another direct bypass to the head. This
gives seven outer-fusion tokens including CLS, while the existing 64-dimensional
interface keeps the head at 384 values: CLS64 plus five global64 summaries.
The extra branch represents the same ECG/PPG signals, not a new sensor modality.
All encoders and attention/head components are jointly trained in the new fits.
One recording supplies one BP target pair and loss, not independently labelled
beats. The [BS1 protocol](beat_sequence_v1/01_input_audit_and_protocol.md) freezes
64-dimensional embeddings, one across-beat attention layer, two outer-fusion
layers and the exact input/training contract.

The CNN already learns within-beat patterns. This first model adds attention
**across beats**, with no attention over patches inside each beat. The richer
within-beat-then-across-beat hierarchy remains a separately specified later
option. Pooling before outer fusion also keeps the many beat tokens from
directly competing with the single tabular token there.

### Inputs and time contract

Extract a **new cache from original recordings** through an isolated adapter.
The [reference extractor](../../src/bp_monitor_hybrid/upstream/01_extract.py)
already stacks joint ECG/PPG windows before template averaging; use that
boundary as the starting point while leaving its source unchanged. Individual
beats cannot be reconstructed from the current averaged cache.

- Start with the existing physical window: −0.2 to +1.0 seconds around each
  R reference, 100 Hz and 120 samples, ordered ECG/infrared/red/green/blue.
  Preserve filtering, site averaging and shared ECG–PPG crops unless BS1
  explicitly records a necessary change. Do not independently realign PPG
  peaks or stretch each R–R interval to a common duration.
- Persist original R timestamps, retained-beat indices, direct versus
  PPG-guided reference provenance, quality decisions and availability masks.
  Audit upstream quality gates before freezing their application to single
  beats. Prefer caching available windows before model-specific subsampling.
  The fixed windows may overlap; they are not independent observations.
- Select the same beats for all five channels and matched experiment arms.
  Preserve gaps after rejected or subsampled beats. Pad and mask short
  sequences; mask both attention and pooling. Keep recordings with no usable
  beats through an explicit missing-sequence representation and existing
  context paths. Never duplicate a beat or relabel an averaged fallback as an
  individual beat merely to fill the sequence. Preserve source-view identity
  if a fallback changes time coverage; it must not create fictitious timestamps.
- Use a common per-channel amplitude transformation across a recording/view
  so normalization does not erase relative differences between its beats.
  Population statistics remain training-only. Do not silently apply independent
  per-beat unit-variance or peak normalization; specify CNN normalization too,
  keeping padded beats out of its fitted statistics.

Encode actual elapsed seconds from a common segment origin, rather than only
the retained beat index. The initial proposal is a fixed sinusoidal encoding
with multiple periods in seconds, added to each beat embedding with a declared
scale. BS1 freezes the origin, periods and scale. Preserve physical gaps after
beat removal; avoid per-record rescaling to `[0, 1]` that discards duration.
An elapsed gap between retained beats is not necessarily one R–R interval.

### Comparisons and choices to freeze at BS1

Keep two questions separate when choosing the smallest useful comparison:

| Question | Proposed control strategy | Interpretation limit |
|---|---|---|
| Does retaining individual beats help? | Compare averaging the same beat waveforms before the CNN with encoding each beat before averaging its embeddings | Match context/fusion/readout and selected beats; report normalization, active-parameter and compute differences |
| Does chronological timing help? | Compare the same across-beat attention model with and without timestamp encoding | Match beat sets, masks, initialization and recipe; this tests access to timing/order/gaps together, not order alone |

The historical M4 global model remains an anchor; it is not by itself a matched
control for the added branch and capacity. All new comparison arms must use
the same extra-summary-token interface and five global context paths. An
attention model versus a simple mean-pooling model likewise changes more than
chronology. The frozen protocol declares B−A retention and D−C timing as primary
contrasts, with A averaging waveforms, B averaging beat embeddings, C using
unordered attention and D adding timestamps. C−B and D−A are secondary. It
fixes four arms × three seeds = 12 full fits; this is not an open-ended grid.
Any explicit R–R or quality covariates must be documented and matched across
arms unless they are the declared intervention.

BS1's training-only audit supports **K32 sampled across the whole minute**:
2,698 recordings supply all 32 beats, 112 usable recordings need padding and
86 need an explicit missing sequence. The median sampled span is 57.110 seconds.
Keep upstream's full-minute quality fallback, original timestamps and common
recording/channel scaling. A new CNN without normalization or dropout avoids
confounding the averaging-location comparison. The sequence shares paired-group
dropout with the existing ECG/PPG branches. It receives no added waveform noise.

The [frozen configuration](../../configs/methods/att_fusion/beat_sequence_v1.yaml)
sets sinusoidal physical-time codes at scale 0.1, maximum LR 0.002, 32 epochs
and seeds 0/1/2. One deterministic whole-minute sequence is reused across the
five context-view inference passes. Retain per-epoch clean training/validation
curves, final-epoch primary and best-validation secondary reporting, and compact
final/best/recovery storage. A/B have 495,554 parameters each; C/D have 529,026.
These are declared choices, not a newly validation-optimized recipe.

BS2 establishes input integrity across the frozen labelled inventory without
using validation performance to choose its rules; BS3 uses training-only model
correctness checks. BS4 then uses
the unchanged 720/180-subject split, raw recording-level endpoints and
subject-grouped uncertainty. It performs no LightGBM blending, round correction,
all-subject refit or competition-test prediction. BS1 delivers the input audit
and contract; BS2 has delivered the guarded production inputs. BS3 has delivered
the models and training-only correctness checks. The 12 development fits remain
for BS4.

## Evaluation and reporting

### Partitions and model selection

Use the exact frozen assignments: 2,896 training and 724 validation recordings,
with no subject overlap. Do not silently remove failed or missing-signal records;
report availability and keep the full-cohort denominator. A quality-defined
subset may be reported additionally with its explicit membership and coverage.

No validation targets may fit weights or preprocessing for models generating
development predictions. Validation can select the predeclared architecture or
settings, with every evaluated candidate recorded. Label these predictions
`validation`, not `OOF`. Input-integrity checks may verify the shared cache's
full inventory; test rows must not enter development training, selection or
model-quality diagnostics.

Competition-test labels are unavailable locally. Any later competition feedback
must be recorded and cannot retrospectively become validation evidence. There
is no independent-confirmation claim based on repeatedly reusing the current
validation set.

### Primary neural evidence

Report recording-level SBP MAE, DBP MAE, and:

```text
weighted_MAE = 0.6 × SBP_MAE + 0.4 × DBP_MAE
```

Use identical IDs, targets, seed sets, checkpoint policies and inference-view
aggregation for matched comparisons. Save per-seed and ensemble predictions;
report both rather than treating seeds or waveform tokens as independent
participants. Include parameter counts, training time, device and memory cost.

Report paired per-seed differences and subject-grouped uncertainty where used:
resample whole validation subjects with their recordings, using the same
resamples across models. Such intervals are conditional on the chosen split
and development choices; they do not undo selection bias or establish a causal
physiological mechanism. Separate training-seed variation from subject-sampling
uncertainty. Freeze the resampling recipe in the detailed protocol.

### Secondary pipeline evidence

Keep raw neural results separate from subject averaging, round correction,
LightGBM blending and the fixed high-BP alternative. Comparing raw new-network
MAE only with the old postprocessed blend is not a matched architecture test.

If M6 integrates a selected network with LightGBM, specify whether saved
LightGBM predictions can be reused with identical provenance. Select the new
blend weight on validation under its declared protocol; do not automatically
transfer the historical 0.6 neural weight. If retaining upstream postprocessing,
preserve its selection-before-round-correction ordering, training-only round
offset fitting, and separate fixed 1.3 high-BP alternative. Report all stages.

The user-authorized [M6 development protocol](06_pipeline_integration.md)
freezes `m6_mean_beat_hybrid_v1`: reuse BS4 B's best checkpoints for seeds 0/1/2
(epochs 11/23/9), their saved predictions, the exact upstream development
LightGBM predictions and training-derived calibration. Reproduce the original
pipeline and independently select the candidate's shared neural weight over
the same eleven values. The primary endpoint is the weighted-MAE difference
after subject averaging and round correction. Six stage contrasts use 10,000
paired whole-subject bootstrap draws; high-BP stretching remains secondary.
Per-seed diagnostics use each pipeline's ensemble-selected weight without
per-seed retuning. This stage needs no new model training or inference.

The [completed comparison](06b_pipeline_results.md) selects neural weight 0.7
for the mean-beat candidate, versus 0.6 for the original. After standard round
correction, weighted MAE is 6.4282 versus 6.5876 mmHg: candidate minus original
−0.1594, with conditional pointwise 95% subject-bootstrap interval
[−0.3129, −0.0133]. All three seed diagnostics favor the candidate using each
pipeline's ensemble-selected weight. This does not establish independent test
performance or change the completed BS4 primary comparisons.

The candidate's best checkpoints are a declared choice for this new pipeline
experiment; they do not replace BS4's primary final-epoch analysis. Different
architectures, training durations and validation-selection histories make this
a practical pipeline comparison, not an isolated architecture claim. Keep all
results labelled development-selection evidence.

A later final refit uses all 900 labelled subjects only after design and
selection settings are frozen. Refit applicable preprocessing and target means
on that population, preserve selected settings, and generate test predictions
without fitting on test inputs or feedback. Specify final ensemble seeds and
training budget before that refit; do not automatically refit every development
candidate.

## Code and artifact organization

M0 created this guide. M1 added the detailed protocol, frozen configuration,
standalone audit script and aggregate audit evidence. M2 adds the sibling data
package and public `prepare`/`verify` commands. M3 adds model, training,
inference and checkpoint interfaces; M4 adds a separate study entry point,
independent acceptance and reporting:

| Location | Purpose |
|---|---|
| `dev_plans/att_fusion/README.md` | Living governance, milestones, decisions and report index |
| `dev_plans/att_fusion/NN_topic.md` | Detailed milestone protocols and development records |
| `dev_plans/att_fusion/beat_sequence_v1/` | Planned BS1–BS4 protocols, acceptance records and result index |
| `scripts/audit_track1_att_fusion_m1.py` | Implemented read-only input audit and local evidence generator |
| `src/bp_monitor_att_fusion/` | Input adapter, sampling, both models, training/inference engine and model-stage persistence |
| `src/bp_monitor_att_fusion/tests/` | Isolated correctness and operational tests |
| `configs/methods/att_fusion/` | Versioned experiment definitions |
| `scripts/run_track1_att_fusion.py` | Implemented `prepare` and `verify` commands; no training command at M2 |
| `scripts/verify_track1_att_fusion_m2.py` | Full-cache preprocessing parity, saved-state replay, relocation and preservation acceptance |
| `scripts/run_track1_att_fusion_models.py` | M3 model `smoke`/`fit`/`predict`/`verify` interface; full `fit` execution belongs to M4 |
| `scripts/verify_track1_att_fusion_m3.py` | Training-only model parity, deterministic smoke/restart, checkpoint replay and preservation acceptance |
| `scripts/run_track1_att_fusion_study.py` | M4 CUDA six-fit `run`/`verify`, stage recovery, comparison and provenance |
| `scripts/verify_track1_att_fusion_m4.py` | Independent original-target metrics/bootstrap, saved-model replay and technical-recovery audit |
| `scripts/recover_track1_att_fusion_m4.py` | Verify the documented incident and prepare a separate same-seed restart while preserving five completed fits |
| `scripts/report_track1_att_fusion_m4.py` | Generate aggregate figures and a local report from a completed study |
| `scripts/run_track1_att_fusion_exploration.py` | Separate M4 extra 18-fit grid, canonical input pairing, epoch monitoring and compact checkpoint recovery |
| `scripts/verify_track1_att_fusion_m4_extra_cuda.py` | Training-only GPU proof of exact recovery, monitoring invariance and saved-checkpoint replay |
| `scripts/verify_track1_att_fusion_m4_extra.py` | Independent final/best checkpoint replay, all epoch metrics and seven bootstrap contrasts |
| `scripts/report_track1_att_fusion_m4_extra.py` | Learning curves, actual LR schedules, final/selected results and measured disk use |
| `scripts/run_track1_att_fusion_readout.py` | M5 six-fit CLS-only study with verified reuse of six M4 controls |
| `scripts/verify_track1_att_fusion_m5_cuda.py` | Training-only GPU checks for exact epoch recovery, monitoring invariance and shared initialization |
| `scripts/verify_track1_att_fusion_m5.py` | Independent control, checkpoint, epoch-metric, readout/token/interaction and preservation verification |
| `scripts/report_track1_att_fusion_m5.py` | Four-condition learning curves, both checkpoint policies, uncertainty, capacity and measured resources |
| `data/processed/track1/att_fusion/<fingerprint>/` | Only new derived inputs; do not duplicate an unchanged parent cache |
| `data/processed/track1/att_fusion/beat_sequence_v1/<run_id>/` | Individual-beat cache with a manifest-bound fingerprint, original timestamps, reference/quality provenance and masks |
| `results/track1/att_fusion/<study>/<run_id>/` | Configurations, provenance, models, histories and machine-readable outputs |
| `reports/track1/att_fusion/<study>/<run_id>/` | Local detailed reports, diagnostics and waveform figures |
| `docs/methods/att_fusion/` | Reviewed portable method summaries and aggregate evidence |

Separate a reusable input identity from a model/run identity. Record the exact
parent cache hash, adapter/configuration hashes, split hash, numerical dependency
versions and seed/device information. Reusing unchanged parent data must not
rewrite its manifest or relabel it as newly extracted data. New source, inputs
or scientific configuration invalidate only the artifacts whose computation
depends on them.

Implement beat-sequence support in new modules within `bp_monitor_att_fusion`
and a new versioned configuration, with `beat_sequence_v1` result/report
namespaces. Preserve completed M1–M5 modules, configurations, reports, caches,
models and manifests. Record raw-input/extraction identity separately from the
unchanged parent-template identity; both contribute to the new run provenance.
Take a new preservation snapshot before implementation. This living guide may
change; historical delivery receipts retain the guide hash they originally
recorded and must not be rewritten to certify the later document.

Follow the project's [repository conventions](../../docs/REPOSITORY_STRUCTURE.md)
and [reproducibility guide](../../docs/REPRODUCIBILITY.md), while keeping the
upstream-specific metadata policy explicit. This guide does not broaden the
predictor policy of existing classical methods.

## Risks and interpretation

| Risk | Required response |
|---|---|
| Independently aligned signals lose a common time reference | Reuse the jointly R-aligned pair and preserve its delay |
| Independently sampled views break pairing | Draw one paired view before splitting channels; test this invariant |
| Missing ECG also removes the paired PPG stream | Handle both masks explicitly; document the role of morphology-only PPG |
| Four site-averaged channels replace richer 16-channel data | Keep input changes explicit and matched across controls |
| More tokens, branches or layers change capacity | Record parameters/cost and use a matched global control |
| Repeated validation exploration overstates evidence | Bound each protocol, retain every result and label selection evidence |
| Templates are mistaken for continuous recordings | Limit claims to information still present after beat averaging |
| Per-beat normalization removes the variation being tested | Preserve relative amplitudes through a common transform and document normalization in every control |
| Rejected beats or padding distort timing and coverage | Keep original timestamps, explicit validity masks and a full-cohort availability report |
| More beats are mistaken for more labelled examples | Use recording-level supervision and subject-level splits/uncertainty |
| Attention plots are mistaken for physiological explanations | Treat them as diagnostics; use declared interventions before stronger claims |
| Changes invalidate historical fingerprints | Use a separate package and leave existing source/artifacts untouched |

## Progress ledger

| Milestone | Status | Evidence or outstanding work | Next action |
|---|---|---|---|
| M0 | Complete | This guide and linked existing upstream evidence | Maintained as the governing index |
| M1 | Complete | [Protocol and audit](01_protocol_and_alignment.md): exact inputs/split, seven re-extractions, synthetic checks, paired plots and bounded comparison | Preserved as the frozen contract |
| M2 | Complete | [Adapter and acceptance](02_data_adapter.md): exact upstream preprocessing, paired sampling, saved replay, relocation, 215 tests and preservation checks | Preserve its verified batch contract |
| M3 | Complete | [Models and verification](03_models_and_verification.md): both 417,218-parameter models, exact CPU smoke/restart and saved replay, 266 tests and preservation checks | Use verified interfaces for M4; retain the documented first-attempt interruption |
| M4 | Complete; inconclusive | [Development comparison](04_development_comparison.md): six accepted GPU fits, exact replay, paired bootstrap, 318 tests and preservation; one retained technical restart | Retain matched global as comparator; preserve all results and recovery evidence |
| M4 extra | Complete | [Protocol](04b_lr_and_duration_protocol.md), [results and curves](04c_lr_and_duration_results.md), and [aggregate](../../docs/methods/att_fusion/m4_extra_lr32_v1.results.json): 18 GPU fits, exact final/best replay, 371 tests, 208.02 MiB of checkpoints; two verified epoch recoveries | Use findings to specify M5; LR 0.002 leads descriptively, with no automatic recipe selection |
| M5 | Complete; no clear weighted-MAE advantage | [Protocol](05_mechanism_study.md), [results](05b_readout_results.md) and [aggregate](../../docs/methods/att_fusion/m5_cls_readout_v1.results.json): six new fits, six reused controls, 24 exact checkpoint replays, all comparisons, 433 tests and preservation | Preserve evidence and comparator; begin the separately scoped beat-sequence exploration |
| BS1 | Blocked for final acceptance; implementation delivered | [Protocol](beat_sequence_v1/01_input_audit_and_protocol.md), [configuration](../../configs/methods/att_fusion/beat_sequence_v1.yaml) and [audit](../../docs/methods/att_fusion/bs1_input_audit.json): full training inventory, independent summary verification, successful final instrumented replay, 451 tests and preservation; earlier scalar discrepancies remain unexplained | Historical gate/evidence retained; new guarded-data acceptance follows D028; underlying cause unresolved |
| BS2 | Complete; guarded data accepted | [Implementation and verification](beat_sequence_v1/02_beat_cache_and_adapter.md), [acceptance](../../docs/methods/att_fusion/bs2_input_acceptance.json) and [delivery](../../docs/methods/att_fusion/bs2_delivery.json): all 3,620 labelled records, independent dual-output proofs and input replay, 548 tests; 11,823 protected files and 63 package versions unchanged | Use the accepted prepared bundle for BS3; preserve rejected events and the unresolved-cause limitation |
| BS3 | Complete for recorded checks | [Model contract](beat_sequence_v1/03_models_and_verification.md), [acceptance](../../docs/methods/att_fusion/bs3_model_acceptance.json), [report](../../reports/track1/att_fusion/beat_sequence_v1/bs3_models/README.md): four models, 32 CPU + 48 CUDA updates, exact replay/recovery, 614 tests and preservation; two pre-fit CPU failures retained under D030 | Use the accepted models for BS4; keep input/checkpoint guards and the unresolved-cause limitation |
| BS4 | Complete for recorded checks | [Milestone record](beat_sequence_v1/04_development_comparison.md), [report](../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/README.md), [acceptance](../../docs/methods/att_fusion/bs4_development_acceptance.json): twelve GPU fits, 24 exact saved-model replays, eight bootstrap contrasts, six figure sets, 669 tests and preservation; both primary outcomes inconclusive | Review evidence before a separately scoped follow-up or M6; unresolved integrity causes remain recorded |
| M6 development comparison | Complete | [Results record](06b_pipeline_results.md), [report](../../reports/track1/att_fusion/m6_mean_beat_hybrid_v1/20261016_saved_predictions_v2/README.md), [acceptance](../../docs/methods/att_fusion/m6_mean_beat_hybrid_v1.results.json): weights 0.6/0.7, corrected weighted MAE 6.5876/6.4282; 64 prediction arrays, six bootstrap contrasts, 698 tests and preservation verified | Conditional development improvement; review before a separately frozen final recipe. No automatic promotion or test-performance claim |
| M6 final application v1 | Retained incomplete attempt | [Frozen refit protocol](07_mean_beat_final_refit.md), [execution record](08_mean_beat_final_results.md), [status report](../../reports/track1/att_fusion/m6_mean_beat_final_v1/20261016_blocked/README.md): 401 test records prepared, seed 1000 complete and seed 1001 at verified epoch 2; 754 tests passed, historical preservation verified | Preserve all artifacts and 171 discarded updates; D045 continues the user task through fresh v2 fits without importing these models |
| M6 final application v2 | Complete | [Execution record](10_mean_beat_final_v2_results.md), [report and curves](../../reports/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2/README.md), [acceptance](../../docs/methods/att_fusion/m6_mean_beat_final_v2.results.json): five fresh 11-epoch GPU fits, 3,135 updates, both 401-row submissions, exact saved-model prediction replay, 811 passing tests | Same scientific recipe; diagnostics separate from fitting. All 19,739 protected files and 63 package versions unchanged. No test-performance claim or upload |
| Updated LightGBM + Mean Beats | Complete | [Protocol](11_updated_gbm_mean_beats.md), [results record](12_updated_gbm_mean_beats_results.md), [report](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/README.md), [acceptance](../../docs/methods/att_fusion/updated_gbm_mean_beats_v1.results.json): neural weight 0.5, corrected weighted MAE 6.3264 versus updated FusionNet 6.4161 and original-GBM Mean Beats 6.4278 under the common rule; 840 tests and three submissions verified | Both conditional weighted-MAE contrast intervals include zero. Zero new fits or inference; transductive upstream age features and inherited leaderboard-informed 1.7 factor remain explicit |

## Detailed development records

Create records as the corresponding work begins; do not create empty reports or
broken links. Only records with links below have been delivered.

| Record | Planned subject | Status |
|---|---|---|
| [11_updated_gbm_mean_beats.md](11_updated_gbm_mean_beats.md) | Updated upstream LightGBM plus Mean Beats; saved predictions, common post-round blend selection, two reference arms and fixed 1.3/1.7 alternatives | Frozen before candidate scores; unchanged |
| [12_updated_gbm_mean_beats_results.md](12_updated_gbm_mean_beats_results.md) | Completed baseline, all comparison stages and weights, conditional uncertainty, submissions, reproduction commands and verification | Complete; development-selection evidence |
| [01_protocol_and_alignment.md](01_protocol_and_alignment.md) | M1 protocol, source audit, paired examples and resolved design choices | Complete |
| [Accepted M1 audit aggregate](../../docs/methods/att_fusion/m1_input_audit_accepted.json) | Input counts, parity, synthetic checks, source identities and preservation | Passed |
| [02_data_adapter.md](02_data_adapter.md) | M2 adapter, masks, view identity, input verification | Complete |
| [Accepted M2 aggregate](../../docs/methods/att_fusion/m2_data_adapter_acceptance.json) | Full-cache parity, saved-state replay, relocation, source/environment identities and preservation | Passed |
| [03_models_and_verification.md](03_models_and_verification.md) | M3 architectures, training recipe, interfaces, correctness and retained technical interruption | Complete |
| [Accepted M3 aggregate](../../docs/methods/att_fusion/m3_model_verification_accepted.json) | Encoder parity, matched initialization/data, deterministic CPU smoke/restart, checkpoint replay, identities and preservation | Passed |
| [04_development_comparison.md](04_development_comparison.md) | M4 execution, results, uncertainty, resource use and retained technical recovery | Complete; inconclusive |
| [CUDA prerequisite acceptance](../../docs/methods/att_fusion/m4_cuda_acceptance.json) | Unchanged M3 correctness procedure on RTX 4090; exact short-fit and saved replay | Passed |
| [Accepted M4 aggregate](../../docs/methods/att_fusion/m4_development_comparison.json) | Full metrics, resource use, independent verification, recovery lineage and preservation | Passed; inconclusive scientific outcome |
| [04b_lr_and_duration_protocol.md](04b_lr_and_duration_protocol.md) | Additional 32-epoch/LR grid, per-epoch monitoring and compact final/best/recovery policy | Frozen before fitting |
| [04c_lr_and_duration_results.md](04c_lr_and_duration_results.md) | Extra-study implementation, execution, learning curves, verification and storage | Complete |
| [Extra CUDA acceptance](../../docs/methods/att_fusion/m4_extra_cuda_acceptance.json) | Exact epoch recovery and monitoring invariance on RTX 4090 using training-only rows | Passed |
| [Accepted M4 extra aggregate](../../docs/methods/att_fusion/m4_extra_lr32_v1.results.json) | All rate/architecture results, best epochs, contrasts, recovery accounting and preservation | Passed; exploratory results |
| [05_mechanism_study.md](05_mechanism_study.md) | M5 CLS-only versus CLS-plus-global readouts in both token designs; fixed protocol, controls and budget | Frozen before fitting |
| [05b_readout_results.md](05b_readout_results.md) | M5 execution, results, uncertainty, learning curves, resources and preservation | Complete |
| [M5 CUDA acceptance](../../docs/methods/att_fusion/m5_cuda_acceptance.json) | Training-only exact recovery, monitoring invariance and shared initialization | Passed |
| [Accepted M5 aggregate](../../docs/methods/att_fusion/m5_cls_readout_v1.results.json) | All four conditions, both policies, ten contrast intervals, independent replay and preservation | Passed; exploratory results |
| [beat_sequence_v1/01_input_audit_and_protocol.md](beat_sequence_v1/01_input_audit_and_protocol.md) | BS1 beat availability, paired alignment/timestamps, exact controls and bounded protocol | Implementation delivered; final acceptance gate open |
| [BS1 input audit](../../docs/methods/att_fusion/bs1_input_audit.json) | Full training-partition availability, quality, sampling, amplitude and identity evidence | Accepted-run checks passed; final replay acceptance open |
| [BS1 delivery and remaining gate](../../docs/methods/att_fusion/bs1_delivery.json) | Frozen source/configuration identities, verification, preservation and numerical replay incidents | Implementation delivered; final acceptance open |
| [beat_sequence_v1/02_beat_cache_and_adapter.md](beat_sequence_v1/02_beat_cache_and_adapter.md) | BS2 guarded extraction, sampling, normalization, missingness and input acceptance | Complete under D028 |
| [BS2 input acceptance](../../docs/methods/att_fusion/bs2_input_acceptance.json) | Independent full-cohort proof, normalization, sampling, replay, relocation and preservation checks | Passed; guarded data only |
| [BS2 delivery](../../docs/methods/att_fusion/bs2_delivery.json) | Final source/artifact identities, test evidence, coverage and limitations | Complete |
| [BS2 input report](../../reports/track1/att_fusion/beat_sequence_v1/bs2_inputs/README.md) | Completed cache, coverage, verification and BS3 handoff | Complete; no model fitting |
| [beat_sequence_v1/03_models_and_verification.md](beat_sequence_v1/03_models_and_verification.md) | BS3 beat/sequence encoders, fusion, controls and training-only acceptance | Complete for recorded checks |
| [BS3 model report](../../reports/track1/att_fusion/beat_sequence_v1/bs3_models/README.md) | CPU/GPU verification, recovery, resources and retained runtime incidents | Complete; no development comparison |
| [beat_sequence_v1/04_development_comparison.md](beat_sequence_v1/04_development_comparison.md) | BS4 all declared results, curves, replay, uncertainty, cost and interpretation | Complete for recorded checks; both primary outcomes inconclusive |
| [06_pipeline_integration.md](06_pipeline_integration.md) | M6 saved-prediction hybrid comparison, fixed candidate, blending/postprocessing, uncertainty and preservation | Frozen before candidate blend analysis; final refit deferred |
| [06b_pipeline_results.md](06b_pipeline_results.md) | Completed M6 development comparison, stages, selected weights, verification and reproduction commands | Development stage complete; subsequent final application governed separately by D043 |
| [07_mean_beat_final_refit.md](07_mean_beat_final_refit.md) | User-selected five-seed full-data Mean Beats refit, guarded test preparation and both submission outputs | Frozen before extraction/fitting; scientific recipe unchanged |
| [08_mean_beat_final_results.md](08_mean_beat_final_results.md) | Full-data implementation, partial execution, retained failures and recovery accounting | Blocked/incomplete; no final submission acceptance |
| [09_training_diagnostics_separation.md](09_training_diagnostics_separation.md) | User-authorized v2 execution policy: ordinary training, separate diagnostics, checkpoint ordering, prospective prediction tolerances and historical isolation | Scientific recipe unchanged; new execution identity |
| [10_mean_beat_final_v2_results.md](10_mean_beat_final_v2_results.md) | V2 implementation, tests, GPU execution, prediction replay, submissions and preservation evidence | Complete; five fresh full-data models and both submissions independently accepted |

Each record should state its question and status, predecessor identities,
decisions and declared comparisons, implementation changes, reproduction
commands, run/report locations, verification evidence, results and limitations,
and its follow-up decision. Add a link here when the record exists. Link only
portable repository files in public documentation; identify ignored local
artifact paths as code text and signpost reviewed aggregate exports separately.

## Decision log

| ID | Date | Status | Decision or proposal | Consequence |
|---|---|---|---|---|
| D001 | 2026-10-12 | User direction | Explore temporal tokens for attention-based ECG–PPG fusion | Develop a new method alongside the completed reproduction |
| D002 | 2026-10-12 | Working naming convention | Keep `att_fusion` as the family; use a specific variant name such as `temporal_patch_v1` | Avoid conflating the new hypothesis with upstream's existing attention |
| D003 | 2026-10-12 | User direction | Establish the governing document before individual milestone implementation | M0 is documentation only; implementation remains pending |
| D004 | 2026-10-12 | Preservation contract | Keep existing methods, source fingerprints, manifests, artifacts and environment versions intact | Use a sibling package, new configurations and new run namespaces |
| D005 | 2026-10-12 | Proposal resolved by D009 | Reuse the jointly R-aligned five-channel cache and split after view selection | No new waveform extraction for the initial one-ECG/four-PPG option |
| D006 | 2026-10-12 | Proposal resolved by D010 | Compare matched global and temporal models before attributing gains to tokens | Input restructuring, readout, depth and budgets must be accounted for |
| D007 | 2026-10-12 | Inherited development boundary | Retain frozen subject assignments; use validation for declared development selection | No incidental CV requirement and no competition-test tuning |
| D008 | 2026-10-12 | Resolved by D009–D011 | Exact streams, tokenizer, positions, fusion/readout, candidates and training budget | Frozen by M1 before new model fitting |
| D009 | 2026-10-12 | M1 frozen | Reuse paired ECG1/PPG4; retain global PPG16/TAB/ACC; split after sampling and noise; shared pair availability/dropout | Verified cache can be reused without re-extracting; all recordings retained |
| D010 | 2026-10-12 | M1 frozen | Identical five-stream models and global bypass; compress paired temporal tokens before attention only in matched control; two-layer CLS readout | Isolates the declared pre-attention compression difference; M3 verifies equal parameter counts |
| D011 | 2026-10-12 | M1 frozen | Six fixed eight-epoch fits; raw neural endpoint; predeclared subject-bootstrap/seed/target advancement gate | No additional search, blending or final refit in the first comparison |
| D012 | 2026-10-15 | M2 implementation | Persist training-only preprocessing and explicit availability/dropout masks; isolate data randomness from model randomness; verify completed input stages without refitting | Both M3 variants can receive identical prepared inputs and augmentation draws; no scientific change to M1 |
| D013 | 2026-10-15 | User-directed follow-up | Plan M5 CLS-only versus CLS plus five original global summaries in both matched-global and temporal models | Separate readout study after M4; report capacity differences and provenance-checked control reuse; frozen M3/M4 scope unchanged |
| D014 | 2026-10-15 | M3 implementation | Add separate model commands and provenance; distinguish four-update smoke checkpoints from final development checkpoints; preserve the 368-update schedule | Accepted M2 inputs remain replayable; smoke artifacts cannot supply validation predictions or stand in for M4 fits |
| D015 | 2026-10-15 | M4 execution | Use the existing RTX 4090 outside the agent sandbox, pass CUDA prerequisites and freeze new study sources before six full fits | No environment, M1, M2 or M3 changes; one backend for both variants |
| D016 | 2026-10-15 | M4 technical recovery | Retain an isolated seed-0 input-hash mismatch; after three data-only replays, restart only global seed0 and reuse five unchanged fits before scoring | Seven full fits executed, six accepted; strict checks passed; original cause unresolved; final weights/predictions match the retained seed0 attempt |
| D017 | 2026-10-15 | M4 result | Temporal-minus-global weighted MAE +0.0048 mmHg, 95% interval [−0.1061, +0.1161]; frozen outcome inconclusive | Keep matched global as comparator; M5 remains a separately scoped user-requested readout study |
| D018 | 2026-10-15 | User-authorized M4 extra exploration | Run both architectures at maximum LR 0.002/0.004/0.008, seeds 0/1/2 and 32 epochs; monitor clean train/validation each epoch; retain final, earliest best-validation and one rolling recovery checkpoint | 18 new fits in a separate protocol/namespace; epoch 32 primary, selected epochs secondary; completed M4 and M5 scope preserved |
| D019 | 2026-10-15 | M4 extra result | Complete all 18 fits; LR 0.002 final ensembles 7.0168 global / 7.0184 temporal, selected-checkpoint ensembles 6.7867 / 6.8448; all seven weighted contrast intervals include zero | No observed benefit from higher rates or temporal tokens; retain selection caveats and both technical recovery archives; M5 needs a separate common recipe |
| D020 | 2026-10-16 | User-confirmed M5 protocol | Keep final epoch primary and best-validation secondary; use maximum LR 0.002 and 32 epochs; reuse six verified M4 controls and train six new CLS-only models | Remove only bypass-only projections and narrow the head; 361,794 versus 417,218 active parameters; preserve all historical files and report capacity/selection limits |
| D021 | 2026-10-16 | M5 result | CLS-only final weighted MAE 7.0064 global / 7.1585 temporal versus 7.0168 / 7.0184 controls; all weighted contrast intervals include zero, with target-specific tradeoffs | No clear weighted benefit, equivalence or automatic promotion; retain comparator and require a separate M6 recipe/scope decision |
| D022 | 2026-10-16 | User-directed next exploration | Start with one CNN embedding per individual jointly R-aligned ECG/PPG beat, timestamp encoding and across-beat attention; defer within-beat patch attention | Plan `beat_sequence_v1` as BS1–BS4 before M6; new raw-derived cache and sequence-summary fusion token retain the existing five global context paths |
| D023 | 2026-10-16 | Protocol requirement | Distinguish retaining individual beats from providing chronological timing; audit training inputs before fixing sampling, normalization, controls and fit budget | No inference that M4/M5 ruled out beat-sequence information; this guide update does not launch extraction, fitting or final refit |
| D024 | 2026-10-16 | BS1 frozen protocol | K32 whole-minute rank-stratified beats; common recording/channel scaling; new CNN without normalization/dropout; four arms separating averaging location from timestamp-aware attention | 12 fits at LR 0.002, 32 epochs, seeds 0/1/2; final primary/best secondary; 17,664 development updates, no fitting at BS1; existing five context paths and all historical methods preserved |
| D025 | 2026-10-16 | BS1 numerical acceptance gate | Accepted 720-subject audit and final full instrumented replay are exact, but earlier scalar-feature failures occurred before their downstream arrays were checked; later successes cannot establish the rejected calls' waveform impact | Preserve all incidents and fixed tolerances; leave final BS1 acceptance open until the discrepancy is isolated or extraction is made reproducible; no production-cache acceptance or model fitting through the gate |
| D026 | 2026-10-16 | User-directed later study | Explore attention between separate ECG and PPG beat tokens after the simpler joint-beat model | Do not expand BS1–BS4; BS2 retains joint five-channel inputs |
| D027 | 2026-10-16 | BS2 incident evidence | Actual rejected extraction affected paired IR waveforms; copied-input single-bit-equivalent perturbation reproduces all 19 retained arrays; two single-pass attempts excluded | Preserve both attempts and investigations; do not call the issue scalar-only or its underlying cause resolved |
| D028 | 2026-10-16 | BS2 operational acceptance amendment | Require two independently loaded raw arrays and two exact extractions per recording, unchanged original parent tolerances, retained per-record proofs, and independent verification | Accept only newly guarded data; fail and retain both traces on disagreement; explicit checksum-bound technical review before missing-subject re-execution; no auto-retry or promotion of single-pass shards; frozen BS1 scientific definitions unchanged |
| D029 | 2026-10-16 | BS2 completed data acceptance | All 3,620 labelled recordings and their dual-output proofs pass independent verification; ten rejected events and nine technical reviews retained; no scientific definitions changed | BS3 may consume the accepted prepared bundle; original runtime cause remains unresolved and all future raw extraction requires the same guard; no models trained at BS2 |
| D030 | 2026-10-16 | BS3 bounded technical recovery | Two CPU invocations stopped before fitting: a native crash and a prepared-input replay rejection. Retain both incidents and zero-update accounting. An observed input-only replay matches saved BS2 evidence, without establishing a cause or fix | Permit one checksum-bound, observed CPU acceptance invocation with unchanged source, settings and exact checks; require all 32 planned CPU updates and two identical fits per arm, retain any new failure and stop. Reverify the completed 48-update CUDA evidence before aggregate acceptance. This BS3-specific decision does not resolve runtime reliability or launch BS4 |
| D031 | 2026-10-16 | BS4 bounded checkpoint recovery | C seed0 stopped before update 304 on a canonical-input hash mismatch. The retained CPU clone matches the expected hash, while the original observation differs; cause remains unresolved. Archive all interrupted evidence and count 27 discarded updates | Resume once from the verified epoch-6 checkpoint under the checksum-bound [review](../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0001_review.json), preserving completed A/B fits and unchanged source, settings and exact checks; stop and retain any further rejection |
| D032 | 2026-10-16 | Second BS4 bounded checkpoint recovery | A seed1 stopped before update 1,172 with another first-observation hash mismatch; the saved CPU clone matches the canonical hash. All four completed seed0 fits and the epoch-25 recovery state verify. Preserve the second archive and count 21 additional discarded updates, 48 cumulatively | Resume once from epoch 26 under a separate checksum-bound review with unchanged source, settings and exact guards; retain the unresolved runtime limitation and stop on any new rejection |
| D033 | 2026-10-16 | Third BS4 bounded checkpoint recovery | A seed1 stopped before update 1,464. Four completed fits and the epoch-31 checkpoint verify; saved CPU-clone hashes match the reference despite the differing first observation. Preserve 37 additional discarded updates, 85 cumulatively | Permit one recovery from epoch 32 under the [third review](../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0003_review.json), without scientific source, settings or guard changes; recurrent cause remains unresolved and any further rejection stops execution |
| D034 | 2026-10-16 | Fourth BS4 bounded checkpoint recovery | C seed1 stopped before update 1,120; six completed fits and the epoch-24 state verify. The saved batch matches the canonical reference. Preserve all 83 archive files and 15 additional discarded updates, 100 cumulatively | Permit one recovery from epoch 25 under the [fourth review](../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0004_review.json), retaining the recurrent unexplained first-observation mismatch and unchanged exact guards |
| D035 | 2026-10-16 | Fifth BS4 sampled-value investigation | C seed2 stopped before update 101; its retained waveform contains one changed float32 bit. A separate input-only preparation also rejected its validation ECG. A diagnostic using only the matching captured training partition reproduces all nine canonical batches and localizes the altered value; neither rejected input is accepted | Preserve all evidence and 8 further discarded updates, 108 cumulatively. The [fifth review](../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0005_review.json) permits one fresh fully checked input load and recovery from epoch 3; unchanged guards, no rejected-bundle training, no root-cause or runtime-repair claim |
| D036 | 2026-10-16 | Exact BS4 artifact restoration | Attempt 6 rejected a completed rolling recovery file with one changed bit and failed ZIP CRC; two archived copies match the original manifest. Preserve the damaged archive and restore only those exact original bytes. A subsequent evidence copy also failed and is retained separately | All ten completed fits verify after restoration. Incident 7 records the post-restoration inventory, not another training failure; its [review](../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0007_review.json) permits one guarded continuation. Zero new/discarded updates from either artifact event; runtime/storage/memory cause remains unresolved |
| D037 | 2026-10-16 | Final-fit BS4 checkpoint recovery | D seed2 stopped before update 1,222; eleven completed fits and the epoch-26 state verify, and the saved CPU clone matches the canonical batch. Preserve 25 additional discarded updates, 133 cumulatively | The [incident-8 review](../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0008_review.json) permits one guarded recovery from epoch 27; unchanged source/settings/checks and no root-cause claim |
| D038 | 2026-10-16 | Exact post-study archive restoration | Reporting rejected 16 changed bytes in one incident-4 archived prediction file. The completed study and incident-5 copy match the original manifest; preserve the damaged bytes before exact restoration | The [restoration receipt](../../results/track1/att_fusion/beat_sequence_v1/bs4_poststudy_archive_restoration_0001/restoration.json) verifies all 83 archived files afterward. Zero updates; completed scientific artifacts unchanged. Report attempt 2 passed; underlying cause remains unresolved |
| D039 | 2026-10-16 | Independent checker correction | First full acceptance stopped before replay because it selected load-time demographic fields from the raw cache. Preserve the failed receipt and checker version; independently reconstruct those fields with upstream semantics | The corrected checker passed all 669 tests and fresh acceptance with 24 exact saved-model replays; no training, report, statistical rule or tolerance changes |
| D040 | 2026-10-16 | Completed BS4 evidence | Final-primary B−A weighted difference +0.0933, 95% interval [−0.0150, +0.2028]; D−C −0.0383, interval [−0.1463, +0.0680]. Both are inconclusive under the frozen rule | Retain all twelve fits, secondary results and integrity limitations. No equivalence claim, automatic model promotion, final refit or M6 launch; next scientific scope remains separate |
| D041 | 2026-10-16 | User-authorized M6 development integration | Compare original upstream pipeline with the saved mean-beat best ensemble (seeds 0/1/2, epochs 11/23/9), sharing upstream LightGBM and training-only calibration; select the candidate's blend weight by the original eleven-candidate procedure | Freeze [the development protocol](06_pipeline_integration.md) before new blend results. Main endpoint is round-corrected weighted MAE; all stages/seed diagnostics/subject-bootstrap intervals remain development-selection evidence. Zero new fits, inference or test predictions; preserve BS4 endpoints and defer final-refit recipe |
| D042 | 2026-10-16 | Completed M6 development integration | Mean-beat hybrid selects neural weight 0.7 and improves corrected weighted MAE from 6.5876 to 6.4282; difference −0.1594, conditional 95% interval [−0.3129, −0.0133]. Original pipeline reproduced exactly; all three seed diagnostics favor the candidate | Retain all results as development-selection evidence; checkpoint/architecture/LR selection uncertainty is outside the bootstrap. Preserve original pipeline and BS4 results; final-refit duration/ensemble policy remains separately scoped |
| D043 | 2026-10-16 | User-authorized final submissions and explicit training-duration choice | Refit Mean Beats on all 900 labelled subjects with five seeds 1000–1004, each for 11 epochs (median development best epoch), preserving the first 11 epochs of the 32-epoch LR schedule. Reuse full-data upstream LightGBM; keep neural weight 0.7 and both standard/high-BP postprocessing outputs | Freeze the separate final recipe before fitting. 3,135 planned updates; no validation checkpoint selection, test feedback, extra search or uploads. Preserve existing methods and submissions; independently verify new 401-row outputs |
| D044 | 2026-10-16 | Full-data runtime-integrity failures | Preserve seed 1000 and seed 1001's verified epoch-2 state. Three monitoring failures reject 171 uncommitted updates; a later diagnostic also fails saved-input replay before GPU computation. Fixed-input checks passing in isolation do not resolve the cause | Stop identical production-retry cycles and diagnose a concrete runtime remedy before reviewed continuation. Keep the user's five-seed/11-epoch recipe and all exact guards; no partial-ensemble submission or completed-experiment claim |
| D045 | 2026-10-16 | User-authorized separation of diagnostics and ordinary training | Add a v2 runner without routine canonical batch/reconstructed-tensor hash requirements; retain exact artifact/identity checks and structural/finite safeguards. Preserve per-epoch metrics, commit training state before monitoring, and make numerical diagnostics an independent command | Supersedes D044's exact-input execution requirement for the new version only. Preserve every old source/result and unresolved-cause record; reuse verified preparation, start all five neural seeds afresh, keep all scientific settings and frozen blend, and require separate saved-prediction acceptance before delivery |
| D046 | 2026-10-16 | Completed v2 final application | Five fresh seeds completed 11 epochs each with 3,135 updates and no discarded training updates. Saved-model replay matches every train/test prediction and both submission files exactly; independent scientific acceptance and preservation passed | Deliver the standard and high-BP 401-row submissions locally. The first v2 loader launch performed zero updates and its correction is recorded separately. Earlier runtime causes remain unresolved; no historical milestone, scientific recipe or development result is revised |
| D047 | 2026-10-19 | User-authorized saved-prediction baseline | Combine updated archived LightGBM with accepted Mean Beats predictions. Compare updated GBM/FusionNet and original GBM/Mean Beats using the same weight selection after subject averaging and training-derived round correction; report fixed 1.3/1.7 alternatives separately | Freeze protocol before candidate scores; zero new fits or inference. Preserve historical methods and results. Reusing the archive inherits its all-1,000-subject age-feature policy and externally leaderboard-informed 1.7 factor; development scores are not independent test estimates |
| D048 | 2026-10-19 | Completed updated-LightGBM baseline | The selected 0.5 Mean Beats / 0.5 updated LightGBM blend has corrected weighted MAE 6.3264. Difference versus updated GBM/FusionNet is −0.0896 [−0.2175, +0.0336]; versus original GBM/Mean Beats under the same revised rule is −0.1014 [−0.2420, +0.0456] | Both intervals include zero; no automatic promotion or test-performance claim. All 54 arrays, 33 blend candidates, two paired bootstrap contrasts and three 401-row submissions independently verified. All 19,875 historical files and 63 package versions preserved; 840 tests pass |

## Maintaining this guide

Update the metadata, ledger and record index whenever a milestone changes
status. Add a dated decision when scientific scope or a design choice changes,
with its reason and supporting record. Preserve superseded decisions and frozen
experiment configurations; identify their replacements rather than rewriting
history. Keep detailed run narratives out of the hub.

Mark work Complete only when its stated deliverables and checks are available.
Distinguish implementation completion from execution completion and scientific
outcome. A code-only milestone, a failed run, and a completed negative study
must not share an ambiguous "done" label. Later explicit user instructions
take precedence over this roadmap and should be reflected here.

## Immediate next action

Review the [updated-LightGBM/Mean-Beats comparison](12_updated_gbm_mean_beats_results.md)
and its [accepted report](../../reports/track1/att_fusion/updated_gbm_mean_beats_v1/20261019_saved_predictions_v2/README.md).
The three local submissions use the frozen 0.5 neural share with standard,
1.3-stretch and 1.7-stretch postprocessing. They reuse full-data model predictions;
no new fitting or inference was needed. No submission was uploaded, and test
performance remains unknown. Lower validation error is development-selection
evidence; both predeclared comparison intervals include zero.

Preserve all historical experiments, including the original M6 0.7-weight
Mean Beats submissions and earlier runtime incident records. The new comparison
does not revise them or identify the cause of past numerical issues. Optional
diagnostics stay separate from ordinary training. Separate ECG/PPG beat-token
interaction and a reusable trained updated-GBM bundle remain future work.

## Change log

| Date | Change |
|---|---|
| 2026-10-19 | Completed D047/D048: isolated saved-prediction runner, independent verifier and report; 840 tests pass. Selected a 0.5/0.5 blend with corrected weighted MAE 6.3264; both conditional comparison intervals include zero. All 54 arrays and three 401-row standard/1.3/1.7 submissions verified; three archived upstream CSVs reproduce byte-for-byte. Preserved 19,875 historical files and 63 package versions. Zero new fits, inference or uploads. First report retained after a configuration-link-only correction; scientific outputs unchanged. |
| 2026-10-19 | Authorized D047 and froze the separate updated-LightGBM/Mean-Beats saved-prediction protocol before new candidate scores. New preservation snapshot verifies the previous 19,739 protected files and extends protection to 19,875 historical files; all 63 installed distributions remain unchanged. Implementation and independent verification are in progress. |
| 2026-10-16 | Completed D045/D046: isolated ordinary-training runner and optional diagnostics, 811 passing tests, GPU recovery smoke, five fresh full-data fits with 3,135 updates and no discarded production updates. Both 401-row submissions pass independent acceptance and exact saved-model replay; curves inspected, all 19,739 protected historical files and 63 package versions unchanged. Retained the zero-update first v2 launch and documented its source-sample timestamp guard correction; underlying earlier runtime causes remain unresolved. |
| 2026-10-16 | Authorized D045 and added a separate v2 execution policy/configuration. Ordinary fitting omits canonical batch and reconstructed-tensor hash gates, keeps artifact/identity/finite checks, and commits epoch state before monitoring. Existing data and scientific settings are reused; all five neural fits start fresh. Historical v1 remains incomplete and unchanged. Preservation snapshot covers 19,739 files and 63 installed packages. Implementation and verification are in progress. |
| 2026-10-12 | Established the `att_fusion` development guide, baseline anchors, representation contract, proposed comparisons, milestone roadmap, preservation/evaluation principles and progress/decision records. No method implementation or training started. |
| 2026-10-12 | Completed M1 input audit and froze the first matched comparison, six-fit budget and advancement rule. Added detailed protocol, configuration and evidence links; M2 is next. No new model implementation or training. |
| 2026-10-15 | Completed M2: isolated paired-input package, `prepare`/`verify`, exact full-cache preprocessing and saved-state replay, relocation and preservation evidence; all 215 tests pass. Recorded a resolved buffered-read integrity event without altering dataset bytes or checks. M3 is next; no new model implementation or training. |
| 2026-10-15 | Added the user-requested M5 readout study: CLS-only versus CLS plus original global summaries in both token designs. Updated roadmap, ledger and decision log; detailed protocol and fit budget remain for M5, and the frozen M3/M4 experiment is unchanged. |
| 2026-10-15 | Completed M3: both matched models, frozen training/inference interfaces, provenance-bound checkpoints and strict replay. CPU acceptance and all 266 tests pass; 4,311 protected files and installed versions remain unchanged. Retained an unexplained first-attempt replay interruption and documented the successful fresh strict retry. M4 full fits and validation comparison remain unexecuted. |
| 2026-10-15 | Completed M4 on RTX 4090: six accepted eight-epoch fits, independent exact checkpoint replay and bootstrap verification, aggregate report and resource measurements. Outcome inconclusive. Preserved one excluded technical attempt and reused five fits after the same-seed restart; seven full fits total. All 318 tests pass; 4,396 protected files and 63 installed package versions remain unchanged. M5 protocol is next; no M5 fits or final refit performed. |
| 2026-10-15 | User authorized separate M4 extra exploration before M5: 18 fits, 32 epochs and three peak learning rates, per-epoch train/validation metrics, one best-validation checkpoint and compact recovery storage. Added isolated implementation and frozen protocol. CUDA exact recovery/monitoring checks and 366 tests pass; original 4,700 protected files and 63 package versions remain unchanged. Full grid running. |
| 2026-10-15 | Completed all 18 extra fits and 36 exact final/best checkpoint replays; independently verified all epoch metrics and seven bootstrap contrasts. LR 0.002 led descriptively; larger rates and temporal tokens showed no advantage. Preserved two transient-checksum incident archives and resumed from verified epoch boundaries; 42 discarded updates recorded separately. Retained 54 checkpoints (208.02 MiB). All 371 tests pass; 4,700 protected files and 63 installed package versions unchanged. M5 protocol is next. |
| 2026-10-16 | User confirmed final-primary/best-secondary M5 policy. Froze the separate readout protocol and six-new-fit budget with six verified M4 controls; snapshot protects 5,076 historical files and 63 installed distributions. Isolated model, training, analysis and acceptance implementation is in progress. |
| 2026-10-16 | Completed M5: six uninterrupted GPU fits, six reused controls, 24 exact final/best checkpoint replays and all ten weighted/target contrast intervals. CLS-only offers no clear weighted-MAE benefit; retained target-specific tradeoffs and capacity limits. Six inspected figure sets, 18 new checkpoints (61.68 MiB), 433 passing tests, and all 5,076 historical files / 63 package versions preserved. M6 remains separately scoped. |
| 2026-10-16 | Added the user-requested simpler individual-beat exploration, `beat_sequence_v1`: new beat cache, shared per-beat CNN, timestamped across-beat attention and compact summary fused with existing global context. Added BS1–BS4, separate retention/timing questions, input/provenance requirements and planned record locations; deferred within-beat attention and M6. Documentation only; no new extraction, implementation or training. |
| 2026-10-16 | Implemented BS1 audit and froze four-arm/K32 protocol: 720 training subjects, 2,896 recordings, 208,880 individual windows; independent 37,443-check summary verification and a successful full instrumented replay. All 451 tests pass; 5,313 historical files and 63 package versions preserved. Retained earlier intermittent scalar-replay failures whose original beat-array impact is unknown; final BS1 acceptance remains blocked pending isolation/fix. No production beat cache or new development fits. |
| 2026-10-16 | Completed BS2 under D028: isolated beat cache/adapter, all 900 labelled subjects / 3,620 recordings, saved preprocessing, K32 sampling, timestamps/masks and exact five-view replay. Independent proof, relocation, resume and rejection checks pass; 548 tests pass and 11,823 historical files / 63 package versions are unchanged. Ten rejected events and nine reviews retained, two earlier single-pass cache attempts excluded. Underlying numerical cause remains unresolved; accepted data require two matching extractions. BS3 is next; no models trained or test inputs prepared. |
| 2026-10-16 | Completed BS3: all four individual-beat models, joint training, timestamp encoding, per-epoch monitoring and compact final/best/recovery checkpoints. All 32 CPU + 48 CUDA correctness updates, exact repeated/recovered states and saved predictions pass; 614 tests pass, 17,396 historical files and 63 installed distributions remain unchanged. Retained two pre-fit CPU failures with zero discarded updates; one observed execution passed after D030 review. Causes remain unresolved. BS4's 12 development fits and scientific validation curves have not run. |
| 2026-10-16 | Completed BS4: twelve 32-epoch GPU fits, 24 exact final/best checkpoint replays, per-epoch curves, eight subject-bootstrap contrasts and all four arms reported. Beat-retention and timestamp primary outcomes are inconclusive. 669 tests pass; 17,669 historical files and 63 package versions unchanged. Six training interruptions account for 133 discarded updates in addition to 17,664 committed; two exact artifact restorations and separate diagnostic/copy failures remain documented. A checker demographic-reconstruction bug was corrected without scientific changes. Integrity causes remain unresolved; M6 unstarted. |
| 2026-10-16 | User authorized M6 development integration. Froze the saved B-best ensemble (epochs 11/23/9), shared upstream LightGBM/calibration, eleven-weight selection and round-corrected primary comparison before computing new blend results. Snapshot protects 18,907 historical files and 63 packages. Isolated implementation/verification/reporting in progress; zero new fits or test application planned. |
| 2026-10-16 | Completed M6 development comparison: original pipeline reproduced exactly; selected mean-beat weight 0.7 improves corrected weighted MAE to 6.4282 from 6.5876. Independent verification covers 64 prediction arrays, six 10,000-draw bootstrap contrasts and report tables. All 698 tests pass; 18,907 historical files and 63 packages preserved. Three figure sets inspected; a legend-only layout revision retains the initial report and verification. Zero new development fits or test predictions; final recipe remains deferred. |
| 2026-10-16 | User authorized Mean Beats full-data test submissions and selected five seeds with 11 fixed epochs using the 32-epoch schedule prefix. Froze D043 and the separate final protocol/configuration, protecting 18,979 historical files and 63 package versions. Isolated test preparation, training and saved-pipeline prediction implementation in progress; RTX 4090 access verified outside the sandbox. |
| 2026-10-16 | Implemented full-data preparation/fitting/prediction, independent verification and reporting; 754 tests pass. Guarded test extraction covers all 401 rows and independently matches the retained earlier cache byte-for-byte. Fixed an isolated repeated-decompression bottleneck with exact tensor parity. GPU execution is blocked after seed 1000 completed and seed 1001 committed two epochs: 741 retained updates plus 171 discarded, 912 actually executed. Native crashes, extraction mismatches and subsequent input-replay failures remain unresolved. All 18,979 protected historical files and 63 packages are unchanged. No Mean Beats final submissions were generated; D043 remains unfinished. |
