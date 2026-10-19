# BS4 — Individual-beat development comparison

| Field | Value |
|---|---|
| Study | `att_fusion / beat_sequence_v1` |
| Date | 2026-10-16 |
| Status | Complete for recorded checks; both primary comparisons inconclusive |
| Scientific specification | [Frozen BS1 protocol](01_input_audit_and_protocol.md) and [configuration](../../../configs/methods/att_fusion/beat_sequence_v1.yaml) |
| Accepted inputs | [BS2 delivery](../../../docs/methods/att_fusion/bs2_delivery.json) |
| Accepted models | [BS3 acceptance](../../../docs/methods/att_fusion/bs3_model_acceptance.json) |
| Result namespace | `results/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1` |
| Report namespace | `reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1` |
| Acceptance | [Independent development acceptance](../../../docs/methods/att_fusion/bs4_development_acceptance.json) |
| Delivery | [Completed milestone receipt](../../../docs/methods/att_fusion/bs4_delivery.json) |

## Questions and matched arms

BS4 executes the frozen experiment using the accepted BS2 inputs and unchanged
BS3 models and fitting engine. All arms retain the same five context branches,
extra beat-summary token, outer attention and regression head. All encoders,
attention and head parameters train jointly from fresh initialization.

| Arm | Beat summary | Parameters | Purpose |
|---|---|---:|---|
| A — `average_waveform` | CNN of the average selected normalized waveforms | 495,554 | Early-averaging control |
| B — `mean_beat_embeddings` | Mean of individually encoded selected beats | 495,554 | Preserve beat-specific information through the CNN |
| C — `unordered_beat_attention` | Attention over individual embeddings without time codes, then masked mean | 529,026 | Attention-aggregation control |
| D — `timed_beat_attention` | Same attention with physical timestamp codes, then masked mean | 529,026 | Access to elapsed times and gaps |

The primary contrasts are **B−A** for averaging location and **D−C** for
timestamp access. Secondary contrasts are C−B and D−A. Negative MAE differences
favor the first arm. D−C tests access to position within the minute, temporal
order and physical gaps together; it does not isolate order alone. Every beat
jointly encodes ECG and four PPG channels. Separate-modality and within-beat
attention remain outside the frozen experiment.

The accepted historical M4 LR-0.002 matched-global predictions are a descriptive
anchor. That architecture has different inputs and capacity and is not a
matched control for the new beat branch.

## Execution contract

- Twelve new fits: four arms × seeds 0, 1 and 2.
- Train on exactly 720 subjects / 2,896 recordings and evaluate on exactly
  180 subjects / 724 recordings, using the frozen membership and ordering.
- Retain every recording, including short and unavailable beat sequences.
  Report full/short/missing coverage without changing the primary denominator.
- Thirty-two epochs and 46 updates per epoch: 1,472 updates per fit and
  17,664 planned development updates in total.
- Reuse frozen AdamW/OneCycle mathematics, maximum LR 0.002, batch size 64,
  float32, deterministic CUDA and the BS3-accepted backend.
- Use saved training-only preprocessing and target centering. Preserve K32,
  original timestamps, validity/presence masks, context augmentation and the
  independent context/beat sampling generators.
- All arms of a seed must match the same 1,472 canonical sampled-input hashes.
  New model training consumes the unchanged BS3 implementation.

No additional learning-rate/epoch search, cross-validation, blend selection,
postprocessing, all-subject refit or competition-test prediction is included.
No result automatically launches M6.

## Curves, checkpoints and predictions

After each epoch, save augmented training loss and learning rate, plus clean
full-training and validation predictions and SBP/DBP/weighted MAE. Monitoring
must preserve the training RNG, module modes and model buffers. Five context
views share one deterministic whole-minute beat sequence; the unchanged
float32 inference arithmetic produces unrounded recording-level predictions.

Final epoch 32 is primary. Earliest best validation is secondary, using an
improvement greater than `1e-9`, with no early stopping. Save final, best and one
rolling epoch-boundary recovery checkpoint per fit, rather than one checkpoint
per epoch. Store every epoch's predictions and metrics. Report individual seeds
and float64 averages of the three seed predictions, including learning curves.

## Comparison and interpretation

Use raw recording-level metrics on all 724 validation IDs:

`weighted MAE = 0.6 × SBP MAE + 0.4 × DBP MAE`.

For all four contrasts under both checkpoint policies, report target and
weighted differences, paired per-seed differences and 95% intervals from
10,000 whole-subject bootstrap draws. Use `default_rng(20261012)`, sorted
validation subjects, the same draws for every comparison, and linear
2.5th/97.5th percentiles. Sampled subjects retain all their recordings with
multiplicity; the endpoint remains recording-weighted MAE.

Apply the frozen advancement rule separately to each primary final-epoch
contrast. With numerical tolerance `1e-9`:

- **Promising:** the upper weighted interval is negative beyond tolerance,
  at least two of three paired seed differences improve, and neither ensemble
  target MAE worsens.
- **Negative:** the lower weighted interval is positive beyond tolerance.
- **Inconclusive:** otherwise.

Best-validation results cannot replace an unfavorable primary result. Intervals
are pointwise exploratory development-selection evidence, without multiplicity
adjustment or independent-confirmation claims. Accuracy differences alone do
not demonstrate a physiological mechanism.

## Verification, recovery and preservation

Independent acceptance must recompute epoch metrics, checkpoint choices,
ensembles, bootstrap contrasts and outcome classifications from saved original
targets and unrounded predictions. It must replay all 24 final/best checkpoints
on the accepted training and validation inputs and compare saved predictions
exactly. Record input/parameter identities, model resource use, checkpoint size,
coverage and every declared fit, including negative results.

BS3 retained a native crash and a prepared-input mismatch before fitting; their
causes remain unresolved. BS4 observes input verification before the unchanged
guard so a new mismatch can retain its actual dictionaries and same-call
arrays. Any failure stops the stage and preserves evidence. A resumed execution
requires explicit checksum-bound technical review, matching provenance and
verified epoch-boundary state; no automatic retry or tolerance change is
permitted. Count discarded or uncommitted updates separately from the planned
17,664. A later successful execution does not explain earlier failures.

The before snapshot protects **17,669 historical files and 63 installed
distributions**. Only the living development guide may change. Existing source,
scientific configurations, caches, split assignments, reports and model bundles
remain unchanged. New orchestration, analysis, reporting and verification code
is separate from BS3's accepted source closure. Shared-environment tests and
final checksum/package comparisons are required for completion.

## Execution evidence

All twelve declared GPU fits and the [sealed report](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/README.md)
are complete. The models trained jointly on the RTX 4090 for 32 epochs. The
report retains every arm, seed, epoch and both checkpoint policies.

| Arm | Final-epoch weighted MAE (primary) | Best-validation weighted MAE (secondary) |
|---|---:|---:|
| A — Average waveform | 6.9532 | 6.7585 |
| B — Mean beat embeddings | 7.0465 | 6.7537 |
| C — Unordered beat attention | 7.0635 | 6.8550 |
| D — Timed beat attention | 7.0252 | 6.8333 |

These are three-seed prediction-ensemble errors on all 724 validation
recordings, not averages of the seeds' MAEs. The final-epoch primary contrasts
are **B−A = +0.0933**, pointwise 95% interval **[−0.0150, +0.2028]**, and
**D−C = −0.0383**, interval **[−0.1463, +0.0680]**. Both are **inconclusive**
under the frozen rule. B−A improves in 0/3 paired seeds and D−C in 1/3.
This experiment does not establish a benefit from retaining individual beats
through the CNN or providing timestamps to beat attention. It also does not
establish that these representations are equivalent or universally unhelpful.

The secondary best-checkpoint comparison gives almost identical A/B ensemble
errors (difference −0.0048); its interval crosses zero. Best checkpoints fall
between epochs 7 and 23. The curves show continued reduction in clean training
error while validation performance plateaus with modest late worsening,
consistent with overfitting under this fixed 32-epoch schedule. No later
checkpoint or model is selected to replace the declared primary endpoint.

The [weighted learning curves](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/weighted_learning_curves.png),
[target curves](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/target_learning_curves.png),
[checkpoint comparison](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/checkpoint_comparison.png),
[paired contrasts](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/contrasts.png),
[optimization losses](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/optimization_curves.png)
and [learning rates](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/learning_rates.png)
are also available as SVGs alongside the report. Train/validation coverage is
2,698/672 full sequences, 112/26 short sequences and 86/26 unavailable
sequences. Every recording remains in the primary cohort.

The accepted fits contain 17,664 committed updates. Six interrupted fit attempts
discarded another 133 successful updates: **17,797 total identified successful
optimizer updates**, with no unknown discarded counts. There were 18 fit
attempts for 12 scientific fits. The 36 retained final/best/recovery checkpoints
occupy 259.33 MiB; the completed study occupies 449.24 MiB. Nine unique reviewed
incident/evidence archives occupy 2,507.85 MiB separately. These archives preserve
failure and recovery evidence, not additional selected models. See
[resources.json](../../../reports/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1/resources.json)
for per-fit timing, peak allocated GPU memory and exact accounting. Additional
diagnostic and post-study repair evidence below is outside that sealed report's
study-recovery storage total.

### Retained interruption and recovery

Attempt 1 stopped in C, seed 0, before update 304: the first sampled-batch hash
differed from its canonical reference. The subsequently saved CPU clone matches
the canonical hash. This does not reconstruct the bytes used in the original
hash call or establish a cause or repair. A/B seed 0 were already complete.
The C checkpoint at epoch 6 contains 276 updates; same-call counters show 303
successful updates, so **27 discarded updates** must be replayed. The rejected
304th update performed no forward pass or optimizer update.

The [read-only audit](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0001_audit.json)
verified the checkpoint, optimizer, scheduler, predictions, RNG and sources.
All 33 incident-bound files plus the incident itself were copied into a separate
[sealed archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0001_archive_v1/manifest.json).
[D031's review](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0001_review.json)
permits one recovery from epoch 7 with unchanged scientific code and checks.
The archive preserves the superseded checkpoint and partial-attempt evidence.

Attempt 2 stopped in A, seed 1, before update 1,172 with the same observable
pattern: the original hash disagrees, while the retained CPU clone matches the
canonical reference. All four seed-0 models verify. The epoch-25 checkpoint
contains 1,150 updates, versus 1,171 successful same-call updates. This adds
**21 discarded updates**, **48 cumulatively**; rejected update 1,172 did not run.
The [second audit](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0002_audit.json),
[57-file archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0002_archive_v1/manifest.json)
and [D032 review](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0002_review.json)
document one recovery from epoch 26. The second cumulative execution count is
7,038 durable + 21 newly discarded + 27 previously discarded = **7,086** updates.
Neither review establishes the cause of the recurrent observation mismatch.

Attempt 3 stopped in A, seed 1, before update 1,464. The intact epoch-31
checkpoint contains 1,426 updates, against 1,463 same-call successful updates.
The **37 additional discarded updates bring the cumulative count to 85**.
Again the saved CPU clone matches the canonical reference and the original
first observation does not. The [third audit](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0003_audit.json),
[61-file archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0003_archive_v1/manifest.json)
and [D033 review](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0003_review.json)
bind one recovery from epoch 32 with all guards unchanged. Cumulative execution
before that recovery is 7,314 durable + 37 newly discarded + 48 previously
discarded = **7,399** updates. Runtime reliability remains unresolved.

Attempt 4 stopped in C, seed 1, before update 1,120. The verified epoch-24
boundary contains 1,104 updates; 1,119 same-call successful updates imply
**15 additional discarded updates, 100 cumulatively**. The saved batch again
matches the canonical reference. Six completed fits verify. The
[fourth audit](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0004_audit.json),
[83-file archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0004_archive_v1/manifest.json)
and [D034 review](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0004_review.json)
bind one recovery from epoch 25. Cumulative execution before recovery is
9,936 durable + 15 new discarded + 85 prior discarded = **10,036** updates.

Attempt 5 stopped in C, seed 2, before update 101, after ten complete fits.
The epoch-2 boundary contains 92 updates, versus 100 same-call successful
updates: **8 newly discarded, 108 cumulatively**. Unlike the earlier four
incidents, the retained batch consistently reproduces the rejected hash. The
[fifth audit](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0005_audit.json)
and [124-file archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0005_archive_v1/manifest.json)
preserve that distinction.

A fresh input-only diagnostic stopped before sampling on a validation ECG
preparation mismatch; its [failure and actual arrays](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0005_sample_replay_v1/failure.json)
remain rejected. A separate [retained-array diagnostic](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0005_input_replay_audit.json)
confirmed the captured training partition's exact original identity and used it
only to reconstruct the nine batches of the interrupted epoch prefix. All nine
match their canonical hashes, and both sampling generators' before/after states
match the original rejection. All original batch fields except one ECG waveform
value match. At `[36, 11, 0, 39]`, recording `subject_0724_4`, the captured value
is `-0.12487170845270157`, versus reconstructed `-0.12487218528985977`:
one byte and one float32 bit differ (`XOR 0x40`). This describes the observed
discrepancy without locating its underlying cause. The failed diagnostic's
validation discrepancy remains independently rejected.

[D035's review](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0005_review.json)
allows one fresh, fully checked input load and recovery from epoch 3. Neither
rejected bundle is used for training. Batch 101 was stopped before a model
forward pass or optimizer update; the preceding checkpoint verifies. Cumulative
execution is 14,812 durable + 8 newly discarded + 100 prior discarded =
**14,920** updates. All diagnostic operations performed zero model updates.

An [independent retained-evidence verification](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0005_diagnostic_independent_verification.json)
checks those tensor bytes, all four before/after RNG arrays, archive bindings and
the recorded canonical prefix. It distinguishes directly rehashed tensors from
the earlier prefix's recorded hashes and performs no new sampling or fitting.

Attempt 6 passed input preparation but stopped while verifying the completed
C/seed0 `latest.pt`. The [artifact audit](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0006_audit.json)
found one changed byte/bit at file offset 9,921,980 (`0x65` to `0x25`) and a failed
ZIP CRC for `archive/data.pkl`. Both earlier archives 4 and 5 retain identical
original bytes that match the unchanged fit manifest and recovery receipt and
pass CRC. All other completed-fit files, including final/best checkpoints, match.
The [127-file damaged archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0006_archive_v1/manifest.json)
was preserved before [exact restoration](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0006_repair.json).
The restored file matches its original digest; no scientific model was refitted
or reselected, and no manifest expectation was rewritten.

Incident 7 is the post-restoration inventory, not a seventh execution failure.
The first attempt to copy its evidence changed one byte/bit in the *copy* of
B/seed2 `latest.pt` at offset 4,249,468; the source remained exact. That
[69-file partial archive and rejection](../../../results/track1/att_fusion/beat_sequence_v1/bs4_post_repair_archive_copy_rejection.json)
remain preserved. A fresh [128-file archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0007_archive_v2/manifest.json)
matches every source file. [D036's review](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0007_review.json)
links the failed artifact, exact restoration, failed copy and accepted snapshot
before one guarded continuation. All these artifact operations performed zero
optimizer updates; cumulative discarded training work remains 108. Stable
filesystem observations do not distinguish storage, page-cache, RAM or other
runtime causes. Integrity is established only for the recorded checks.

Attempt 7 stopped in D, seed 2, before update 1,222. Incident 8's
[audit](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0008_audit.json)
verifies all eleven completed fits, including the restored C/seed0 artifact,
and the epoch-26 recovery state. The captured CPU clone matches the canonical
batch on three inspections; the original observation differs. Its
[141-file archive](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0008_archive_v1/manifest.json)
and [D037 review](../../../results/track1/att_fusion/beat_sequence_v1/bs4_incident_0008_review.json)
bind one recovery from epoch 27. The 1,221 same-call updates versus 1,196 durable
updates add **25 discarded updates**, **133 cumulatively**. Total successful
execution before recovery is 17,388 durable + 133 discarded = **17,521**.

Attempt 8 completed the remaining epochs and sealed all twelve fits. The first
report invocation subsequently rejected one archived prediction file in the
incident-4 evidence copy. Sixteen consecutive bytes at offsets 267,184–267,199
differed and its ZIP CRC failed. The completed study file and an independent
incident-5 archive both matched the original incident-4 manifest and passed CRC;
all other incident-4 archived files matched. The damaged bytes and pre-repair
inventory were retained before copying the exact original bytes from a verified
source. The [post-study restoration receipt](../../../results/track1/att_fusion/beat_sequence_v1/bs4_poststudy_archive_restoration_0001/restoration.json)
binds the evidence and re-verification of all 83 archived files. No completed
study prediction, model, scientific source or manifest expectation changed.
The second report invocation passed. This is an additional zero-update artifact
restoration, separate from the one restoration inside the study's sealed
resource accounting. The recurring integrity problem's cause remains unresolved.

The [operational supplement](../../../results/track1/att_fusion/beat_sequence_v1/bs4_operational_supplement.json)
reconciles these additional events and binds 16 supplementary evidence files
(1,106,693,749 bytes). It records two exact artifact restorations in total,
one rejected evidence copy, one extra rejected input preparation and one
nine-batch retained-input diagnostic, without double-counting the sealed
report's archives. The earlier diagnostic verification records the checker
source versions present at that time; its data bindings remain exact, while
subsequent checker revisions have their own source identities.

### Independent acceptance

The first full [verification attempt](../../../results/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_verification_v1/failure.json)
stopped before any checkpoint replay or optimizer update. Its checker selected
derived demographic fields directly from the raw feature CSV, which does not
contain those fields. This is a checker implementation error, distinct from
the retained runtime integrity incidents. The correction independently
reconstructs the upstream demographic fields before checking training-only
normalization. The failed receipt and original checker/test bytes are retained;
the completed training sources, models, predictions and report are unchanged.

The corrected [second acceptance invocation](../../../results/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_verification_v2/verification.json)
passed with zero optimizer updates. It independently verified:

- All twelve fits, exact frozen population/order, training-only preprocessing
  and target centering, matched initialization, learning-rate/optimizer settings,
  1,472 canonical sampled-input hashes per seed and all committed epoch records.
- All **24 final/best saved models**, each on both complete training and
  validation partitions, with **exact float32 prediction and five-view
  arithmetic agreement**. No completed replay was reused from the failed check.
- **768 epoch/partition prediction pairs**, all checkpoint choices, three-seed
  ensembles, **48 report arrays**, all prediction CSVs and **eight bootstrap
  contrasts with 10,000 draws each**, including both primary classifications.
- The historical M4 reference, coverage, compute/storage and reviewed recovery
  accounting, without promoting that reference to a matched fifth arm.
- **17,669 protected historical files and 63 installed distributions**, checked
  before and after acceptance with no changes. The final delivery also rechecks
  the training source freeze, final checker/report freeze and artifact hashes.

All **669 regression tests pass**: 118 original-method tests, 52 hybrid tests
and 499 attention-fusion tests. The corrected checker includes independent raw
metadata reconstruction, missing-field rejection and training-only statistics
tests; the full suite was rerun after that correction. All six PNG figures
were visually inspected and agree with the report; corresponding SVGs are saved.

The [final source/test freeze](../../../results/track1/att_fusion/beat_sequence_v1/bs4_reporting_verification_source_freeze_v4.json)
and [preservation receipt](../../../results/track1/att_fusion/beat_sequence_v1/bs4_preservation_after.json)
are bound by the public acceptance and delivery receipts. Earlier source freezes
and failed execution evidence remain available. No existing scientific
configuration, method source, split, cache, fitted model or report was changed.

Acceptance applies to these recorded checks. Recurrent input/file integrity
failures remain unexplained; exact saved-model replay does not prove that no
undetected corruption occurred during fitting or establish general machine
reliability. These limitations accompany the exploratory results. The next step
is to review the evidence and explicitly scope another study or the M6 recipe;
BS4 does not select a winning beat model or launch integration, blending, final
refitting or competition-test prediction.

### Reproduction interfaces

Use the unchanged shared environment, run from the repository root, and choose
fresh output directories. The study refuses to replace completed results.

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python -u scripts/run_track1_att_fusion_beat_study.py study \
  --output results/track1/att_fusion/beat_sequence_v1/NEW_STUDY \
  --preservation-before results/track1/att_fusion/beat_sequence_v1/bs4_preservation_before.json \
  --device cuda:0

/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/report_track1_att_fusion_bs4.py \
  --study results/track1/att_fusion/beat_sequence_v1/NEW_STUDY \
  --output reports/track1/att_fusion/beat_sequence_v1/NEW_REPORT

/home/hshi/anaconda3/envs/bp-monitor/bin/python -Xfaulthandler -u scripts/verify_track1_att_fusion_bs4.py \
  --study results/track1/att_fusion/beat_sequence_v1/NEW_STUDY \
  --report reports/track1/att_fusion/beat_sequence_v1/NEW_REPORT \
  --output results/track1/att_fusion/beat_sequence_v1/NEW_VERIFICATION \
  --device cuda:0
```

The study accepts explicit prepared-input/configuration/cache/data/split paths.
An interrupted study requires `--resume --review <checksum-bound-review.json>`;
it never retries automatically. Reporting does no fitting or inference.
Verification does inference only and preserves failed attempts in fresh outputs.
