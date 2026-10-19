# M1 — Paired-input audit and first comparison protocol

| Field | Value |
|---|---|
| Method / study | `att_fusion` / `temporal_patch_v1` |
| Date | 2026-10-12 |
| Status | Complete: accepted input audit passed; comparison protocol frozen |
| Scope | Input audit and frozen comparison specification; no new model implementation or fitting |
| Governing document | [Development guide](README.md) |
| Machine-readable specification | [temporal_patch_v1.yaml](../../configs/methods/att_fusion/temporal_patch_v1.yaml) |
| Parent method | Upstream hybrid reproduction at commit `f6b0c58c47bd7a958dab013472b2908128d65020` |

## Question and boundaries

Does preserving local ECG and PPG features until after attention improve raw
recording-level BP prediction over compressing the same features before
attention? M1 establishes usable paired inputs and fixes the first comparison.
It provides no evidence yet that the new architecture improves prediction.

The comparison has exactly two new variants, three seeds each, and eight epochs
per fit. The historical upstream network remains a separate reference. No
LightGBM fitting, blend selection, postprocessing, internal cross-validation,
final refit, competition-test prediction or additional architecture search is
part of this first comparison. M2 builds the adapter; M3 builds the models;
M4 executes the comparison after their correctness checks.

## Input identity and audit contract

Reuse the existing completed cache through the unchanged verified
[cache loader](../../src/bp_monitor_hybrid/extraction.py). No new extraction is
needed for the proposed inputs. Representative re-extraction is an audit only;
it must not replace or modify the parent cache.

| Identity | SHA-256 / value |
|---|---|
| Parent cache fingerprint | `f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72` |
| Parent `manifest.json` | `00a2305228d80694d6ed019be1c1f03059e5a66a19370db404178e66ae4f6675` |
| Frozen split file | `57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a` |
| Pinned upstream source manifest | `1ebf7de2b949f682f733664e536b5f2c291d81a604728cdfeae5c2106b8d764b` |

The original split records the earlier classical-feature cache fingerprint.
Keep that file intact. A new method manifest must reference its SHA-256 and the
hybrid parent-cache identity separately, joining by recording ID rather than
reusing row positions from another feature bank.

Verify the full input inventory, official-loader identity, targets and cache
checksums. Then restrict waveform diagnostics, representative selection and
preprocessing fits to the exact **720 subjects / 2,896 training recordings**.
Verify that the remaining labelled rows match the exact **180 subjects / 724
validation recordings**, with no subject overlap. The 401 test rows enter
inventory-integrity checks only. No diagnostic example is selected using BP
values, validation performance or test signal quality.

The reproducible audit entry point is
[audit_track1_att_fusion_m1.py](../../scripts/audit_track1_att_fusion_m1.py).
Its [accepted aggregate findings](../../docs/methods/att_fusion/m1_input_audit_accepted.json)
and local evidence locations are recorded below. The audit is not the M2 data adapter and does not establish
correctness of an adapter that has not yet been written.

## What is paired, and what is not

The upstream [extractor](../../src/bp_monitor_hybrid/upstream/01_extract.py)
stacks ECG and four site-averaged PPG wavelengths **before** taking heartbeat
crops. In each crop, all five channels use the same R-peak index, start/end
samples and retained-beat selection. The averaging and quarter-minute fallback
are also shared. This is the basis for the proposed pairing.

| Stream order | Input per selected view | Reference / role |
|---|---|---|
| `tab` | 309 values | Upstream 159 standardized values plus 150 missingness flags; includes engineered features, demographics, medication and recording round |
| `ppg_morph` | 16 × 120 | Original PPG-upstroke-aligned morphology input, four sites per wavelength |
| `ecg_r` | 1 × 120 | Channel 0 of the jointly R-aligned cache |
| `ppg_r` | 4 × 120 | Channels 1–4 of that same cache: infrared, red, green, blue; each averages four sites |
| `acc` | 3 × 120 plus 7 scalars | Upstream R-aligned acceleration and movement/posture descriptors |

The cached `ecg` field has shape `recordings × 5 views × 5 channels × 120`.
Select a view while it is still a single five-channel field. Add training noise
to that combined field, then split its channels into `ecg_r` and `ppg_r`.
Separate sampler entries before view selection are forbidden: the inherited
sampler would choose independent quarter views.

The paired crop spans −0.2 to +1.0 seconds relative to R; 500 Hz samples are
averaged in blocks of five to obtain 120 samples at 100 Hz. Its nominal time
grid is `−0.2 + 0.01*i` seconds, `i=0..119`; the actual five-sample bin centers
are 4 ms later. Both channels retain the same grid. PPG's later rise must stay
later; do not shift it to coincide with R.

`ppg_morph` uses a different anchor (−0.3 to +0.9 seconds from PPG upstroke).
It therefore stays a global context token. ACC also stays global: its beat
selection is not an assertion of identical paired ECG/PPG averaging. No shared
temporal positional code is assigned to either context branch.

Cache storage remains float16, followed by float32 loading. Preserve upstream
amplitude preprocessing: channelwise centering/scaling for PPG; ECG divided by
its maximum absolute amplitude; acceleration divided by five and clipped to
±5. These operations do not move samples. Tabular/scalar means and sample
standard deviations come only from the 2,896 training rows; preserve clipping
and zero imputation. Replace upstream's hard-coded BP means with the training
partition's target means, saved as float32, and retain target scale 12.

### Availability and fallback

Retain every recording. `ecg_ok` governs availability of both paired streams
and ACC, including accepted PPG-guided R detection. Keep the original PPG
morphology stream available under upstream behavior. A failed extraction must
retain its fallback row and be reported; it must not silently disappear.

An unavailable or training-dropped stream contributes one learned missing
vector. Its global bypass uses the same missing vector. Its attention token
receives stream identity but no time position. In the temporal model, its first
slot contains this vector and the remaining 29 slots are masked as attention
keys; padded query outputs are discarded. Do not repeat a missing vector 30
times as valid keys. CLS and the always-present tabular token ensure a valid
attention sequence.

Zero-valued acceleration is not an additional availability classifier. The
training inventory includes 12 zero-ACC inputs with usable R detection; retain
the inherited `ecg_ok` gate and report that limitation. Zero values alone do
not establish whether a sensor is absent or the processed waveform is flat.

Within upstream extraction, a quarter with fewer than three in-bounds R crops falls
back jointly to the whole-minute paired template. These five views are not
five independent observations. With at least three crops but fewer than three
passing the quality mask, the upstream average instead uses all crops from that
quarter. A shared R reference verifies the extraction's
indexing, not the physiological correctness of every detected peak or hardware
synchronization. Guided detection, filtering and beat averaging limit claims
about precise physiological delays.

## Frozen matched architectures

Variant names are **`matched_global_v1`** and **`temporal_patch_v1`**. They have
the same input inventory, trainable modules, initialization procedure, global
bypass, attention depth and regression head. They differ in whether paired
temporal tokens are averaged immediately before attention.

### Common encoders

Keep the upstream tabular, PPG morphology and ACC encoders. Replace the one
joint five-channel timing encoder with separate ECG1 and PPG4 encoders in
**both** variants. Each uses the upstream width-48 convolutional backbone:

```text
waveform + 4 × first difference (prepend first sample)
  → Conv(k7,s1,48) → Conv(k5,s2,48)
  → Conv(k5,s1,96) → Conv(k3,s2,96)
  → H: 96 channels × 30 positions
```

Every block retains upstream padding, convolution bias, BatchNorm and GELU.
The derivative input and overlapping convolutions are preserved. A position's
nominal center advances four input samples (40 ms); its convolutional
receptive field spans 23 input positions, with the derivative additionally
depending on the preceding sample. It is not an isolated nonoverlapping
40 ms segment, and edge positions include padding.

For each paired stream compute two representations from the same feature map:

1. **Global bypass:** concatenate temporal mean and maximum (192 values), then
   upstream dropout 0.2 → Linear(192,64) → GELU. Call this vector `g`.
2. **Attention tokens:** transpose to 30 × 96, then dropout 0.2 →
   Linear(96,64) → GELU independently at each position. Call these `X_j`.

Neither path is detached. Both paths exist and receive gradients in both
variants. The global control uses the local projection too; it does not gain
an unused or frozen parameter block.

### Positions, compression and fusion

Use the same fixed sinusoidal encoding for both paired streams. For
`j=0..29`, `p=j−5`, `k=0..31`:

```text
PE[j, 2*k]   = sin(p / 10000**(2*k/64))
PE[j, 2*k+1] = cos(p / 10000**(2*k/64))
U_j = X_j + PE_j
```

`p=0` is the nominal R position. The 4 ms bin-center offset is common to both
streams; this coordinate does not promise timing precision finer than the
processed data support. Positions introduce no learned parameters.

| Component | Matched global | Temporal patch |
|---|---|---|
| ECG attention input | Mean of its 30 `U_j` | All 30 `U_j` |
| R-PPG attention input | Mean of its 30 `U_j` | All 30 `U_j` |
| Context attention inputs | TAB, PPG morphology and ACC global vectors | Identical |
| Sequence order | CLS, TAB, PPG morphology, ECG, R-PPG, ACC | Same order, with each paired stream expanded in increasing time |
| Sequence length, including CLS | 6 | 64 |
| Original global vectors supplied to head | Five × 64 | Identical five × 64 |

The control averages positions **after** adding the same encoding. Its mean
position code is a constant; it cannot preserve location-specific content.
This makes compression before attention the declared difference. It is not a
separate comparison of position encodings or attention types.

Add a learned stream identity (five 64-dimensional vectors, initial normal
standard deviation 0.02) to each attention input after compression/expansion.
Initialize CLS and five missing vectors to zero. Use two upstream-style
Transformer encoder layers: width 64, four heads, feed-forward width 128,
dropout 0.2, pre-normalization and GELU. Preserve upstream-style construction
by cloning the initialized layer for the two-layer stack, without a special
reinitialization. Both matched models start with identical state for a seed.

This is joint multimodal **self-attention**, with no causal mask or fixed
ECG–PPG delay mask. Every present paired token can attend across times and
streams. The second layer allows CLS to read the first layer's updated local
representations. Concatenate final CLS with the five original, availability-
masked global vectors (no type or position additions in this bypass):
dropout 0.2 → Linear(384,96) → GELU → dropout 0.2 → Linear(96,2).

Both variants are analytically **417,218 trainable parameters**. M3 must verify
this from instantiated models. The untouched historical network has 289,634
parameters, verified by instantiation without fitting. The new pair is about
44% larger than that reference; a historical comparison alone cannot isolate
temporal-token benefit. Attention matrices contain approximately 114 times as
many entries at sequence length 64 as at 6; this is not a prediction of total
training time or memory. Measure actual costs in M4.

## Fixed training and inference recipe

Retain the upstream eight-epoch training mathematics and final-epoch checkpoint
policy. The [configuration](../../configs/methods/att_fusion/temporal_patch_v1.yaml)
records optimizer/scheduler defaults explicitly for the existing environment.

| Setting | Both new variants |
|---|---|
| Training rows / targets | Exact 2,896 frozen IDs; SBP then DBP |
| Seeds | 0, 1, 2; average predictions, not metrics, for the ensemble |
| Epochs / checkpoint | Eight / final; no early stopping or epoch selection |
| Batch size | 64; 46 updates per epoch, final batch 16; 368 updates per fit |
| Optimizer | AdamW, maximum LR 0.002, weight decay 0.05 |
| Schedule | Upstream OneCycleLR, `pct_start=0.15`, 368 steps |
| Objective | Mean of `0.6*abs(SBP error) + 0.4*abs(DBP error)` in centered/scaled units |
| Gradient clipping | Global norm 1.0 |
| Input noise | Independent Gaussian standard deviation 0.03 on normalized PPG, combined ECG/PPG and ACC |
| Modality dropout | 0.15 independently for PPG morphology, the paired group, and ACC; TAB never dropped |
| Inference | Same fixed view across all streams; average five view predictions; batch size 512; no augmentation |
| Numeric/backend | Float32, no mixed precision, four CPU threads; choose CUDA if available otherwise CPU and record it |

Each training recording independently draws a uniform view from 0–4 for each
of the original PPG, combined ECG/PPG and ACC arrays. ECG1 and R-PPG4 share the
combined draw and the paired-group dropout decision. Actual missingness and
dropout multiply availability; the paired group cannot accidentally retain one
of its streams. The ACC dropout draw is independent of the paired-group draw,
although actual `ecg_ok` availability is shared.

Use a separate CPU Torch generator seeded `10000 + model_seed` for all data
randomness. In each epoch draw the row permutation; in each batch draw views
in PPG/combined-ECG/ACC order, Gaussian noise in that order, then dropout masks
in PPG/paired/ACC order. Draw for all rows, including missing inputs. Transfer
these batches/masks to the chosen device. Both variants must receive identical
orders, views, noise and availability masks for a seed.

Seed model initialization/dropout with Torch and NumPy seeds 0/1/2 separately.
Attention dropout can differ because sequence lengths differ. Isolating data
randomness prevents this from silently changing later input augmentation.
This random-stream organization, paired dropout, new attention masks and two
layers are explicit adaptations from upstream, shared by the matched models.

Choose one backend for the entire comparison, without mixing CPU/CUDA fits in
one ensemble. Require deterministic algorithms and fail on unsupported
nondeterministic operations; enable cuDNN determinism, disable cuDNN
benchmarking and TF32, and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA
initialization. This explicit numerical policy is shared by the two new
variants; it is not a claim of bitwise parity with historical upstream fits.
Record source, package versions, device and resolved backend settings. No
dependency changes are planned. Training-only smoke checks in M3
may verify gradients and replay; they cannot select settings by validation
accuracy. Technical failures stop the affected comparison, are logged, and
may be repaired/restarted from the original seed; unfavorable results may not
be replaced by new seeds or longer training.

## Budget, scoring and predeclared decision

Run six development fits: two variants × seeds 0/1/2. Reuse historical saved
predictions solely as the historical anchor. Do not retrain that reference as
an undeclared third search candidate. Keep all six histories and per-seed
predictions. Evaluate only after final-epoch fits, on the exact frozen 724 IDs.

The primary endpoint is **raw recording-level neural weighted MAE in mmHg**:
`0.6*SBP_MAE + 0.4*DBP_MAE`. Report each target, each seed and the mean-prediction
ensemble. No subject averaging, round offsets or LightGBM blend enters this
endpoint. Denote the ensemble difference by `Δ = temporal − matched_global`;
negative values favor temporal tokens.

Compute a paired subject-cluster bootstrap with 10,000 draws, NumPy
`default_rng(20261012)` and sorted frozen validation subject IDs. Each draw
samples 180 subjects uniformly with replacement and includes all recordings
for every sampled subject, with multiplicity. Recompute recording-weighted
MAEs for both fixed ensembles on the same draw. Use the 2.5th and 97.5th
percentiles of Δ with linear interpolation. Do not average subject MAEs equally
or bootstrap individual recordings/seeds/tokens as independent subjects.

Let `ε=1e−9`, a numerical tie tolerance, **not** a clinically meaningful effect:

| Outcome | Predeclared rule | Follow-up implication |
|---|---|---|
| Promising | Upper 95% interval bound `< −ε`, at least two of three paired seed weighted-MAE differences `< −ε`, and neither ensemble target MAE worsens by `> ε` | Temporal candidate qualifies for considering a separately scoped next study |
| Negative | Lower interval bound `> ε` | Evidence favors the matched global control under this split |
| Inconclusive | Every other case, including mixed seed/target behavior or interval overlap | Retain matched global as comparator; report the uncertainty without claiming benefit |

This rule deliberately avoids inventing a clinical improvement threshold. It
does not guarantee that a small gain is worth the compute; report the absolute
gain and resource cost together. It is a conservative advancement gate, not a
claim of formal confirmatory significance. A promising result does not trigger
automatic blending, extra fits or final refitting. Neither matched design is
automatically promoted to replace the existing deployed/historical baseline.

The bootstrap conditions on these fitted models and the reused development
split. It is not cross-validation and cannot remove model-selection bias.
Keep seed differences separate from this subject-sampling interval. No new
`att_fusion` candidate validation results were examined to choose this
protocol; historical validation evidence provides context only.

## Required records and acceptance for subsequent milestones

- **M2:** loader checks parent/source/environment identity; exact ID joins;
  train-only preprocessing; same-view split; shared quality/dropout masks;
  retained missing rows; synthetic timing and normalization checks. Persist
  new method provenance without editing either existing scientific package.
- **M3:** parameter counts and same-seed initial-state equality; 6/64 token
  shapes; correct missing-key masking; finite gradients on both branches and
  both projection paths; two-layer readout; identical augmentation schedules;
  save/load replay. Interrupted fits restart from their original seed.
- **M4:** six verified final checkpoints, training histories, full-precision
  per-seed/ensemble predictions, exact validation IDs, independent metric and
  bootstrap recomputation, model size/runtime/memory, all outcomes and protocol
  deviations. Prediction replay and source/environment preservation must pass.

Persist resolved configurations, feature order, fitted preprocessing, target
means, parent and split hashes, masks and seeds, plus each new source/run
identity. Refuse corrupt or incompatible resume and completed-output overwrite.
Record-local diagnostics stay in ignored results/reports trees; publish only
reviewed aggregate evidence and portable links.

## Execution evidence

**M1 completed on 2026-10-12.** The accepted audit's source checksum matches the
delivered script. All diagnostics below use training recordings only.

| Training-input finding | Recordings |
|---|---:|
| Usable direct ECG R reference | 2,010 |
| Usable PPG-guided R reference | 800 |
| Unusable R reference, paired ECG/PPG all zero | 86 |
| Total | 2,896 |
| Extraction failures | 0 |
| All-zero morphology PPG | 0 |
| All-zero ACC, including unavailable R | 98 |
| All-zero ACC despite usable R | 12 |

Thus paired inputs are available for 2,810 recordings (97.0%). About 27.6% of
all training recordings use guided R detection. That substantial fraction is
why a shared software reference must not be described as independent proof of
physiologically accurate ECG timing.

Seven representatives were chosen deterministically from training IDs using
input-quality categories: first direct, guided and unusable examples; all
three nonzero quarter/full equality candidates; and the first zero-ACC example
with usable R. No BP-based example selection was used.

- Re-running untouched upstream extraction reproduced every extracted feature
  scalar (including missingness), float32 shard template and float16 merged
  template exactly for all seven examples.
- Independent crop/beat/quarter reconstruction verified common time indices,
  quality masks and averaging across all five paired channels. All three
  nonzero quarter/full matches were confirmed whole-minute fallbacks. The
  zero-ACC example also exercised the distinct low-quality-beat fallback.
- Actual upstream preprocessing fitted on exactly 2,896 training rows produced
  309 tabular inputs, preserved paired peak sample indices, and retained zero
  unavailable pairs. This checks numerical indexing, not medical landmarks.
- Synthetic delays of 100, 200, 300 and 400 ms survived cropping, averaging,
  downsampling and amplitude normalization. Shared-view selection passed;
  deliberately splitting before the inherited sampler mismatched 52 of 64
  paired views. Boundary rejection, low-quality fallback, missing-ACC and
  forced extraction-failure row/target preservation checks passed.
- Pinned split/cache identities are enforced before output creation. Modified
  split rejection and nonempty-output refusal passed. Identical identity files
  worked at relocated paths; this limited check does not replace M2's full
  relocated-data loading tests.
- Before/after checks found **4,092 protected files and all 64 installed
  distributions unchanged**. The manifest covers the two original packages,
  frozen reproducibility files, historical runs/results/configurations, parent
  cache, dependency locks and selected shared provenance files. New `att_fusion`
  files are excluded. No package was installed or changed.
- Existing regression suites passed: **118 original tests and 52 hybrid
  tests**. These run their existing test fixtures; no `att_fusion` development
  fit, candidate selection or competition-test prediction was performed.

### Evidence locations

| Record | Location |
|---|---|
| Accepted portable counts, checks and provenance | [m1_input_audit_accepted.json](../../docs/methods/att_fusion/m1_input_audit_accepted.json) |
| Accepted local audit, selected IDs, preprocessing and checksums | `results/track1/att_fusion/temporal_patch_v1/m1_20261012_accepted/` |
| Representative direct/guided/unusable/fallback plots | `reports/track1/att_fusion/temporal_patch_v1/m1_20261012_accepted/paired_training_examples.png` |
| Local report explaining the plots | `reports/track1/att_fusion/temporal_patch_v1/m1_20261012_accepted/README.md` |
| Milestone document/configuration identities and final checks | `results/track1/att_fusion/temporal_patch_v1/m1_delivery_20261012.json` |

Participant IDs, BP values and waveforms are absent from the portable aggregate.
Two earlier completed audit snapshots (`m1_20261012` and
`m1_20261012_verified`) remain intact; the `_accepted` record includes the final
identity and preservation hardening and is authoritative for this milestone.

### Reproduction

In the existing `bp-monitor` environment, run from the repository root. The
default outputs already exist and are deliberately protected. Use fresh paths
for a repeat audit, for example:

```bash
python scripts/audit_track1_att_fusion_m1.py \
  --output results/track1/att_fusion/temporal_patch_v1/m1_repeat \
  --report-dir reports/track1/att_fusion/temporal_patch_v1/m1_repeat \
  --aggregate results/track1/att_fusion/temporal_patch_v1/m1_repeat_aggregate.json
python -m unittest discover -s tests -q
python -m unittest discover -s src/bp_monitor_hybrid/tests -q
```

`--data-root`, `--cache` and `--split` permit explicit paths while preserving
accepted content identities. No resume or training command is offered by this
audit script. The YAML is a frozen specification, not a claim that the future
`run_track1_att_fusion.py` entry point exists.

**Next milestone: M2.** Implement and verify the production paired-input adapter
against this contract, without changing the original methods or parent cache.
