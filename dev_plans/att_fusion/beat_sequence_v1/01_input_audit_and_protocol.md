# BS1 — Individual-beat audit and comparison protocol

| Field | Value |
|---|---|
| Method / study | `att_fusion` / `beat_sequence_v1` |
| Date | 2026-10-16 |
| Status | Implementation and frozen protocol delivered; final reproducibility acceptance open |
| Governing guide | [Attention-based fusion](../README.md) |
| Scientific configuration | [beat_sequence_v1.yaml](../../../configs/methods/att_fusion/beat_sequence_v1.yaml) |
| Scope | Audit original individual beats and freeze the next comparison; no production cache, model implementation or fitting |

## Questions and bounded comparison

M4/M5 tested positions within heartbeat-averaged templates. Here we ask whether
retaining individual beat waveforms until after encoding helps, and whether
their actual timestamps add information beyond a collection of those beats.
This tests incremental information: all variants retain the original template
context and tabular HR/PAT/variability features. It is not a waveform-only study.

Freeze four new variants, three seeds each:

| Arm / configuration name | New branch computation | Role |
|---|---|---|
| A / `average_waveform` | Average selected normalized waveforms, then apply the joint CNN | Matched early-averaging control |
| B / `mean_beat_embeddings` | Apply the same CNN to each selected beat, then average embeddings | Retention comparison with A |
| C / `unordered_beat_attention` | Per-beat CNN, one self-attention layer without time codes, masked mean of updated tokens | Attention control |
| D / `timed_beat_attention` | Same as C, adding fixed physical-time encodings before attention | Simpler sequence candidate |

The two primary contrasts are **B−A** (location of averaging) and **D−C**
(access to timestamps). C−B is secondary because it adds learned attention
and capacity; D−A reports the complete representation change as a secondary
contrast. Negative differences favor the first model. Historical M4 predictions
are descriptive anchors, not matched controls for the additional branch.

BS4 has exactly **12 new fits**, seeds **0, 1, 2**, **32 epochs**, **1,472 updates
per fit** and **17,664 updates total**. No reused fit is a matched A–D control.
No additional learning-rate search, internal CV, blending, postprocessing,
all-subject refit or competition-test prediction is included. BS1 makes no
model fits. BS2 delivers the production input adapter; BS3 implements models
and training-only correctness checks; BS4 runs this development comparison.

## Input audit and immutable identities

Read original recordings with the official loader through the pinned upstream
runtime. Observe the unchanged extractor's five-channel `_stack` output before
`_template` averages its beats; restore any observation hooks in `finally`.
Verify the original features and five template views against the parent
extraction shards. Audit outputs are statistics and representative diagnostics,
not a replacement template cache or a production beat cache.

Waveform-template arrays must match exactly before float16 quantization. Compare
scalar features with `abs(actual−reference) <= 1e−12 + 1e−10*abs(reference)`,
requiring identical NaN/finite masks. Log every nonexact scalar value locally
and publish counts, affected feature names and maximum differences. Two initial
strict-equality attempts exposed intermittent scalar differences, including a
`ppg_regular` difference of about `2.99e−12`; their cause remains unresolved.
Both attempts are retained. This tolerance applies only to audit numerical
comparisons, never to source/input/cache hashes, identities, targets or the
feature values used by existing methods.

| Input | Required identity |
|---|---|
| Upstream commit | `f6b0c58c47bd7a958dab013472b2908128d65020` |
| Parent cache fingerprint | `f746ab28e8401e7d538bb82906e7c9b96823f74d1fba91f52c5233b0379d5d72` |
| Parent manifest SHA-256 | `00a2305228d80694d6ed019be1c1f03059e5a66a19370db404178e66ae4f6675` |
| Frozen split SHA-256 | `57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a` |

Raw file and loader hashes must agree with the original manifest. Join by
official recording ID, verify subject identity and targets, and stop on any
mismatch. Only the frozen **720 subjects / 2,896 training recordings** supply
waveform diagnostics or design statistics. Validation/test rows can enter
inventory integrity checks, not waveform-quality exploration. No new validation
predictions or performance results are inspected to choose this protocol.

The audit records full-minute and quarter counts, passing-quality counts,
upstream fallback counts, direct/guided/unavailable reference coverage,
timestamp ordering and gaps, candidate sequence-size coverage, and amplitude
variation before/after common normalization. Representative figures are chosen
by signal availability/quality, never by BP values. Their participant-level
contents remain in ignored local report directories.

## Individual-beat extraction contract for BS2

The extractor places ECG and four PPG wavelength averages on a shared
sample-index grid, with each wavelength averaging four sites. Hardware
synchronization remains an input assumption. Preserve upstream filtering, polarity
selection, AC/DC PPG conversion and R-reference detection, including accepted
PPG-guided detection. A guided timestamp is an algorithmic R reference, not
independent proof of an accurately located physiological R-peak.

For every in-bounds center `r`, retain the joint five-channel crop
`signal[:, r-100:r+500]` at 500 Hz. Downsample each crop by arithmetic means of
adjacent five samples, giving **5 × 120** samples at 100 Hz. Multiply the four
PPG channels by 1,000 as upstream does. Channel order is ECG, infrared, red,
green, blue. The nominal relative grid is `−0.2 + 0.01*j` seconds; the actual
five-sample bin centers are 4 ms later. All channels share that offset. Do not
independently align PPG peaks, rescale R–R duration or infer individual beats
from the existing averaged templates.

Cache all in-bounds windows as float16, original center indices, original
source order, reference provenance, and quality scores/flags. Loading casts
windows to float32. Compute the quality mask before float16 quantization using
upstream's full-minute median infrared waveform and Pearson correlation:
**correlation > 0.7** passes. If at least three pass, use those beats; otherwise
use all in-bounds individual beats and flag the upstream quality fallback.
A NaN correlation does not pass. This retains the upstream fallback rule
without substituting an averaged waveform for a beat. The new branch uses the
whole minute, so it needs no quarter-to-whole-minute fallback.

Require strictly increasing unique center indices. An unexpected violation
stops extraction for investigation rather than silently sorting or duplicating
references. Keep timestamps at their original 2 ms source resolution; 100 Hz
waveform sampling does not require rounding timestamps to 10 ms.

Unavailable R references or extraction/nonfinite/float16-overflow failures
produce an explicitly empty sequence with a recorded reason. Retain the
recording and original targets. A constant channel is not itself a new
missingness classifier. Never pad a sequence by repeating beats. Signal failure
does not excuse an inventory, source-integrity or target mismatch.

### Common normalization preserves relative beat amplitudes

Build the full quality-selected pool before choosing K beats. Convert stored
float16 windows to float32, then compute the following statistics and transform
in float64, finally casting to float32:

- ECG: divide every beat by the maximum absolute ECG value over the entire
  pool plus `1e-6`; do not center ECG.
- Each PPG channel: subtract its mean across all pool beats and samples, then
  divide by its population standard deviation (`ddof=0`) plus `1e-6`.
- Apply no clipping. An empty pool stays empty. A constant PPG channel becomes
  zero; it does not make the whole sequence unavailable.

Overlapping physical samples count once for each crop containing them. This is
a beat-sample pool, not a deduplicated continuous trace. The same transformation
and calibration pool are used in A–D, before subsampling and before A's average.
It preserves relative amplitudes within a recording; it intentionally removes
much of the absolute amplitude scale between recordings. Independently scaling
each beat would remove the variation this study intends to retain.

This is an input-local transform, including at validation time; it fits no
population statistics from validation. The existing context preprocessing and
target centering continue to use only development-training rows.

## Sampling, augmentation and timestamps

Use at most **K = 32 beats** from the whole minute. For `N <= K`, retain all N
in chronological order and right-pad with zeros plus an explicit validity mask.
For `N > K`, partition beat ranks into disjoint bins with boundaries
`L_j=floor(j*N/K)`, `R_j=floor((j+1)*N/K)`, for `j=0..K−1`:

- Training: draw `u_j` in `[0,1)` and select `L_j + floor(u_j*(R_j−L_j))`.
- Clean training/validation inference: use `floor((L_j+R_j−1)/2)` in each bin.

These are bins of retained beat ranks, not equal-duration bins. They distribute
the selection across available beats while preserving actual time gaps. All
channels and all variants use the same selected indices for a seed. Masked
padding enters neither the CNN nor attention pooling. Sampling still occurs
when the branch is artificially dropped, so dropout does not alter later draws.
Draw exactly K float64 uniform values per recording, in batch/record order,
including empty and short sequences; ignore the draws when `N <= K`.
The result is an ordered sample of individual beats, not necessarily an
uninterrupted heartbeat sequence; omitted beats cannot be recovered by attention.

Preserve M2's context generator `10000 + seed`, epoch permutations, independent
PPG/paired/ACC view draws, normalized-waveform noise SD 0.03 and modality
dropout 0.15. Add a separate CPU generator `40000 + seed` for beat sampling in
batch/record order. Apply no extra waveform noise or within-CNN dropout to the
new branch: A would otherwise average away noise that B–D retain. The new
branch shares the existing paired ECG/PPG dropout decision; its actual
availability additionally requires a nonempty finite pool.

For D only, use the original center time `t_i = r_i / 500` seconds from the
recording's start. For `j=0..31` define:

```text
T_j = 0.5 * (128 / 0.5) ** (j / 31) seconds
PE(t_i)[2*j]     = sin(2*pi*t_i/T_j)
PE(t_i)[2*j + 1] = cos(2*pi*t_i/T_j)
attention_input_i = CNN_embedding_i + 0.1 * PE(t_i)
```

The periods and scale are fixed design constants, not tuned values. No learned
time projection, beat-index position code, explicit R–R scalar or quality
covariate is added. Rejected/subsampled beats leave their original gaps; a gap
between retained beats need not equal one R–R interval. Do not normalize each
recording's times to `[0,1]`.
Compute periods, elapsed times and trigonometry on CPU in float64, then cast
the fixed code to float32 before its scaled addition to float32 embeddings.

C has no time code. D−C tests access to absolute time within the minute, order
and elapsed gaps together. It does not isolate a pure order effect or establish
that any learned relationship is physiological. Both C and D must be invariant
in evaluation mode to jointly permuting beat embeddings, attached timestamps
and validity masks; permuting only the pairing between content and time is a
different operation. This distinction belongs in BS3 checks.

## Frozen model structure

The new shared CNN consumes five waveform channels and their `4 × first
difference` (prepend the first sample), yielding ten input channels. Use
biased convolutions with GELU:

```text
Conv(10→48,k7,s1,p3) → Conv(48→48,k5,s2,p2)
→ Conv(48→96,k5,s1,p2) → Conv(96→96,k3,s2,p1)
→ feature map 96×30 → concatenate temporal mean/max
→ Linear(192,64) → GELU → one 64-dimensional beat embedding
```

Use **no normalization layers or dropout in this new CNN**. This is a declared
adaptation: BatchNorm would see one waveform per recording in A and many in
B–D; per-beat normalization could erase amplitude variation. The deterministic
common CNN makes A/B differ specifically in averaging location. Existing
context CNNs retain their original BatchNorm/dropout unchanged.

C/D add one Transformer encoder layer: width 64, four heads, feed-forward
width 128, pre-normalization, GELU and dropout 0.2, with no causal mask or CLS
token. Pool updated valid tokens by a masked arithmetic mean. All-empty or
dropped rows bypass the new CNN/sequence attention and supply one learned
missing summary, avoiding an all-masked softmax. Padded outputs never contribute.

All four arms append a single 64-value summary token to the existing
`matched_global_v1` fusion input: **CLS, TAB, PPG morphology, ECG, R-PPG, ACC,
beat summary**. Add a new learned type vector; keep the two original outer
attention layers. The prediction head remains **updated CLS + five original
global summaries = 384 values**, then dropout/Linear384→96/GELU/dropout/
Linear96→2. The new summary has no direct bypass to this head.

All encoders, attention layers and regression parameters train jointly from
fresh initialization. Keep M3 same-seed initialization for shared context,
fusion and head. Initialize new CNN/type/sequence-attention modules in private
CPU RNG scopes (`50000/60000/70000 + seed` respectively), restoring global RNG
after each. Common named tensors must match across arms; C/D attention tensors
also match. Data randomness is matched; model dropout is reproducible per arm,
not asserted identical across architectures that consume different random draws.

| Model | Expected active parameters | Difference |
|---|---:|---|
| Historical matched global | 417,218 | Contextual reference |
| A and B | 495,554 each | Add 78,208 CNN parameters and 128 type/missing values |
| C and D | 529,026 each | Add 33,472 sequence-attention parameters |

BS3 must verify these counts by instantiated models and confirm all intended
paths receive gradients. Within-beat patch attention remains outside this study.

## Training, inference and selection

Use the unchanged 2,896 training IDs and 724 validation IDs. One recording has
one SBP/DBP target pair; beats/windows are not independently labelled examples.
Center targets on the training means and divide both targets by 12. Optimize
the recording-mean loss `0.6*abs(SBP_error) + 0.4*abs(DBP_error)` in standardized
units. Batch size 64 gives 46 batches, with a final 16-row batch, per epoch.

Use AdamW, maximum LR 0.002, weight decay 0.05, betas `(0.9,0.999)`, epsilon
`1e-8`, no AMSGrad, and global gradient-norm clipping at 1.0. Keep the prior
OneCycleLR mathematics: 1,472 steps, `pct_start=0.15`, cosine annealing,
momentum cycling 0.85–0.95, division factors 25 and 10,000, no third phase.
These choices reuse the existing exploration recipe rather than selecting
another rate/epoch grid. The YAML records every numerical/backend setting.

Use the same CUDA device/backend across A–D, float32 without mixed precision,
deterministic algorithms, disabled TF32 and unchanged package versions. BS3
must establish GPU correctness before BS4 full fits. A technical capacity
problem is reported before changing the recorded budget or recipe.

After every epoch, compute clean full-training and validation predictions with
no augmentation and no mutation of training RNG, model buffers or mode. For
each recording, use the deterministic whole-minute sequence for all five
context-view passes. Preserve the existing prediction arithmetic: NumPy float32
mean of five standardized outputs, then float32 multiplication by 12 and
addition of the saved float32 training center; store unrounded float32 mmHg
predictions. These are five context views of the same sequence, not five
independent beat sequences.
Inference batch size is 128. Computing the identical sequence summary once
is permitted only after an equivalence check against recomputing it each pass.

Final epoch 32 is primary. Retain the earliest best-validation checkpoint as
secondary: weighted-MAE improvement must exceed `1e-9`; ties retain the earlier
epoch. There is no early stopping. Save per-epoch predictions/metrics and only
final, best and one rolling recovery checkpoint. Exact epoch-boundary recovery
must be demonstrated in BS3; otherwise restart an interrupted fit from its
original seed and retain its incident evidence.

Score SBP MAE, DBP MAE and `0.6*SBP_MAE + 0.4*DBP_MAE` on all 724 validation
recordings, per seed and after averaging predictions across seeds. Save
unrounded outputs, all four contrasts and both checkpoint policies. Compute
paired subject-bootstrap intervals with 10,000 draws, NumPy
`default_rng(20261012)`, sorted validation subjects, sampling 180 subjects with
replacement and retaining their recordings with multiplicity. Use identical
draws for every contrast and linear 2.5th/97.5th percentiles. This is
recording-weighted MAE, not an equal-weight mean of subject MAEs.

Apply the existing advancement rule separately to each primary final-checkpoint
contrast. With numerical tolerance `1e-9`, mark **promising** only if the upper
weighted interval is negative beyond tolerance, at least two of three paired
seed differences improve, and neither ensemble target MAE worsens. Mark
**negative** if the lower weighted interval is positive beyond tolerance;
otherwise **inconclusive**. Report target intervals too. These are pointwise,
exploratory development-selection intervals without multiplicity-adjusted or
independent-confirmation claims. Best-validation results cannot replace an
unfavorable final-epoch primary result. No outcome automatically starts M6.

## Resources, acceptance and preservation

At K32, a 64-record batch can contain 2,048 valid beats. The new convolution
outputs alone total about 135 MiB in float32 at that size; this is not peak
training memory. The new CNN uses about 3.319 million multiply-accumulates per
beat, versus 32 times that work per recording in B–D at full K. A/B raw weights
are about 1.89 MiB per model and C/D about 2.02 MiB, before metadata/optimizer
state. BS3 measures actual peak memory, wall time and checkpoint size; no runtime
claim is inferred from historical fits. Persist ragged windows once rather than
duplicating them for each context view or arm.

BS2 acceptance requires original crop/quality parity, float16/load behavior,
known-delay preservation, original timestamps after selection, normalization
and amplitude-ratio checks, full-cohort missingness, exact partition membership,
source checksums, corrupt/incompatible resume rejection and relocation support.
BS3 adds shared initial state, correct parameter counts, valid gradients,
permutation/masking behavior, recording-level loss, identical sampling across
arms, train-only smoke fits, clean monitoring, checkpoint replay and GPU checks.
These future checks must not be represented as already passed by BS1.

Reserve 32 CPU correctness updates (four updates, twice per arm) and 48 CUDA
correctness updates (three four-update executions per arm: uninterrupted,
epoch-boundary recovery, and monitoring-disabled). Use only fixed training
rows, including any monitoring subset. Record their shortened QA schedules
separately and verify the full 1,472-step schedule independently. These 80
planned updates are not development fits; retain and account for technical
retries. Reuse these fits for timing/memory checks. A/B should agree within
float32 tolerance when every selected beat is identical; permutation checks
also use tolerances because reduction order can change rounding.

Existing packages, scientific modules, configurations, frozen manifests,
reports, cached inputs and fitted models remain unchanged. New modules belong
in `bp_monitor_att_fusion`; new caches/results/reports use `beat_sequence_v1`.
Record extraction/input/numerical identity separately from the unchanged
parent-template cache identity. The living guide can change; do not rewrite
old delivery receipts that record its previous hash.

## BS1 execution evidence

The [audit script](../../../scripts/audit_track1_att_fusion_bs1.py) and
[portable input findings](../../../docs/methods/att_fusion/bs1_input_audit.json)
cover all 720 training subjects and 2,896 recordings. Every accepted scalar
feature and every parent template array matched **exactly**: no accepted value
needed the declared numerical tolerance. All original file, loader, ID and
target checks passed. No validation/test waveforms supplied diagnostics.

| Observation | Training-only result | Protocol consequence |
|---|---:|---|
| Direct / guided / unavailable R reference | 2,010 / 800 / 86 recordings | Keep provenance; retain the 86 missing-sequence recordings |
| In-bounds individual windows | 208,880 | Cache windows once, before model-specific subsampling |
| Strict quality-passing windows | 194,280 | Preserve the original correlation gate |
| Effective pool with upstream fallback | 194,343 windows; one fallback recording | Keep actual fallback beats and flag the exception |
| Effective count per recording | Median 71; fifth percentile 27; maximum 116 | K32 bounds compute while retaining broad temporal coverage |
| K32 availability | 2,698 full; 112 usable but padded; 86 missing | Same full-cohort evaluation and explicit masks |
| K64 availability | 2,087 full; 723 usable but padded; 86 missing | Larger K is not automatically adopted |
| K32 deterministic sampled time span among available records | Median 57.110 s; fifth percentile 54.718 s | Distributed whole-minute sampling preserves broad coverage |
| Quarter strict-quality count | Median 18; maximum 31 | A quarter is unsuitable for a 32-beat target without pervasive padding |
| Duplicate/decreasing references, nonfinite waveforms, extraction failures | Zero observed | Strict checks remain required for future inputs |
| Near-zero effective-pool normalization scales | Zero observed; normalized maximum absolute value 16.0364 | Common normalization is feasible; no new clipping rule |
| Raw infrared amplitude CV across strict-quality beats | Median 0.14688 | Variation exists; this does not demonstrate BP predictive value |
| Full in-bounds float16 waveform payload | 239.04 MiB for the training split | Storage estimate excludes metadata, validation and context caches |

K8 and K16 were input-coverage calculations only, not model experiments. K32
uses twice the beat-CNN work of K16 but covers a longer sampled time span; K64
substantially increases padding and work for only a small increase in median
span. This is an engineering choice made from training-input diagnostics, not
a validation-selected optimum. Among K32 sequences, the median largest gap is
2.856 s and the maximum is 25.712 s: these are sampled beats with genuine
quality/subsampling gaps, not uniformly spaced continuous observations.

Synthetic checks preserve known channel delays of 0/100/200/300/400 ms, original
timestamps after beat removal, amplitude ratios 1:2:4 under common scaling,
padding exclusion, and peak positions through float16 storage. Missing ACC
leaves joint ECG/PPG windows and timestamps unchanged. Error paths restore
upstream instrumentation. Separate unit checks exercise corrupt/incompatible
resume, incomplete shards, relocated input identity, modified split rejection,
completed-output refusal, scalar-parity bounds and protocol arithmetic. These
validate audit/input mathematics, not a future production adapter or network.

Local artifacts:

- `results/track1/att_fusion/beat_sequence_v1/bs1_audit/`: accepted checksum-bound
  subject summaries, manifest, representative identities and completion receipt.
- `reports/track1/att_fusion/beat_sequence_v1/bs1_audit/`: original paired
  waveform diagnostics and local audit report.
- `reports/track1/att_fusion/beat_sequence_v1/bs1_visuals_v2/`: reviewed figure
  with shorter labels and explicit distinction between strict quality flags
  and the one all-beat fallback. The original sealed figure remains unchanged.
- `results/track1/att_fusion/beat_sequence_v1/bs1_visuals/`: supplementary
  rendering script and checksum receipt.
- `results/track1/att_fusion/beat_sequence_v1/bs1_independent_verification.json`:
  37,443 independent checks of accepted shard identities, all training IDs,
  counts, distributions and rank-bin/timestamp arithmetic; accompanying
  `bs1_independent_recompute.py` reproduces this verification without importing
  audit computation helpers.
- `results/track1/att_fusion/beat_sequence_v1/bs1_preservation_before.json`:
  5,313 protected historical files and 63 installed distributions.
- `results/track1/att_fusion/beat_sequence_v1/bs1_*_tests.log`: existing and new
  regression evidence, **451 passing tests** (118 original, 52 hybrid, 281
  attention, including 18 new BS1 checks).

Two excluded strict-equality attempts are preserved in
`bs1_audit_attempt_01_exact_parity/` and `bs1_audit_attempt_02_exact_parity/`,
including their original script bytes and hashes. The final-source audit also
stopped on a `ppg_regular` difference of about `2.29e−9`, outside the fixed
tolerance; it was not accepted and the tolerance was not increased. Its
32-record replay was exact. The accepted run resumed 719 checksum-verified
subjects and re-extracted the one unfinished subject with one worker. All
720 accepted subject shards are exact against the parent. Initial affected
subjects also passed 64 exact recording replays. The intermittent cause is
unresolved; these are technical audit incidents, not signal-extraction failures
or evidence of predictive performance. The accepted aggregate's elapsed time
describes its final resume invocation, not the total time across attempts.

An additional independent serial replay did **not** pass in full. It committed
715 subjects / 2,876 recordings whose descriptors exactly match the accepted
audit, but rejected five subjects on scalar-feature comparisons; the first
observed `ppg_regular` difference was about `3.65e−7`. This is outside the fixed
tolerance and must not be dismissed as demonstrated harmless rounding. The
scalar guard ran before downstream array checks on those failed calls, so their
effect on the individual beat windows is unknown. Eight focused repeats of all
20 affected recordings (160 recording executions) matched all features,
templates, intermediate detector arrays, beat arrays, centers and quality
masks exactly; those later successes do not establish what happened in the
original rejected executions. Both the failed serial evidence and focused
diagnostic scripts/results are retained separately. Final acceptance awaits
isolation of the discrepancy or a verified deterministic fix; no tolerance is
widened. This is a technical acceptance gate, not an unresolved model choice.

The final bounded instrumented pass completed all **720 subjects / 2,896
recordings in 222.67 seconds**, with zero scalar discrepancies, exact parent
templates and exact accepted recording descriptors. It persisted detector,
beat-array, timestamp and quality-mask hashes, and would have retained full
arrays before rejection on a recurrence. No recurrence occurred. This proves
that the full instrumented replay succeeded, not that the prior failures were
harmless or that their cause is known. No further blind reruns or tolerance
expansion were used.

The governing status therefore remains **Blocked for final acceptance**, with
the audit implementation and scientific protocol delivered. Before accepting
a production beat cache at BS2, capture any recurring discrepancy on the same
execution and verify the actual reference/filter/correlation arrays, selected
period and PPG/R landmarks, individual beat arrays, timestamps and quality masks.
Require a reproducible extraction path or direct evidence isolating the issue
from the paired inputs; successful repeats alone do not explain rejected calls.
Keep existing context features read from the unchanged verified parent cache.
Do not accept a discrepant production shard or begin model fitting through
this open gate.

Detailed local replay evidence is in `bs1_serial_verification/`,
`bs1_replay_diagnostics/` and `bs1_full_diagnostic/` under the study result root.
The [portable delivery record](../../../docs/methods/att_fusion/bs1_delivery.json) distinguishes the accepted input inventory,
passed unit/preservation checks, successful final diagnostic and unresolved
reproducibility gate. All **5,313 protected historical files and 63 installed
package versions** remain unchanged.

Reproduce the full audit at **new, empty** destinations (or use `--resume` only
for an unfinished run with identical provenance):

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/audit_track1_att_fusion_bs1.py \
  --workers 1 \
  --output results/track1/att_fusion/beat_sequence_v1/bs1_audit_repeat \
  --report-dir reports/track1/att_fusion/beat_sequence_v1/bs1_audit_repeat \
  --aggregate results/track1/att_fusion/beat_sequence_v1/bs1_audit_repeat_aggregate.json
```

The script accepts explicit `--data-root`, `--cache` and `--split` paths; it
verifies their identities. `--pilot-subjects N` creates a separately identified
training-only pilot and cannot count as the full audit. Run the three suites
in the unchanged `bp-monitor` environment:

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python -m unittest discover -s tests -q
/home/hshi/anaconda3/envs/bp-monitor/bin/python -m unittest discover -s src/bp_monitor_hybrid/tests -q
/home/hshi/anaconda3/envs/bp-monitor/bin/python -m unittest discover -s src/bp_monitor_att_fusion/tests -q
```

BS1 delivers a frozen scientific contract and verified input evidence. Its
remaining work is the numerical replay acceptance gate above. **BS2: the
separate production beat cache and adapter** follows that gate; no new
development models have been fitted and no final refit is included.
