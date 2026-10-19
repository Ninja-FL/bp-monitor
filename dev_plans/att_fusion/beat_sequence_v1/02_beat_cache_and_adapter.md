# BS2 — Individual-beat cache and input adapter

| Field | Value |
|---|---|
| Method / study | `att_fusion` / `beat_sequence_v1` |
| Date | 2026-10-16 |
| Status | Complete; guarded full-cache data acceptance passed under D028 |
| Governing guide | [Attention-based fusion](../README.md) |
| Frozen predecessor | [BS1 protocol](01_input_audit_and_protocol.md) and [configuration](../../../configs/methods/att_fusion/beat_sequence_v1.yaml) |
| Scope | Original-beat storage, preprocessing, sampling and verification; no model implementation or fitting |

## Purpose and acceptance boundary

BS1 established the four-arm scientific comparison and audited individual beats.
BS2 implements the reusable cache and batch contract for those arms. It preserves
the original templates, tabular features, M2 preprocessing, frozen assignments,
completed models and installed package versions.

The BS1 intermittent replay issue was investigated without changing its
scientific definitions or numerical tolerances. An instrumented 720-subject
training pass and a 96-case memory-layout probe were exact, but later full
single-pass diagnostic cache attempts failed. Attempt 1 retained 299 committed
subject shards; attempt 2 retained 608. Neither attempt is promoted or reused
as accepted input.

The first actual rejection changed infrared waveform values: 156 float16 stored
values and 3,821 normalized K32 input values. R timestamps, PPG peak positions
and quality masks were unchanged. A copied-input counterfactual reproduced all
19 retained evidence arrays exactly by subtracting 2,048 from one infrared-site
float32 value (one changed bit). This localizes an input-equivalent perturbation;
it does **not** identify its origin. Failed-call raw inputs were not retained in
that earlier execution. The original and counterfactual evidence remain local.
A separate worker exception-serialization defect was fixed and tested; that is
an error-reporting fix, not a numerical root-cause fix.

**D028 is an operational data-acceptance amendment.** The new cache path loads
each official subject twice into independent arrays and extracts each recording
exactly twice. Raw arrays must agree before extraction and remain unchanged
after each call. All output features, detector evidence, unquantized windows,
quality decisions, indices, timestamps, templates and stored arrays must agree
exactly. Each call independently meets the original parent scalar bounds and
exact template parity. Source-file checksums are verified before loading,
after both loads and before committing the subject. Both missing-signal results
must also agree with historical parent availability/failure behavior.

A discrepancy preserves both executions and stops the stage. There is no retry,
majority vote, rounding, tolerance change or selection among outputs. A later
explicit recovery requires a checksum-bound technical review; only missing
subject shards are freshly extracted through the same guard. Rejected evidence
and review receipts remain part of the final artifact inventory.

The [extraction acceptance record](../../../docs/methods/att_fusion/bs2_extraction_acceptance.json)
certifies this guarded path after its failure-injection checks; it cannot
exonerate historical rejected calls or claim the underlying corruption is fixed.
The [independent full-cache verification](../../../docs/methods/att_fusion/bs2_input_acceptance.json)
has passed for all 3,620 labelled recordings and their serialized proofs.
This replaces the operational prerequisite for new guarded data, while the
frozen BS1 protocol, configuration and historical open-gate receipts stay intact.
Diagnostic-only artifacts remain separately identified and rejected by default
production loaders. No model implementation or fitting is included in BS2.

## Implementation and preserved definitions

New files are isolated under the existing sibling attention package:

| File | Responsibility |
|---|---|
| [beat_extraction.py](../../../src/bp_monitor_att_fusion/beat_extraction.py) | Observe unchanged upstream detector and pre-average windows; reconstruct templates; retain actual-call evidence before parent checks |
| [beat_guard.py](../../../src/bp_monitor_att_fusion/beat_guard.py) | Two independent loads/extractions, exact evidence comparison and fail-closed acceptance proof |
| [beat_cache.py](../../../src/bp_monitor_att_fusion/beat_cache.py) | Inventory/target checks, raw-derived per-subject shards, checksums, strict resume and cache loading |
| [beat_data.py](../../../src/bp_monitor_att_fusion/beat_data.py) | Quality/fallback validation, full-pool normalization, K32 selection, padding, timestamps and unchanged M2 context sampling |
| [beat_runtime.py](../../../src/bp_monitor_att_fusion/beat_runtime.py) | Frozen BS1 pins, source/environment identities and extraction-acceptance enforcement |
| [beat_preparation.py](../../../src/bp_monitor_att_fusion/beat_preparation.py) | Persist training-only context statistics, per-record normalization evidence, split identities and exact input replay |
| [run_track1_att_fusion_beats.py](../../../scripts/run_track1_att_fusion_beats.py) | `extract`, `prepare`, `verify` commands |
| [verify_track1_att_fusion_bs2.py](../../../scripts/verify_track1_att_fusion_bs2.py) | Independent numerical, identity, replay, relocation and preservation checks |

No existing Python implementation, frozen scientific configuration or historical
receipt is edited. Only this new milestone record and the living guide describe
the new work. The separate-ECG/PPG-token modality-interaction idea remains a later
study; BS2 retains BS1's joint five-channel beat inputs.

The cache stores **all** complete paired windows before sequence selection:
ECG, infrared, red, green and blue PPG, with original direct or upstream-guided R references and explicit reference-mode provenance. Each window
spans −0.2 to +1.0 seconds at 500 Hz, downsampled by means of five adjacent
samples to **5 × 120** at 100 Hz. PPG amplitudes retain upstream's ×1,000 scale.
Waveforms are stored in float16 and loaded through float32; R indices and their
original 2 ms resolution remain unchanged.

Quality scores are computed on the original unquantized infrared windows.
Correlation strictly above 0.7 passes. At least three passing beats enables
filtering; otherwise all original in-bounds individual windows are retained and
the fallback is flagged. No average waveform is substituted for an individual
beat. Missing references and declared signal failures retain recording IDs and
targets with an explicit empty sequence and reason. Identity, source, target or
unexpected reference-order failures stop the stage.

Before each record's sampling, the full effective beat pool is transformed in
float64 after float16→float32 loading. ECG divides by its common maximum absolute
value plus `1e-6`; each PPG channel uses its common mean and population standard
deviation plus `1e-6`. The result is float32. There is no clipping, per-beat
amplitude normalization or new waveform noise. Existing context population
statistics and target means are fitted only on the 2,896 training rows.

## Storage and batch contract

Each subject shard contains concatenated variable-length windows, row offsets,
R centers, timestamps, original candidate indices, candidate offsets, quality
scores and strict/effective masks. Row metadata records identity, partition,
targets, direct/guided/unavailable reference, fallback and failure reasons.
Checksums bind source files, loader, parent cache, frozen split, scientific
configuration, numerical environment, implementation and extraction-gate record.

The prepared bundle saves the original M2 training statistics and target
transformation, frozen subject/record order, per-record full-pool normalization
values, and deterministic hashes for all pools, context arrays, five-view
inference and three seeded input-only training epochs. Reloading uses the saved
context state without fitting it again; input-local beat transforms are
recomputed and checked against their saved values.

For each batch, all original M2 keys are preserved, with these additions:

| Field | Shape / role |
|---|---|
| `beat_waveforms` | float32 `B × 32 × 5 × 120` |
| `beat_timestamps` | float64 `B × 32`, original elapsed seconds; padding zero |
| `beat_centers` | int64 `B × 32`, original 500 Hz sample indices; padding −1 |
| `beat_valid_mask` | boolean `B × 32`; actual selected beats, independently of artificial dropout |
| `beat_pool_indices` | int64 `B × 32`; selected effective-pool ranks, padding −1 |
| `beat_cache_indices` | int64 `B × 32`; corresponding original cached-window positions, padding −1 |
| `beat_availability` | boolean `B`; genuine nonempty usable pool |
| `beat_dropout_keep` | boolean `B`; unchanged paired ECG/PPG group's dropout draw |
| `beat_present` | boolean `B`; availability AND dropout keep |

Up to 32 beats are sampled using BS1's disjoint rank bins. Training draws exactly
32 float64 uniforms for every row, including short, missing and dropped rows,
from the private CPU generator `40000 + seed`. Evaluation uses fixed bin
midpoints and consumes no RNG. All available beats are kept when there are at
most 32; zero padding is never duplicated waveform data. The existing context
generator `10000 + seed`, permutations, view choices, noise and dropout remain
unchanged. The same whole-minute sequence is reused across the five context
views in evaluation.

BS3 must exclude padding and rows with `beat_present == false` from its beat CNN
and sequence attention. The effective mask is
`beat_valid_mask & beat_present[:, None]`; skip all-false rows entirely rather
than calling attention with every key masked. CUDA batches preserve float64
timestamps on CUDA, but BS1 requires physical-time code periods and trigonometry
on **CPU float64**, followed by transfer of float32 codes. BS3 must implement
that conversion explicitly. Learned missing summaries and time-position
encodings belong to that model milestone, not this adapter.

## Recovery and incident handling

An unfinished extraction resumes only complete shard/receipt pairs with exact
identity and checksums. Orphan arrays/receipts, unknown files, linked shards,
modified raw bytes, changed source/configuration/environment and altered
recording/target assignments are rejected. Completed caches refuse extraction
overwrite. A completed preparation can be replayed with `--resume`, without
refitting or writing over its outputs; verification writes to a separate path.

On a guard mismatch, the extractor retains **both actual executions**, including
raw inputs before/after, detector inputs, autocorrelation, chosen period/PPG
peaks, R centers, unquantized windows, quality masks and templates before raising.
A raw-preflight mismatch retains both loaded inputs and makes zero extraction
calls; both post-extraction traces exist when the failure occurs after processing.
The cache stores those arrays under its local `incidents/` directory with the
source identity and failure record. Such a stage cannot resume blindly; the
incident is investigated and preserved. `--resume --incident-review <receipt>`
can acknowledge that technical review, with status
`reviewed_for_guarded_reexecution`, the exact extraction fingerprint, a reason,
`underlying_cause_resolved: false`, and SHA256 hashes of every incident file.
It permits only fresh guarded extraction of uncommitted subjects. Existing
accepted shards are not refitted, selected or overwritten. No scalar tolerance
is widened. A post-write proof rejection leaves an uncommitted orphan, which
cannot be resumed as a valid shard. Technical recovery preserves the complete
orphan byte-for-byte under `incidents/`, records its original path/hash and
incomplete trace availability, then re-extracts the missing subject after a
bound review; it never edits a failed proof or fabricates its commit marker.

## Commands and artifact locations

All commands use the unchanged shared `bp-monitor` environment. Explicit
`--config`, `--data-root`, `--parent-cache` and `--split` paths are supported;
relocated inputs must have identical content. `--pilot-subjects N` identifies a
training-only pilot which cannot supply full preparation.

Guarded workflow after prerequisite certification (use fresh destinations for a repeat):

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/run_track1_att_fusion_beats.py extract \
  --workers 1 \
  --output data/processed/track1/att_fusion/beat_sequence_v1/bs2_guarded_full_v3

/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/run_track1_att_fusion_beats.py prepare \
  --beat-cache data/processed/track1/att_fusion/beat_sequence_v1/bs2_guarded_full_v3 \
  --output results/track1/att_fusion/beat_sequence_v1/bs2_prepared_v1

/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/run_track1_att_fusion_beats.py verify \
  --bundle results/track1/att_fusion/beat_sequence_v1/bs2_prepared_v1 \
  --output results/track1/att_fusion/beat_sequence_v1/bs2_saved_replay_v1
```

Independent verification uses `scripts/verify_track1_att_fusion_bs2.py` with
`--cache`, `--bundle`, a fresh `--output`, and
`--preservation-before results/track1/att_fusion/beat_sequence_v1/bs2_preservation_before.json`.
Participant-level shards and diagnostics remain in ignored local paths.

## Completed artifacts and coverage

The accepted cache contains all **900 labelled subjects / 3,620 recordings**;
none are excluded for insufficient beats or unavailable R references.

| Partition | Subjects | Recordings | Full 32-beat sequences | Short sequences with padding | Unavailable sequences |
|---|---:|---:|---:|---:|---:|
| Training | 720 | 2,896 | 2,698 | 112 | 86 |
| Validation | 180 | 724 | 672 | 26 | 26 |
| Total | 900 | 3,620 | 3,370 | 138 | 112 |

The approximately 646 MiB cache is
`data/processed/track1/att_fusion/beat_sequence_v1/bs2_guarded_full_v3`, with
fingerprint `853f4a355bcfb73dd55ad96ece03dae9c013b586cdc3ec6e5e4d660aad5a7f39`.
The saved adapter bundle is
`results/track1/att_fusion/beat_sequence_v1/bs2_prepared_v1`.
Its separate CLI replay is in `bs2_saved_replay_v1`, and independent acceptance
is in `bs2_independent_verification_v1` under the same result namespace.
Source and gate hashes remained fixed throughout the guarded build.

The [input report](../../../reports/track1/att_fusion/beat_sequence_v1/bs2_inputs/README.md)
summarizes the handoff. The portable [acceptance](../../../docs/methods/att_fusion/bs2_input_acceptance.json)
and [delivery](../../../docs/methods/att_fusion/bs2_delivery.json) records bind
coverage, source/artifact identities, tests and preservation evidence.

## Verification and BS3 handoff

Verification covers source/target/partition identities; all original M2 arrays;
independent full-pool arithmetic; known synthetic channel delays and amplitude
ratios; short/missing/quality-fallback sequences; original time gaps; shared
dropout; independent data randomness; all five context views; saved-state replay
without fitting; relocation; and corrupt/incompatible/overwrite rejection.
All **548 tests pass** in the unchanged shared environment: 118 original,
52 hybrid and 378 attention tests, including 97 new BS2 tests. The initial
95-test prerequisite log remains the immutable certificate evidence; two later
independent incident-coverage tests raise the final total by two. Final logs:

- `results/track1/att_fusion/beat_sequence_v1/bs2_original_guarded_tests.log`
- `results/track1/att_fusion/beat_sequence_v1/bs2_hybrid_guarded_tests.log`
- `results/track1/att_fusion/beat_sequence_v1/bs2_attention_acceptance_tests.log`

The final standalone verifier refinement was also checked with its 11 tests in
`bs2_final_verifier_tests.log`; it does not change the 548 unique-test total.
The independent full run recomputed every record's normalization and selection,
all five views, and three complete input-only training epochs using independently
drawn uniforms. Saved-state replay ran with fitting disabled. Relocation checked
1,003 raw-file paths; completed-stage resume and corrupt/incompatible/overwrite
rejection passed.

The guarded build retains every numerical rejection and explicit technical
review. These include raw-load disagreement, processing-output disagreement and
a post-write proof inconsistency. One raw preflight case differed at a single
float32 infrared sample; no extraction was run and neither value was chosen as
correct. Some processing cases changed paired optical beats, while others
changed only morphology templates or detector intermediates. One detector-only
case remained within the original parent scalar tolerances but was still
rejected by the stricter exact dual-output requirement.

The post-write case had a conflicting unquantized-beat evidence digest even
though all serialized arrays matched both recorded output signatures. Its
entire uncommitted subject shard was quarantined byte-for-byte, with no
fabricated commit marker or repaired proof. Raw-call arrays were unavailable
for that later event; its record states that limitation explicitly.

Each recovery preserves accepted shards and obtains two new independent loads
for missing subjects. Worker-process counts of one and four were used; every
process retains the same single-thread numerical regime and guard. These are
retained technical incidents, not scientific exclusions or extra model fits.
There were ten rejected events: one raw-preflight rejection with zero extraction
calls, eight post-extraction rejections with two calls each, and one post-write
proof rejection without raw-call traces. All 20 incident files and nine combined
technical review receipts are checksum-verified. Each final accepted row has its
own separate proof of two matching executions. No rejected output was promoted.

The before/after preservation check confirms **all 11,823 historical files and
all 63 installed distributions are unchanged**. The living guide is recorded
separately because this milestone updates it. No model fitting, validation
performance selection or competition-test preparation was performed.

The underlying cause remains unresolved. Accepted data must therefore carry
independently checked two-execution proofs, and future raw extraction must use
the same guard. This is a limitation of the runtime evidence, not a claimed
physiological effect. With BS2 data acceptance complete, BS3 can implement and verify the
four frozen architectures; BS4 then runs the declared development fits.
