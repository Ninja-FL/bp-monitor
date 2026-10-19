# M2 — Paired-input adapter and data checks

| Field | Value |
|---|---|
| Method / study | `att_fusion` / `temporal_patch_v1` |
| Date | 2026-10-15 |
| Status | Complete; full-cache acceptance and preservation checks passed |
| Governing document | [Development guide](README.md) |
| Frozen scientific contract | [M1 protocol](01_protocol_and_alignment.md) and [configuration](../../configs/methods/att_fusion/temporal_patch_v1.yaml) |
| Scope | Verified inputs, saved preprocessing and paired batch sampling |

## Delivered boundary

The new sibling package [bp_monitor_att_fusion](../../src/bp_monitor_att_fusion/__init__.py)
prepares the five encoder inputs specified at M1. It contains no neural
encoder, attention layer, regression model, model fitting, selection or test
prediction. Those belong to M3 and later milestones. The adapter can already
be executed and verified against the completed cache.

The two original scientific packages, upstream snapshot, frozen M1
configuration/protocol, original split and historical experiments are retained
unchanged. The new method reuses the parent cache rather than extracting or
copying a new feature bank. Attribution is recorded separately in
[NOTICE.md](../../src/bp_monitor_att_fusion/NOTICE.md).

## Implementation map

| File | Responsibility |
|---|---|
| [data.py](../../src/bp_monitor_att_fusion/data.py) | Accepted-cache verification, exact frozen-ID joins, training-only statistics, validated preprocessing state and prepared partitions |
| [sampling.py](../../src/bp_monitor_att_fusion/sampling.py) | Shared-view ECG/PPG splitting, training augmentation, explicit availability and deterministic data randomness |
| [runtime.py](../../src/bp_monitor_att_fusion/runtime.py) | Frozen configuration/environment checks, source hashes, output locking and artifact verification |
| [preparation.py](../../src/bp_monitor_att_fusion/preparation.py) | Small persisted data bundle, full prepared-input replay checks and CLI operations |
| [run_track1_att_fusion.py](../../scripts/run_track1_att_fusion.py) | Public `prepare` and `verify` entry point |
| [verify_track1_att_fusion_m2.py](../../scripts/verify_track1_att_fusion_m2.py) | Full-cache acceptance, reference parity, saved-state replay, relocation and preservation checks |
| [Isolated tests](../../src/bp_monitor_att_fusion/tests) | Synthetic data, sampling and bundle-operation verification |

## Verified data and partitions

`load_verified_inputs` checks the exact accepted parent-manifest and split-file
hashes before calling the unchanged upstream reproduction's full cache loader.
That loader checks original input-file bytes, external loader/metadata,
extraction source and numerical identity, every shard and merged cache file.
This revalidates the accepted target provenance; it does not repeat the
original independent cuff-target extraction from scratch.

Rows are joined by recording ID into the original frozen order, with exact
subject membership and no subject/record overlap. The development partitions
remain 720 subjects / 2,896 recordings and 180 subjects / 724 recordings.
There is no new split or row removal. The 401 competition-test recordings
participate only in the parent inventory checks; requesting a prepared test
partition raises an error under this protocol.

`VerifiedInputs.partition("train")` or `partition("validation")` returns
independent copies of the selected table and templates. Parent float16 storage
is loaded as float32 through the unchanged loader. The normalized ECG field
remains combined with its four paired PPG channels until batch sampling.

## Fitted preprocessing and persistence

`fit_preprocessing(verified_inputs)` always selects the training partition.
It computes the upstream 159 tabular and seven acceleration-scalar means and
sample standard deviations (`ddof=1`, plus `1e-6`). Missing statistics remain
explicit JSON nulls, preserving upstream behavior for all-missing columns.
The tabular input has 159 standardized/clipped/zero-imputed values followed
by 150 original-feature missingness flags, in pinned upstream order.

The SBP/DBP target means are computed on those training rows, stored at float32
precision, and used with the common target scale 12. The state records:

- parent-cache and frozen-split identities;
- training-record order hash, row count and subject count;
- feature, missingness-indicator, scalar and target column order;
- fitted means, standard deviations, BP center and scale;
- schema version and a checksum of the state itself.

`transform_partition` applies this saved state using the untouched upstream
`make_arrays` routine with explicit statistics, then replaces its hard-coded
BP centering with the saved training-only center. Waveform amplitude
normalization and temporal indexing remain upstream-defined. No validation
statistics are estimated. Invalid state, column order, identities, scale,
numeric values or checksums are rejected.

Prepared partitions hold CPU float32 arrays, ordered recording/subject IDs
and a partition name. These normalized arrays are kept in memory; the saved
bundle contains the small fitted state and provenance, not another copy of
the waveform cache.

## Batch contract for M3

For a batch of `B` recordings, `sample_batch` supplies:

| Field | Shape / meaning |
|---|---|
| `tab` | `B × 309` |
| `ppg_morph` | `B × 16 × 120` |
| `ecg_r` | `B × 1 × 120` |
| `ppg_r` | `B × 4 × 120` |
| `acc` | `B × 3 × 120` |
| `acc_sc` | `B × 7`; joins pooled ACC features in M3 |
| `y` | `B × 2`, standardized SBP then DBP |
| `availability` | `B × 5`, actual input availability |
| `dropout_keep` | `B × 5`, artificial training retention decisions |
| `present` | `availability & dropout_keep` |
| `view_indices` | `B × 3`, selected PPG / combined ECG–PPG / ACC views |
| `ids`, `subjects`, `indices`, `partition` | Exact batch identity and row correspondence |

All five-column masks use `[tab, ppg_morph, ecg_r, ppg_r, acc]` order.
Actual availability preserves the upstream rule: TAB and morphology PPG are
available; `ecg_ok` governs paired ECG, paired PPG and ACC. A zero ACC waveform
with usable R remains available. Missing/extraction-failure rows remain in
the dataset and retain their targets.

M2 supplies masks without replacing the waveform tensors or creating attention
tokens. During augmentation, an unavailable zero waveform may receive noise;
its `present=False` flag remains decisive. M3 must use the mask to substitute
the declared learned missing representation and mask unused temporal slots.
An encoder must not infer availability by testing whether waveform values are
zero or by ignoring the supplied mask.

### Training sampling

Create one CPU data generator with `make_data_generator(model_seed)`; its seed
is `10000 + model_seed`. Pass that same generator through successive
`epoch_batches` calls without reseeding between epochs. For each epoch:

1. Draw one permutation of all training rows.
2. For each batch, draw PPG, combined ECG/PPG and ACC views in that order.
3. Add independent Gaussian noise with standard deviation 0.03 to those
   normalized waveform arrays, in the same order.
4. Draw independent retention decisions for PPG morphology, the paired group
   and ACC, with dropout probability 0.15.
5. Split the combined five-channel array into ECG1 and PPG4 and return the
   inputs with their coupled paired-stream masks.

The pair shares its view and dropout decision. Random values are drawn even
for genuinely unavailable inputs. Global model random draws cannot change
these data draws. The 2,896-row training partition produces 46 batches of up
to 64 rows, ending with 16; every row is retained. The sampler can transfer
result tensors to the requested model device, while randomness originates on
CPU. M2's acceptance checks use CPU; M3 verifies model/backend execution.

### Inference sampling

Call `sample_batch(..., training=False, view=k)` for each `k=0..4`. Every
waveform branch uses that fixed view. No noise, artificial dropout or random
draws occur. M3/M4 will average the resulting five prediction outputs; M2
does not produce BP predictions.

## Bundle and operational behavior

`prepare` writes `config.json`, `locations.json`, `preprocessing.json`,
`split.json`, `environment.json`, `verification.json` and a final
`manifest.json`. The final manifest binds all file hashes, parent identities,
the scientific configuration, numerical dependency versions and adapter
sources. Source identity lists the M2 files explicitly, so merely adding new
M3 model files will not invalidate this data state.

The verification record hashes all prepared training/validation arrays, checks
every labelled row under all five inference views, and records three seeded
training-epoch dry runs plus exact input replay. These are input-processing
checks, not network fits or model-quality measurements.

`verify` reopens the saved state, revalidates the parent data and current
provenance, and reproduces the prepared arrays and batch sequences without
fitting any preprocessing. Its receipt goes into a separate fresh directory.
`prepare --resume` supports only a checksum-verified completed preparation
stage and performs the same replay without refitting or writing the bundle.
An interrupted/incomplete stage is rejected and must use a fresh directory.

Completed outputs are never overwritten. Unexpected bundle files, corrupt
content, changed sources/configuration/dependency versions or incompatible
input identity are rejected. Concurrent writers are locked. Outputs inside
immutable input trees or inside the bundle being verified are rejected.

Physical data/cache/split/configuration locations may be supplied explicitly.
They are recorded as locations but do not define scientific identity; their
contents do. A relocated cache directory must retain its fingerprint as the
leaf directory name, as required by the unchanged upstream cache validator.

The existing `bp-monitor` numerical package versions remain those verified at
M1. The baseline environment inventory sees 63 installed distributions. Adding
the checkout's `src` to the import path also exposes its existing
`bp_monitor.egg-info`, producing 64 visible distributions in the CLI snapshot;
this is metadata discovery, not a package installation. Before/after package
preservation compares the same environment search paths. The host kernel had
changed since M1; it is recorded separately from numerical identity. Entry
points and tests load the checkout directly, and no dependency changes are
needed or made.

## Commands

Run from the repository root using the existing `bp-monitor` environment.
Use fresh output paths for new executions:

```bash
python scripts/run_track1_att_fusion.py prepare \
  --output results/track1/att_fusion/temporal_patch_v1/m2_prepared
python scripts/run_track1_att_fusion.py verify \
  --bundle results/track1/att_fusion/temporal_patch_v1/m2_prepared \
  --output results/track1/att_fusion/temporal_patch_v1/m2_verify
python -m unittest discover -s src/bp_monitor_att_fusion/tests -q
python -m unittest discover -s tests -q
python -m unittest discover -s src/bp_monitor_hybrid/tests -q
```

Both commands support `--config`, `--data-root`, `--cache` and `--split`.
The scientific configuration stays byte-identical to the accepted M1 file;
these overrides change locations only. `prepare --resume` explicitly requests
verification of an already completed compatible bundle. There is no training
or competition-test command at M2.

To repeat full milestone acceptance, use fresh paths for every output:

```bash
python scripts/verify_track1_att_fusion_m2.py \
  --bundle results/track1/att_fusion/temporal_patch_v1/m2_repeat_prepared \
  --verification results/track1/att_fusion/temporal_patch_v1/m2_repeat_verify \
  --output results/track1/att_fusion/temporal_patch_v1/m2_repeat_accepted \
  --aggregate results/track1/att_fusion/temporal_patch_v1/m2_repeat_aggregate.json
```

Alternatively, `--resume-prepared` with an existing compatible `--bundle`
reuses that completed stage with preprocessing fitting explicitly blocked;
the other output paths must still be fresh.

## Acceptance evidence

Full real-cache acceptance **passed on 2026-10-15**. The portable
[acceptance aggregate](../../docs/methods/att_fusion/m2_data_adapter_acceptance.json)
records source/environment/input identities and these results:

| Check | Result |
|---|---|
| Frozen membership | Exactly 720 / 180 subjects and 2,896 / 724 training/validation recordings |
| Upstream preprocessing parity | All seven prepared array fields exactly equal the unchanged reproduction for every labelled row; maximum absolute difference 0 |
| Training statistics | Exact agreement with accepted M1 statistics and the unchanged reproduction's training-only target transform |
| Five-view pairing | Exact ECG/PPG reassembly for every training and validation row under all five views |
| Missing inputs | All 86 training rows without usable R retained; 12 zero-ACC rows with usable R remain available |
| Sampling replay | Seeds 0, 1 and 2 reproduce identical augmented epochs, each with 46 batches and all 2,896 rows |
| Saved state and resume | Exact replay, public verification and completed-stage resume with preprocessing fitting blocked |
| Relocated inputs | 1,003 raw/metadata/loader files and 2,006 cache files temporarily hardlinked to new locations; copied configuration/split; all normal checks and prepared arrays match |
| Output protection | Completed preparation and verification refuse overwriting |
| Preservation | All 4,286 protected pre-existing file hashes and all 63 installed distribution versions unchanged |

The temporary relocation links were removed after checking. No linked input
was edited. Local artifacts are:

- `results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared/`
- `results/track1/att_fusion/temporal_patch_v1/m2_20261015_verify/`
- `results/track1/att_fusion/temporal_patch_v1/m2_20261015_accepted/acceptance.json`
- `results/track1/att_fusion/temporal_patch_v1/m2_preservation_before_20261015.json`
- `results/track1/att_fusion/temporal_patch_v1/m2_delivery_20261015.json`

The delivery manifest additionally binds the final documentation, tests,
acceptance evidence and input-integrity diagnostic below.

The isolated M2 suite passes **45 tests**. The existing project suite passes
**118 tests**, and the upstream reproduction suite passes **52 tests**: **215
passing tests** in the shared environment. Coverage includes:

- exact upstream normalization, training-only statistics, saved-state replay
  and preservation of synthetic ECG–PPG delays;
- missing ECG, quarter-view fallback, extraction failures and zero ACC without
  changing row membership or inferring availability from amplitudes;
- paired view/noise/dropout order, an independently written random-draw oracle,
  and isolation from model randomness;
- changed provenance, corrupt/incomplete bundles, concurrent writes,
  relocated paths and refusal to overwrite completed outputs.

### Input-integrity event during acceptance

Initial full preparation completed, but its first saved-state replay stopped
at the unchanged raw-file checksum guard. Independent buffered reads of one
raw file disagreed with the frozen hash, while a direct-I/O disk read matched
the expected hash. A complete buffered inventory check isolated the discrepancy
to one of 1,000 raw files.

A read-only file descriptor and file-specific
`posix_fadvise(..., POSIX_FADV_DONTNEED)` discarded that file's cached pages.
Subsequent buffered and direct reads both matched the expected hash; size,
modification time, change time, inode and link count were unchanged. No dataset
bytes were written, no system-wide cache flush occurred, and no checks or
identities were weakened. This supports a filesystem-cache discrepancy; its
underlying cause is unknown.

The local diagnostic is
`results/track1/att_fusion/temporal_patch_v1/m2_20261015_replay_integrity_diagnostic.json`.
The completed preparation bundle was retained. Full acceptance then passed
using its saved statistics, with preprocessing refitting explicitly blocked
and all ordinary input-integrity checks active. The diagnostic is retained
alongside the successful result.

## Follow-up

M2 is complete. **M3** can build the matched global and temporal models on this
batch contract, verify the expected equal parameter counts, implement learned
missing representations and temporal masks, and run the declared training-only
smoke checks. These M2 results establish input correctness and reproducibility;
they do not measure BP prediction performance or support a claim that temporal
attention improves accuracy. No new neural model or development fit has begun.
