# M4 — Bounded development comparison

| Field | Value |
|---|---|
| Method / study | `att_fusion` / `temporal_patch_v1` |
| Date | 2026-10-15 |
| Status | Complete; independent verification passed; frozen outcome inconclusive |
| Governing document | [Development guide](README.md) |
| Frozen scientific contract | [M1 protocol](01_protocol_and_alignment.md) and [configuration](../../configs/methods/att_fusion/temporal_patch_v1.yaml) |
| Implementation prerequisites | Accepted [M2 inputs](02_data_adapter.md) and [M3 models](03_models_and_verification.md) |
| Scope | Six development fits, raw validation predictions, seed ensembles, uncertainty, historical context and verified reporting |
| Execution | One RTX 4090; existing `bp-monitor` environment; float32 deterministic CUDA |

## Question and declared comparison

Does retaining the 30 ECG and 30 jointly R-aligned PPG tokens until after
attention improve recording-level BP predictions relative to averaging each
paired stream before attention? Both models retain the same five inputs,
encoders, two attention layers and CLS-plus-five-global-summaries regression
head. Both have 417,218 trainable parameters. The attention sequences contain
6 tokens for `matched_global_v1` and 64 for `temporal_patch_v1`.

This milestone executes the frozen M1 experiment. It does not change the
architecture, preprocessing, epochs, seeds or advancement rule in response
to validation results. Validation evidence is labelled development-selection
evidence because this split already supports method development.

## Execution contract

| Item | Fixed setting |
|---|---|
| Training | 720 subjects / 2,896 recordings |
| Validation | 180 subjects / exactly 724 frozen recording IDs |
| Fits | Two variants × seeds 0, 1, 2; six selected full fits; one retained technical restart documented below |
| Duration | Eight epochs / 368 updates per fit; final-epoch checkpoint |
| Training recipe | Unchanged M3 engine and M1 settings; no early stopping or validation during fitting |
| Preprocessing | Reuse M2 state fitted on training rows only |
| Predictions | Five-view mean within each seed, then arithmetic mean across three seeds per model |
| Primary endpoint | Raw recording-level `0.6 × SBP MAE + 0.4 × DBP MAE`, mmHg |
| Uncertainty | Paired subject-cluster bootstrap, 10,000 draws, seed 20261012, sorted frozen validation subjects |
| Decision | M1 promising / negative / inconclusive rule, including seed consistency and target guard |
| Historical anchor | Saved raw upstream FusionNet predictions on the same IDs; no reference retraining |
| Exclusions | Subject averaging, round correction, LightGBM blending, CLS-only models, final refit and competition-test prediction |

All six fits use the same CUDA backend. Same-seed initial model states and
augmented-batch digests must match across variants. All model stages must
complete before comparison metrics are computed. Unfavorable outcomes remain
in the report; no extra seeds, longer fits or search are added.

Metrics and seed ensembles use float64 arithmetic on the saved full-precision
per-seed predictions. Bootstrap draws resample whole subjects, retaining all
their recordings with multiplicity, and compute recording-weighted error
differences. The interval concerns the fixed fitted ensembles on this split;
it does not include training-seed uncertainty or remove selection bias.

The historical FusionNet has different inputs/branch organization, attention
depth and a previously recorded execution context. Its score is contextual.
The matched new models provide the primary test of pre-attention compression.

## GPU access and prerequisite checks

The previous CPU-only availability observation came from the agent's restricted
execution sandbox. Outside that sandbox, the unchanged `bp-monitor` Python
detects an RTX 4090 and completes a CUDA tensor calculation. NVIDIA driver
580.178.04 is installed; PyTorch is `2.11.0+cu128`. No driver, dependency or
environment changes are required.

Before full fits, the unchanged M3 acceptance procedure is run on `cuda:0`
in fresh artifacts. It checks both models, exact encoder parity, finite
gradients, missing-token masks, same-seed restart and saved-prediction replay.
Its four short training-only fits do not count as M4's six full fits. Existing
CPU smoke checkpoints and acceptance records remain intact. Cross-device
bitwise prediction equivalence is not required or claimed.

Strict M2 input replay remains mandatory. The earlier unexplained M3 input
replay interruption remains recorded in the M3 report; a new failure must
stop the affected run and preserve diagnostics rather than relax checks.

## Preservation and recovery

The pre-implementation snapshot is
`results/track1/att_fusion/temporal_patch_v1/m4_preservation_before_20261015.json`.
It protects 4,396 existing files and all 63 installed distributions, including
the accepted M2/M3 source, tests, configurations and completed artifacts.
The living development guide is excluded because its progress record must
advance. New implementation and artifacts use separate files and directories.

Completed stages can be reused only after their checksums, source/input/backend
identities and predictions are verified. Interrupted fitting restarts at its
original seed in a fresh attempt directory, retaining the failed attempt.
It does not resume a partial optimizer or scheduler state. Completed-output
overwrite, corrupted resume and incompatible provenance must fail.

Independent verification reconstructs metrics and subject-bootstrap
uncertainty, verifies all prediction IDs and labels, compares initial states and
sampled inputs across paired seeds, and reproduces checkpoint predictions with
fitting disabled. Final preservation checks cover the original snapshot and
the new accepted artifacts.

## Results and interpretation

The accepted study is
`results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered/`.
Its six final models passed exact paired-input checks and saved-model replay.
The [portable aggregate](../../docs/methods/att_fusion/m4_development_comparison.json)
records full-precision metrics, identities, verification and preservation.

All errors below are raw recording-level MAEs in mmHg on the same 724
validation recordings. An ensemble averages each model's three saved
prediction arrays; it does not average the three reported errors.

| Model | Seed / ensemble | SBP MAE | DBP MAE | Weighted MAE |
|---|---|---:|---:|---:|
| Matched global | 0 | 8.0080 | 5.5458 | 7.0231 |
| Matched global | 1 | 8.1204 | 5.6680 | 7.1394 |
| Matched global | 2 | 8.0688 | 5.5533 | 7.0626 |
| **Matched global** | **Three-seed ensemble** | **7.9794** | **5.5164** | **6.9942** |
| Temporal patch | 0 | 8.1194 | 5.5513 | 7.0921 |
| Temporal patch | 1 | 8.0187 | 5.5229 | 7.0204 |
| Temporal patch | 2 | 8.0385 | 5.5313 | 7.0356 |
| **Temporal patch** | **Three-seed ensemble** | **8.0110** | **5.4810** | **6.9990** |
| Historical upstream FusionNet | Saved raw ensemble; context only | 7.9772 | 5.4224 | 6.9553 |

Temporal minus matched-global ensemble weighted MAE is **+0.004843 mmHg**,
with a paired subject-bootstrap 95% interval of **[−0.106084, +0.116052]**.
The frozen outcome is **inconclusive**. Seeds 1 and 2 improve (−0.118976 and
−0.026959 mmHg); seed 0 worsens (+0.069040 mmHg). Ensemble DBP improves
by 0.035364 mmHg, while SBP worsens by 0.031648 mmHg. Thus the interval
overlaps zero and the no-target-degradation condition also fails.

Retain `matched_global_v1` as the default comparator. These results do not
establish either temporal superiority or equivalence. They concern this fixed
template-based design, training budget and reused validation split. The
bootstrap conditions on the fitted ensembles and does not quantify training
seed uncertainty. Historical differences are descriptive because the original
FusionNet has a different architecture and execution context.

### Resource use

| Measurement | Matched global | Temporal patch |
|---|---:|---:|
| Active trainable parameters | 417,218 | 417,218 |
| Attention sequence length | 6 | 64 |
| Measured training seconds, seeds 0 / 1 / 2 | 8.017 / 7.827 / 7.830 | 7.988 / 7.970 / 7.893 |
| Median measured training seconds | 7.830 | 7.970 |
| Peak CUDA allocation during training, MiB | 126.65–127.84 | 155.88 |
| Saved checkpoint bytes per fit | 1,734,101 | 1,734,101 |

Times include the frozen engine's training diagnostics and exclude broader
preparation, artifact checks and inference. They are observed execution costs,
not a controlled speed benchmark. Peak CUDA allocation is PyTorch's allocated
tensor memory, not total GPU residency. Per-seed process CPU RSS is also saved,
but is a cumulative high-water mark rather than a per-fit allocation measure.

The local report and PNG/SVG figure are in
`reports/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered/`.
The figure was rendered and visually checked. Detailed timing and memory
values are in the study's `resources.json` and the portable aggregate.

## Acceptance and retained technical recovery

CUDA acceptance passed: both models reproduced their short fits and saved
predictions exactly, all 15 input replays matched M2, and all protected files
and installed versions remained unchanged. The
[CUDA acceptance aggregate](../../docs/methods/att_fusion/m4_cuda_acceptance.json)
retains the unchanged M3 verification schema because the same procedure was
executed on a new backend.

The six full GPU fits completed in the fixed order: matched-global seeds
0, 1, 2, followed by temporal-patch seeds 0, 1, 2. The strict pairing check then
stopped the comparison before any validation metrics or final study manifest
were produced. The technical recovery below retains the original artifacts;
results do not determine which model is repeated.

### Retained pairing-check interruption

The original study is retained at
`results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu/`. Its six final
checkpoints and prediction exports have valid file checksums. Seed 0's global
and temporal runs have equal initial states and final data-generator states,
but their sampled-input digests differ at step 291 (epoch 7, batch 15). The
other 367 seed-0 digests, and all 368 digests for each of seeds 1 and 2, match.

Three new data-only replays of all eight epochs match the temporal seed-0
digests at every step and disagree with the original global run only at step
291. CPU-to-CUDA transfers reproduce each replay batch exactly. The original
batch tensors were not saved, so the differing component and root cause remain
unknown. This evidence does not diagnose a hardware problem or establish a
relationship to M3's earlier replay interruption.

Under M1's technical-failure policy, only matched-global seed 0 was restarted
from its original seed in the fresh accepted study directory. The other five
completed fits were reused byte-for-byte. The original study's 100 files remain
protected by `m4_20261015_pairing_failure.json`; the data-only evidence is in
`m4_20261015_pairing_data_replay/`, and the fresh study records explicit recovery
lineage. No source, epoch, seed, input definition or comparison criterion is
changed. No validation score was inspected to make this recovery choice.
The unchanged strict pairing check passed for all six accepted fits before
their comparison was computed.

A post-recovery artifact comparison found that the original and replacement
global seed-0 fits have identical initial/final model states, epoch histories,
step loss/gradient fields, training replay and validation predictions. Only the
step-291 input digest differs among their step records. This does not identify
the missing original input bytes or explain the discrepancy. Both attempts and
the unresolved cause remain documented; the excluded attempt is not scored as
an additional candidate. The comparison is saved in
`m4_20261015_seed0_recovery_comparison.json` beside the study directories.

Actual execution comprises **seven full eight-epoch fits / 2,576 updates**,
of which **six fits / 2,208 updates** form the declared comparison. The one
additional fit is the same-seed technical restart. CUDA acceptance separately
used four short fits / 16 updates. The three full data-only replays fit no model.

### Verification and preservation

Independent verification passed in
`results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered_independent_verify/`:

- Every final model reproduces its saved validation predictions exactly on CUDA;
  fitted preprocessing is reused with model/preprocessing fitting blocked.
- Frozen validation IDs, subject assignments and original BP targets match;
  each model has eight epochs, 368 updates and 417,218 active parameters.
- Same-seed initialization, all 368 sampled training batches and final data
  generator states match between variants. Prediction ensembles match exactly.
- A separate bootstrap implementation expands whole sampled subjects into
  recording rows. Its maximum difference from the production calculation is
  `2.354713646290918e-14` mmHg, below the declared `1e-10` absolute tolerance.
- Recovery lineage verifies the 100 retained original files, five unchanged
  reused fits, three canonical data replays and the one permitted replacement.
- All **318 tests pass**: 118 existing project, 52 upstream hybrid, and 148
  attention-fusion tests. New tests cover scoring, bootstrap/ties, orchestration,
  corrupt/incompatible resume, recovery and independent verification. Mocked
  operational tests do not add real scientific fits.
- All **4,396 protected pre-M4 files** and **63 installed package versions**
  remain unchanged. No dependency installation or driver change was needed.

The final delivery receipt is
`results/track1/att_fusion/temporal_patch_v1/m4_delivery_20261015.json`.
It binds the new implementation, tests, documentation, report, study and
acceptance evidence. The study manifest SHA256 is
`b89adfc63bee865fdb24c186ac4594d591ff9e1b7dcfde10d40582f8c6ac5c02`.

## Implementation and reproduction

| File | Responsibility |
|---|---|
| [study.py](../../src/bp_monitor_att_fusion/study.py) | CUDA prerequisite, six-fit orchestration, stage recovery, ordered exports and provenance |
| [comparison.py](../../src/bp_monitor_att_fusion/comparison.py) | Prediction ensembles, raw MAEs, paired subject bootstrap and frozen decision |
| [run_track1_att_fusion_study.py](../../scripts/run_track1_att_fusion_study.py) | Public `run` and `verify` commands |
| [verify_track1_att_fusion_m4.py](../../scripts/verify_track1_att_fusion_m4.py) | Independent metric/bootstrap reconstruction, artifact audit and no-fit GPU replay |
| [recover_track1_att_fusion_m4.py](../../scripts/recover_track1_att_fusion_m4.py) | Incident-specific, no-fit recovery preparation; verify original evidence and copy exactly five reusable fits |
| [report_track1_att_fusion_m4.py](../../scripts/report_track1_att_fusion_m4.py) | Aggregate figures and a local report from completed artifacts |

Run from the repository root in the shared `bp-monitor` environment with
GPU device access. The agent's GPU processes run outside its restricted
sandbox; an ordinary local terminal can access the GPU directly. For a new
execution, choose a fresh output directory and record the additional execution
as a reproducibility repeat rather than silently adding candidates.

The initial execution was:

```bash
python scripts/run_track1_att_fusion_study.py run \
  --prepared results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared \
  --output results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu \
  --device cuda:0
```

After the retained interruption and data-only diagnostics, the recorded
recovery and successful continuation were:

```bash
python scripts/recover_track1_att_fusion_m4.py \
  --source results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu \
  --output results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered \
  --failure results/track1/att_fusion/temporal_patch_v1/m4_20261015_pairing_failure.json \
  --replay results/track1/att_fusion/temporal_patch_v1/m4_20261015_pairing_data_replay/replay.json
python scripts/run_track1_att_fusion_study.py run \
  --prepared results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared \
  --output results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered \
  --device cuda:0 --resume
```

Independent acceptance and presentation were produced with:

```bash
python scripts/verify_track1_att_fusion_m4.py \
  --study results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered \
  --prepared results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared \
  --output results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered_independent_verify \
  --device cuda:0
python scripts/report_track1_att_fusion_m4.py \
  --study results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered \
  --output reports/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered
```

These paths now contain completed artifacts; use a fresh output for new
verification/reporting. The incident-specific recovery helper refuses existing
destinations and is not a general mechanism for replacing model outcomes.

The `run --resume` option verifies compatible completed seeds and restarts
only interrupted fits at their original seed. On a completed study it verifies
the six saved models, predictions and analysis without fitting or rewriting
artifacts. The separate `verify` command produces a new verification receipt.
The study commands accept explicit prepared/configuration and input paths.
Existing completed output directories are protected.

The independent verifier blocks both model fitting and preprocessing fitting.
It reconstructs each bootstrap draw by expanding sampled subjects into their
original recording rows, rather than using the production implementation's
subject error sums. Metrics and bootstrap values must agree within absolute
`1e-10` mmHg and zero relative tolerance; identities, saved predictions and
ensemble arrays must agree exactly.

## Follow-up boundary

The M1 rule yields an inconclusive result and retains the global comparator.
M5 remains the user-requested CLS-only versus CLS-plus-global readout study
in both token designs, planned regardless of M4's outcome. Its next action is
to freeze its own protocol, parameter accounting, fit budget and eligibility
of these saved controls for reuse. No M5 implementation or fitting has begun.
M4 does not automatically launch further fits, blending or a final-data refit.
