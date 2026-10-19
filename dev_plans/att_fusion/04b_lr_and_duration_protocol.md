# M4 extra exploration — learning rate, duration and epoch monitoring

| Field | Frozen contract |
|---|---|
| Study | `m4_extra_lr32_v1` |
| Authorization | User requested the discussed longer-training/LR exploration, per-epoch validation, compact checkpoint retention and one best-validation model per fit |
| Status of this document | Protocol fixed before development fits; execution evidence belongs in a separate results record |
| Parent | [Completed M4](04_development_comparison.md); its original experiment remains unchanged |
| Configuration | [m4_extra_lr32_v1.yaml](../../configs/methods/att_fusion/m4_extra_lr32_v1.yaml) |
| Method | Same two M3 architectures and M2 inputs; no CLS-only implementation in this exploration |

## Questions and fixed budget

Inspect learning trajectories beyond eight epochs and test whether larger
learning-rate schedules improve validation performance. The scope is 18
development fits: two architectures (`matched_global_v1`, `temporal_patch_v1`),
maximum learning rates 0.002, 0.004 and 0.008, and seeds 0, 1 and 2. Each fit
starts from its original random initialization and runs all 32 epochs, with
64-record batches, 46 updates per epoch and 1,472 updates per fit. The declared
total is 26,496 optimizer updates. No performance-driven retries, extra rates,
seeds or adaptive stopping are permitted in this study.

The original 720 training subjects / 2,896 recordings and 180 validation
subjects / 724 recordings are unchanged. All training statistics, target
centering, templates, missing-input behavior and five-view inference are
inherited from accepted M2/M3 artifacts. No test labels or predictions, new
extraction, blending, subject averaging, round correction or final refit enter
this exploration. Signal failures retain their original denominator.

Both architectures retain 417,218 active parameters and their CLS-plus-global
readout. Encoders, attention and head are jointly trained. All other optimizer,
gradient-clipping, augmentation and deterministic float32 CUDA settings retain
the frozen M1 values. The shared `bp-monitor` environment and RTX 4090 are used.

## Learning-rate schedule

The optimizer is AdamW with the original weight decay, betas and epsilon.
OneCycleLR uses 1,472 total steps, cosine annealing, `pct_start=0.15`,
`div_factor=25`, `final_div_factor=10000` and the original momentum settings.
Only the candidate maximum rate and the declared cycle length change.

| Maximum rate | Starting rate | Minimum rate |
|---:|---:|---:|
| 0.002 | 0.00008 | 0.000000008 |
| 0.004 | 0.00016 | 0.000000016 |
| 0.008 | 0.00032 | 0.000000032 |

These settings scale the entire schedule. Stretching the cycle also changes
its first eight epochs relative to M4. This is a revised training recipe,
not a continuation of the original checkpoints or an isolated intervention
on epoch count. Compare learning rates within this 32-epoch experiment; the
original eight-epoch results remain historical context.

## Monitoring and retained checkpoints

After each epoch, evaluate the completed model on every training and validation
recording, using the original five fixed views and averaging predictions.
Disable augmentation and dropout, use saved normalization/BatchNorm statistics,
and perform no gradient update. Verify that evaluation leaves model state,
Python/NumPy/Torch CPU/CUDA random states and the separate data generator
unchanged. Persist the two full-precision prediction arrays and SBP/DBP/weighted
MAE for every epoch. Score predictions against original float64 target values;
do not reconstruct labels by reversing rounded standardized targets.

Keep the online augmented training loss as a separate optimization diagnostic.
Its changing model weights, sampled views and dropout distinguish it from
the clean training-set evaluation. Only the latter is directly comparable
with validation evaluation. A persistent increase in validation error while
clean training error falls supports overfitting; isolated increases or an
unchanged validation error do not establish a precise onset.

The primary checkpoint is epoch 32 for every run. Also retain one secondary
best-validation checkpoint per fit, selected by five-view recording-level
`0.6 × SBP MAE + 0.4 × DBP MAE`. Replace the current best only for improvement
greater than `1e-9`; retain the earliest epoch otherwise. The first finite
epoch initializes the best checkpoint. Validation selection never changes
training duration, weights, preprocessing or schedule.

Retain three checkpoint files per completed fit: final model, best-validation
model, and one rolling full recovery state. The latter may include a copy of
best weights to support crash-safe publication, as well as model, optimizer,
scheduler, all random states, data-generator state and completed-epoch evidence.
Its exact size is reported after execution. Metrics and predictions for all
epochs remain available; no archive of 32 model checkpoint files is created.
Only the new rolling recovery file and its derived incomplete-run sidecars may
be replaced. Completed experiments and original M4 artifacts stay immutable.

Recovery is supported only from an integrity-verified completed-epoch commit.
An interrupted partial epoch is repeated from that boundary. Exact recovered
training must first pass a training-only CUDA correctness test. Corrupt or
incompatible provenance is rejected rather than silently refitted.

## Pairing and technical diagnostics

Use the unchanged isolated data generator for each seed across all six
architecture/rate combinations. Generate each seed's 32-epoch sampled-input
digest sequence twice before training; require exact equality and compare
the first 368 digests with accepted M4. Check every actual training batch
against this canonical sequence before updating weights. Save the actual
batch and generator state when a mismatch occurs, then stop the affected run.
This strengthens diagnostics for the unresolved historical M4 input-hash
event without weakening its checks or rewriting that event's explanation.

Initial model states must match for the same seed across architectures and
learning rates. Network dropout streams may diverge with attention sequence
length; sampled data remains identical. Finite gradients, finite model state,
parameter counts, schedule progress, exact recording membership and saved
prediction replay are acceptance requirements. Technical incidents and their
additional work must be retained and reported separately from the 18 planned
fits. Numerical instability is an outcome, not authorization for an undeclared
replacement learning rate or altered gradient clipping.

## Comparisons and interpretation

For each architecture/rate, compute 32 epoch-wise train/validation ensembles
by averaging the three seeds' predictions in float64, then computing errors.
Do not average the seed MAEs to obtain an ensemble MAE.

The primary report compares final-epoch ensembles and all corresponding seed
results. The secondary report averages each seed's individually selected best
checkpoint; explicitly list those possibly different epochs. This secondary
ensemble is not a single common-epoch checkpoint or an unbiased performance
estimate. Do not select another ensemble epoch or train on validation targets.

Report seven final-epoch contrasts: temporal minus global at each of the three
learning rates, and 0.004/0.008 minus 0.002 within each architecture. Resample
the same sorted 180 validation subjects with replacement for all contrasts,
retaining their recording multiplicities. Use 10,000 NumPy `default_rng(20261012)`
draws and pointwise 2.5/97.5-percentile linear intervals for SBP, DBP and
weighted MAE. These intervals are descriptive, conditional on fitted models,
and unadjusted for multiple exploration; they do not account for hyperparameter
or checkpoint selection. Report seed variation separately.

All findings are development-selection evidence on the repeatedly used split.
The original M4 advancement gate is not applied as a confirmatory test of this
expanded search. Any rate ranking is descriptive; this milestone does not
automatically freeze an M5 recipe. M5 must use matched training schedules,
duration and checkpoint policies across readouts, with provenance-checked
control reuse declared in its own protocol.

## Isolation and acceptance

Before implementation, snapshot checksums of all accepted source, configuration,
input and historical artifacts, including completed M4: 4,700 protected files
and 63 installed distributions. The living development guide is excluded from
the snapshot so it can record progress. New modules, scripts, configuration,
tests, results and reports use separate names; no frozen M1–M4 file is edited.

Acceptance requires training-only CUDA checks for exact interrupted/resumed
training and evaluation state preservation, all existing and new tests,
checksum/source/input/environment-bound recovery, the complete declared
exploration, independent prediction/metric/bootstrap verification, rendered
and inspected learning curves, actual checkpoint storage reporting, and final
preservation checks. The separate results record will retain every outcome
and any technical incident. No M5 fits are authorized by this study.
