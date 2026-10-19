# M6 — Separate ordinary training from numerical diagnostics

Authorized 2026-10-16. This is a prospective execution-policy revision for the
Mean Beats full-data application. It preserves the scientific recipe in
[07_mean_beat_final_refit.md](07_mean_beat_final_refit.md), while replacing its
routine exact reconstructed-input gates in the new `m6_mean_beat_final_v2`
execution only. The original specification, interrupted runs and diagnostic
evidence remain unchanged. This revision does not claim to identify or fix the
underlying cause of the recorded numerical discrepancies or native crashes.

## Purpose and scope

The user authorized moving repeatability diagnostics out of the normal training
path so that model development can continue without requiring bitwise equality
of repeatedly reconstructed batches. The observed tiny differences motivated a
separation of responsibilities, not a change to the architecture, data or
scientific endpoint. Failed numerical diagnostics must be visible in their own
reports; they must not erase a completed, valid training epoch.

Only new versioned implementation, configuration, tests and result/report
namespaces are added. The living development README records the decision.
Historical BS1/BS2 audits and accepted caches, BS3 source, BS4 checkpoints and
results, the completed M6 development comparison, upstream submissions and the
incomplete v1 final application stay intact. Their original checks and known
limitations remain part of their records. Do not relabel a historical failed
check as passed, edit the original thresholds or silently import old fits.

## Unchanged scientific recipe

| Component | Fixed choice |
|---|---|
| Architecture | BS4 B, `mean_beat_embeddings`; unchanged five context paths and joint ECG/PPG beat CNN followed by masked mean pooling |
| Full training population | All 900 labelled subjects / 3,620 recordings |
| Competition test population | 100 subjects / 401 recordings; no test targets, tuning or upload |
| Neural fits | Five fresh seeds 1000–1004, 11 fixed epochs each; no v1 checkpoint imports |
| Optimizer and schedule | Unchanged AdamW, loss and clipping; maximum LR 0.002, first 11 epochs of the original 32-epoch OneCycle schedule |
| Updates | Batch size 64; 57 updates/epoch, 627/seed and 3,135 total; schedule budget 1,824 steps/seed |
| Inputs | Accepted individual beats, K32 sampling, original augmentations, dropout, preprocessing and missing-input handling |
| Target transform | Full-labelled-training means and common scale 12; no test contribution |
| Checkpoint | Fixed epoch 11; no validation selection or early stopping |
| Inference | Five deterministic context views per seed; unchanged float32 view/target arithmetic and float64 mean of per-seed mmHg predictions |
| LightGBM | Reuse the original five full-data SBP/DBP pairs, seeds 0–4 |
| Blend | Frozen grid value `0.7000000000000001` neural plus its LightGBM complement; shared across outputs |
| Standard postprocessing | Subject averaging and full-training recording-round correction |
| High-BP alternative | The same standard predictions, with fixed 1.3 stretch above full-training target medians |

Starting all five fits afresh gives v2 one consistent execution policy. It does
not invalidate the completed v1 seed, but none of v1's completed or partial
neural fits supplies this ensemble. The user-approved 11-epoch duration remains
the median of development best epochs 11/23/9, not a newly selected optimum.

## Reuse completed preparation

Import the already completed preparation at
`results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3/prepared`.
Its manifest binds the saved arrays, metadata, fitted preprocessing, labelled
and target-free test inventories and accepted extraction evidence. The new
configuration pins the original manifest's file hash and the original v1
protocol/configuration alongside the upstream and development dependencies.

The importer verifies artifact checksums, required keys, array shapes/dtypes,
recording order, unique IDs, subject counts, training target alignment and the
absence of test targets. Numerical tensors, valid-beat pools and fitted
parameters must be finite. Unavailable beats remain represented by masks and
padding; those recordings are retained. A different dataset, changed saved file,
invalid schema or wrong identity is a hard failure.

No raw-signal extraction, normalization refitting, repeat extraction or canonical
batch-hash generation is needed to consume this accepted bundle. Loading
persisted arrays does not require reconstructing their full floating-point
hashes from newly allocated tensors. Exact file checksums remain mandatory and
are distinct from exact equality of repeated numerical computations.

The shared `bp-monitor` environment remains unchanged. Record its package
versions and new source/input identities. Snapshot protected historical files
before execution and compare them afterward; the new namespace and explicitly
authorized living README edit are not historical artifacts to overwrite.

## Ordinary training and recovery

The ordinary loop performs sampling and augmentation, forward propagation,
weighted loss, backpropagation, gradient clipping, optimizer and scheduler
updates. It enforces structural input checks and rejects nonfinite input,
prediction, loss, gradients or model state. Those checks must not compare each
batch with a canonical numerical hash or repeat preprocessing solely to test
bitwise reproducibility.

After each completed epoch, save the model, optimizer, scheduler, random-number
state and completed update count as an atomic recovery checkpoint **before**
clean training-set monitoring or optional diagnostics. Keep one rolling recovery
state and the fixed final checkpoint, rather than every epoch's model file.
Record monitoring status separately, including any failed or incomplete
monitoring stage. Preserve the completed epoch if monitoring subsequently fails;
never silently claim the missing metrics exist.

Clean five-view training performance remains recorded each epoch, together with
loss, learning rate, time and update counts. Full-data refitting has no held-out
validation labels; no test performance or test predictions are used for epoch
selection. The original development runners and their validation curves are
unchanged.

Recovery is explicit and limited to checksum-verified v2 completed seeds or v2
committed epochs with matching source, configuration, input and backend identity.
Resume restores the saved optimizer/scheduler/random state. Do not overwrite a
completed run, substitute a partial ensemble, automatically retry a native crash
or treat an invalid/nonfinite calculation as a harmless diagnostic warning.
Interrupted updates and separate smoke-test updates are reported separately.

## Separate stages and diagnostics

| Stage | Responsibility |
|---|---|
| `prepare` | Verify and import the accepted preparation and upstream dependencies; write v2 provenance without new extraction |
| `train` | Fit or explicitly resume the five fixed neural seeds; save histories and committed recovery states |
| `finalize` | Use all five fixed final checkpoints, average predictions, apply the frozen blend/postprocessing and write submission artifacts |
| `predict` | Load the saved complete pipeline and reproduce predictions into a fresh directory, with no fitting or selection |
| `diagnose` | Run repeatability checks in a separate output directory; measure exact and numerical differences without modifying or advancing training |
| `verify` | Check completed artifact/identity integrity and the separate saved-pipeline replay before acceptance |
| `study` | Compose the ordinary preparation, fitting and finalization stages; do not invoke optional diagnostics |

The optional diagnostic command may inspect selected cached inputs, repeated
batch reconstruction and retained comparison evidence. Report shapes, exact
equality, number of differing values and maximum absolute/relative error when a
comparison is meaningful. A diagnostic mismatch is reported as such, independently
of the fit's completion state. A diagnostic's invalid-data discovery still needs
technical review; separating reports must not conceal corruption or nonfinite
values. Re-running raw extraction remains a separate targeted investigation,
not a prerequisite of the ordinary runner.

Diagnostic execution must not consume or alter the training process's random
state, update weights, choose a checkpoint or change a hyperparameter. Source,
input, configuration and output identities are attached to each diagnostic
receipt. A diagnostic failure cannot by itself mark valid completed training
updates as discarded.

## Verification policy

The following distinctions are frozen before v2 production fitting:

| Verification | Required policy |
|---|---|
| Saved artifact integrity | Exact SHA-256 against recorded files and sealed manifests |
| Identity, partitions, labels, order, masks and schema | Exact checks; no numerical tolerance for wrong rows or targets |
| Ordinary computed tensors | Structural/finite checks; no routine reference-hash equality gate |
| Reconstructed model predictions | Separate numerical comparison in mmHg using `abs(actual-reference) <= 1e-5 + 1e-6 * abs(reference)`; reject nonfinite values; record actual maximum errors |
| Arithmetic from the same saved predictions | Exact ensemble/stage/rounding reconstruction using the specified original arithmetic |
| Submission inventory and formatting | Exactly 401 unique IDs in official order, required columns, finite predictions, SBP greater than DBP and prescribed two-decimal formatting |

The prospective prediction tolerances address floating-point replay; they are
not a clinical performance threshold or a mechanism for accepting file changes.
They must not be enlarged after seeing a failing run. Repeated prediction CSVs
are checked against rounding of their own underlying values, while numerical
comparison uses unrounded predictions. Report any cross-replay CSV rounding
differences explicitly; exact input IDs and output schema remain required.

Tests must cover the unchanged sampling and training mathematics, random-state
handling, schedule prefix, finite-value checks, cache corruption/identity
rejection, epoch commitment before monitoring, recovery, separate diagnostics,
prediction tolerance boundaries, arithmetic and submission ordering. Run the
existing original, hybrid and attention suites plus isolated new tests. A short
GPU smoke run verifies the operational path without contributing checkpoints to
the final five-model ensemble.

## Completion and reporting

Use `m6_mean_beat_final_v2` result and report namespaces and a new source/config
identity. The completed application requires all five fresh final models,
histories, reused LightGBM bindings, per-view/per-seed/ensemble predictions,
postprocessing/calibration artifacts, both 401-row CSVs, separate prediction
replay and independent verification. Preserve existing submissions and generate
new files locally only. Report no test MAE without test labels.

Implementation delivery, smoke validation and completion of the full experiment
are distinct statuses. Record execution progress and any failures separately
from this prospective policy. A process crash, artifact corruption or nonfinite
training computation still leaves the experiment incomplete until resolved.
