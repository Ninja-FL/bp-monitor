# M3 — Matched models and correctness verification

| Field | Value |
|---|---|
| Method / study | `att_fusion` / `temporal_patch_v1` |
| Date | 2026-10-15 |
| Status | Complete; real-data CPU acceptance passed |
| Governing document | [Development guide](README.md) |
| Scientific contract | Unchanged [M1 protocol](01_protocol_and_alignment.md) and [configuration](../../configs/methods/att_fusion/temporal_patch_v1.yaml) |
| Input boundary | Accepted [M2 adapter](02_data_adapter.md) and saved preprocessing |
| Scope | Both models, optimization/inference interfaces, persisted model stages and training-only correctness checks |

## Delivered implementation

| File | Responsibility |
|---|---|
| [models.py](../../src/bp_monitor_att_fusion/models.py) | Five encoders, paired global/local projections, positions, stream identities, missing tokens, two attention layers and regression |
| [engine.py](../../src/bp_monitor_att_fusion/engine.py) | Frozen optimizer/schedule/objective, independent data randomness, deterministic backend, histories and five-view prediction |
| [model_runs.py](../../src/bp_monitor_att_fusion/model_runs.py) | Model-stage provenance, checkpoint persistence, verified replay, prediction export and CLI dispatch |
| [run_track1_att_fusion_models.py](../../scripts/run_track1_att_fusion_models.py) | Separate model commands, preserving M2's preparation entry point |
| [verify_track1_att_fusion_m3.py](../../scripts/verify_track1_att_fusion_m3.py) | Real-data parity, initialization/mask checks, four short fits, deterministic restart, replay and preservation acceptance |
| [Isolated tests](../../src/bp_monitor_att_fusion/tests) | Architecture, training mathematics, persistence and regression checks |

The M2 source fingerprint includes its preparation CLI, package initializer and
runtime. All remain unchanged. M3 adds files and its own model source identity;
it does not extend or rewrite the accepted preparation command. The original
`bp_monitor` and `bp_monitor_hybrid` packages, M1 configuration/protocol, frozen
split, caches and completed experiments remain protected. No dependency
installation is required.

## Model contract

`AttFusionNet(variant)` consumes M2's sampled batch and returns standardized
`B × 2` outputs in SBP/DBP order. Supported variants are `matched_global_v1`
and `temporal_patch_v1`. Both construct identical trainable modules in the
same order; their compression before attention differs.

TAB, PPG morphology and ACC preserve the upstream encoder mathematics. The
paired ECG1 and PPG4 streams each have a width-48 waveform/derivative CNN,
producing a `B × 96 × 30` map. Each map supplies two live gradient paths:

- Mean/max pooling followed by the upstream `192 → 64` projection produces
  the original global summary used directly by the regression head.
- Transposing followed by a per-position `96 → 64` projection produces
  30 local tokens for attention.

The paired local tokens receive the same fixed sinusoidal time encoding,
with position coordinate `j−5`. The global control averages its 30 encoded
tokens immediately before attention; the temporal model retains all 30.

| Component | Matched global | Temporal patch |
|---|---|---|
| Sequence | CLS, TAB, PPG morphology, ECG, R-PPG, ACC | CLS, TAB, PPG morphology, 30 ECG, 30 R-PPG, ACC |
| Token count | 6 | 64 |
| Token width / heads / layers | 64 / 4 / 2 | Identical |
| Position encoding | Applied before paired-token mean | Applied to all paired local tokens |
| Readout | Updated CLS plus five original global summaries | Identical |
| Regression | 384 → 96 → 2 with specified GELU/dropout | Identical |
| Verified trainable parameters | 417,218 | 417,218 |

The five global summaries have no added stream or position embeddings. They
are not the Transformer-updated modality tokens. CLS and missing vectors start
at zero; stream identities start from normal noise with standard deviation
0.02. The two Transformer layers are cloned from one initialized layer, as
specified by M1. The fixed position tensor is a saved buffer, not a parameter.

`encode_tokens(batch)` exposes attention inputs, the boolean key-padding mask
and original masked global summaries for verification. An unavailable or
artificially dropped stream uses its learned missing vector in the bypass.
Its first attention slot receives that vector plus stream identity, without
position. A missing temporal stream's other 29 keys are masked; their query
outputs are discarded. TAB and CLS remain present. No additional modality
dropout or waveform sampling occurs inside the model.

Encoders still process unavailable rows before their outputs are masked,
preserving upstream BatchNorm behavior. Evaluation masking tests therefore
check independence from masked input values without asserting that arbitrary
changes to missing rows cannot affect training batch statistics.

## Training and inference interfaces

`engine.fit_model` accepts only a prepared training partition. It seeds model
initialization/dropout separately from M2's CPU data generator and uses the
frozen AdamW, 368-update OneCycle schedule, weighted absolute-error objective,
gradient clipping and float32 settings. It records losses, learning rates,
gradient norms, input-batch digests, initial/final model-state digests and
completed updates. No validation data argument or checkpoint selection enters
the training loop.

The full-fit interface requires the frozen 2,896 recordings / 720 subjects and
eight epochs. It is implemented for M4 but is not executed for M3 acceptance.
Each M3 smoke fit uses four updates from the beginning of the same 368-update
schedule; it does not replace that schedule with a four-update cycle.

`engine.predict` runs evaluation mode, averages all five fixed-view predictions,
then applies the saved training target center and scale 12. It returns float32
predictions in mmHg. The model stage exports ordered recording IDs, unrounded
arrays and CSV values. A smoke checkpoint is refused for validation prediction.
There is no competition-test prediction command in this development interface.

The backend selects CUDA when available, otherwise CPU, or accepts an explicit
CPU/CUDA device. It records the actual device and numerical settings, installs
the required cuBLAS workspace setting before CUDA initialization, requires
deterministic algorithms, disables TF32 and cuDNN benchmarking, enables cuDNN
determinism and uses four CPU threads. Exact replay is required on the recorded
backend; changing backend invalidates model-stage compatibility.

## Persistence and recovery

A completed stage stores its resolved configuration, fitted M2 preprocessing,
input/source/backend identities, seed, training history, tensor-only model
checkpoint, replay IDs/predictions and a completion manifest binding every
artifact checksum. Parameters and buffers, including BatchNorm state and fixed
positions, are restored with strict state-dictionary loading.

`run_kind=smoke` is distinct from `run_kind=development`. Smoke artifacts record
four updates and `final_epoch_checkpoint=false`; they cannot be resumed as
eight-epoch models. A development checkpoint must establish 368 updates and
eight completed epochs. Saved history/state consistency is checked before
publishing completion and again when loading.

`--resume` verifies an already completed compatible stage without fitting or
rewriting it. An interrupted stage is retained and rejected for continuation;
restart from its original seed in a fresh output directory. This is not
mid-training recovery. Corrupt/incompatible artifacts, unexpected files,
completed-output overwrites, concurrent writers and outputs overlapping
protected inputs are rejected. Verification writes to a separate fresh
directory. Physical input locations can change if all recorded content
identities still match.

## M3 execution and acceptance

The bounded acceptance procedure uses seed 0 for each model and repeats both
fits from initialization: **four fits × four updates = 16 optimizer updates**.
These are correctness smoke runs, not any of M4's six development fits.

It checks identical initial state for seeds 0/1/2, exact parameter counts and
cloned attention layers. Real-input encoder parity uses identical weights
against untouched upstream encoder routines; it does not claim that the whole
new network has the historical FusionNet's initialization or predictions.

Diagnostics select the first four frozen training rows in each of three
input-only categories: usable R with nonzero ACC, unavailable paired input,
and zero ACC with usable R. All five views are checked for encoder parity.
No BP values, validation scores or test signal quality select examples.
Synthetic unit tests additionally cover positions, gradients, padded keys and
the training mathematics.

Each saved smoke checkpoint must exactly reproduce its first-64-training-row
five-view predictions. Same-seed restart must reproduce weights, data draws,
step histories and epoch histories; elapsed time and observed memory are
measurements rather than equality criteria. The matched variants must consume
identical augmented batches. Prediction-only execution then covers all 2,896
training recordings. Preprocessing fitting and training are explicitly blocked
during load/verify/resume/predict checks. Validation prediction is rejected.

The [accepted aggregate](../../docs/methods/att_fusion/m3_model_verification_accepted.json)
records a successful run on 2026-10-15 using CPU, four threads and float32.
CUDA was unavailable in this session; CUDA execution and cross-device replay
have not been verified. No dependencies were installed or changed.

| Check | Accepted result |
|---|---|
| Instantiated capacity | 417,218 trainable parameters per model |
| Initial state | Exactly equal across variants for each of seeds 0, 1 and 2; attention layers start as identical clones |
| Upstream global-encoder parity | Exact outputs for all five streams, five views and 12 diagnostic training rows; maximum absolute difference 0 |
| Availability handling | Finite mixed/all-waveform-missing predictions; temporal missing pair has 58 masked keys; perturbing masked keys leaves CLS unchanged |
| Optimization paths | Nonzero gradients through paired CNNs, global projections and local projections |
| Matched input draws | Identical augmented batches for both variants |
| Restart determinism | Both four-update fits reproduce states, sampled inputs and step/epoch histories exactly from the original seed |
| Saved-model replay | All four checkpoints reproduce five-view training predictions exactly; load, verify, completed resume and predict run with training blocked |
| Saved preprocessing | Fitting blocked throughout acceptance; all 15 full input replays exactly match accepted M2 evidence |
| Prediction export | All 2,896 training IDs exported; smoke validation prediction refused |
| Preservation | All 4,311 protected files and all 63 installed distribution versions unchanged |
| Experimental boundary | Zero full development fits, validation predictions, selection steps or competition-test predictions |

All **266 tests pass** in the shared environment: 96 attention-fusion tests
(45 M2 plus 51 M3), 118 original-method tests and 52 upstream-hybrid tests.
The M3 tests cover model mathematics, positions/masks, gradient paths,
optimizer/scheduler behavior, five-view inference, checkpoint replay,
corruption/provenance rejection and output protection. CLI help, Python
compilation and whitespace checks also pass.

Local evidence is retained under
`results/track1/att_fusion/temporal_patch_v1/`:

- `m3_20261015_accepted_retry1/`: accepted run, four model bundles, verification
  receipts, training prediction export and aggregate acceptance record.
- `m3_preservation_before_20261015.json`: pre-implementation file/package
  inventory used by both acceptance and delivery checks.
- `m3_20261015_accepted/` and `m3_20261015_first_attempt.json`: retained first
  attempt and its technical-failure record, described below.
- `m3_delivery_20261015.json`: final source, test, documentation and artifact
  checksums, acceptance links and completed verification inventory.

### Retained first-attempt interruption

The first acceptance attempt completed one four-update matched-global fit,
including checkpoint verification and completed-stage resume. Before its
restart fit, the unchanged M2 loader rejected a preprocessing replay with
`ValueError: Saved preprocessing replay differs`. That attempt did not capture
which record fields differed. The cause has not been reproduced or established;
the completed checkpoint and failure record remain intact.

A fresh-process full replay, six consecutive full-cache/model-load replays and
eight in-memory replays alternating with inference subsequently matched M2
exactly. No frozen source, input or scientific setting was changed. The
acceptance script gained diagnostic capture for any recurrence, while retaining
the same strict equality guard. A new output directory and the original seeds
were then used for the successful acceptance run; all 15 input replays passed.

There were **five real-data smoke fits / 20 optimizer updates across both
attempts**: four updates in the retained first attempt and 16 in the accepted
run. These were correctness checks; none counts toward M4's six full fits or
supports an accuracy claim. The unexplained earlier interruption remains an
operational observation, and strict replay checks remain required for M4.

## Commands

Run from the repository root in the existing `bp-monitor` environment. Use
fresh output directories. For example:

```bash
python scripts/run_track1_att_fusion_models.py smoke \
  --prepared results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared \
  --variant temporal_patch_v1 --seed 0 \
  --output results/track1/att_fusion/temporal_patch_v1/m3_example_smoke
python scripts/run_track1_att_fusion_models.py verify \
  --prepared results/track1/att_fusion/temporal_patch_v1/m2_20261015_prepared \
  --bundle results/track1/att_fusion/temporal_patch_v1/m3_example_smoke \
  --output results/track1/att_fusion/temporal_patch_v1/m3_example_verify
python scripts/verify_track1_att_fusion_m3.py \
  --output results/track1/att_fusion/temporal_patch_v1/m3_repeat_accepted \
  --aggregate results/track1/att_fusion/temporal_patch_v1/m3_repeat_aggregate.json
python -m unittest discover -s src/bp_monitor_att_fusion/tests -q
python -m unittest discover -s tests -q
python -m unittest discover -s src/bp_monitor_hybrid/tests -q
```

The model entry point provides `smoke`, `fit`, `predict` and `verify` with
explicit `--prepared`, `--output`, `--device`, `--config`, `--data-root`,
`--cache` and `--split` paths as applicable. `fit` executes one frozen
eight-epoch development seed and is reserved for M4 execution. No full-fit
command is part of this milestone's acceptance run.

## Follow-up and limits

M4 will execute the six predeclared development fits, predict the 724
validation recordings and report metrics, paired uncertainty, seed behavior
and actual full-run costs. Smoke losses and timing are not model-quality or
convergence evidence. The 64-versus-6 sequence length increases attention
matrix entries by about 114 times, but does not imply that total runtime or
memory increases by that factor.

The CLS-only study remains planned M5. M3 implements the original
CLS-plus-five-global-summaries head in both variants. No new validation
selection, LightGBM fitting, blending, final refit or competition-test
prediction is part of M3.
