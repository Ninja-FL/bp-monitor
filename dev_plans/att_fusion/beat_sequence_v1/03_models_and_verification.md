# BS3 — Beat encoders, sequence attention and model correctness

| Field | Value |
|---|---|
| Study | `att_fusion / beat_sequence_v1` |
| Date | 2026-10-16 |
| Status | Complete for the recorded CPU/GPU correctness checks; runtime incidents retained and unresolved |
| Frozen science | [BS1 protocol](01_input_audit_and_protocol.md) and [configuration](../../../configs/methods/att_fusion/beat_sequence_v1.yaml) |
| Accepted input boundary | [BS2 cache and adapter](02_beat_cache_and_adapter.md) |
| Scope | Four model variants, training/inference interfaces, training-only CPU/GPU correctness checks and resource measurements |

## Model contract

BS3 consumes the accepted BS2 prepared bundle. It does not rerun raw signal
extraction or change sampling, normalization, timestamps, context inputs or
the subject split. No historical model or input module is edited.

| Arm | New branch | Intended comparison | Expected parameters |
|---|---|---|---:|
| A / `average_waveform` | Average selected normalized waveforms, then joint CNN | Early-averaging control | 495,554 |
| B / `mean_beat_embeddings` | Joint CNN per beat, then mean embeddings | B−A tests averaging location | 495,554 |
| C / `unordered_beat_attention` | Per-beat CNN, attention without time codes, masked mean | Attention aggregation control | 529,026 |
| D / `timed_beat_attention` | Per-beat CNN plus physical-time codes, attention, masked mean | D−C tests access to timestamps | 529,026 |

The new CNN receives five aligned channels plus their four-times first
differences. Four biased convolution/GELU blocks have widths 48, 48, 96, 96,
kernels 7, 5, 5, 3, and strides 1, 2, 1, 2. Their `96 × 30` feature map is
pooled by temporal mean and maximum, projected from 192 to 64 values, and
passed through GELU. It has no normalization layers or dropout. Existing
context encoders retain their historical normalization and dropout.

C/D use one pre-normalized Transformer layer of width 64, four heads and
feed-forward width 128, with GELU and dropout 0.2. The inner attention has
neither a CLS token nor a causal mask. It produces one summary by averaging
updated valid tokens. D alone adds fixed sinusoidal physical-time codes at
scale 0.1, with 32 periods from 0.5 to 128 seconds. Periods and trigonometry are
computed on CPU float64, then cast to float32. Original time gaps remain.

The effective beat mask is `beat_valid_mask & beat_present[:, None]`. Padded
or unavailable/dropped beats do not enter the new CNN. Empty rows bypass
sequence attention and use a learned missing summary. All arms append one
typed 64-value summary to the original matched-global outer fusion:
`CLS, TAB, PPG morphology, ECG, R-PPG, ACC, beat summary`.

The two-layer outer attention and head are unchanged. The head receives the
updated outer CLS plus five original global summaries (384 values); the new
beat summary has no direct head bypass. ECG/PPG remain jointly encoded inside
each beat. Separate modality tokens and within-beat attention remain deferred.

All encoders, attention and head parameters train jointly from fresh weights.
The same-seed original context/fusion/head state is exact across arms; private
CPU seeds `50000/60000/70000 + seed` initialize the new CNN, summary vectors and
inner attention while restoring the original post-initialization CPU RNG.
Common selected input batches are matched across arms. Architecture-specific
dropout streams are reproducible, but are not claimed identical across arms.

## Training and monitoring interface

The implementation supports the frozen BS4 recipe: 32 epochs, batch size 64,
AdamW with maximum LR 0.002 and weight decay 0.05, the 1,472-step OneCycle
schedule, weighted absolute loss, target scale 12 and gradient clipping at 1.
Training statistics and target centers come from the saved BS2 preprocessing.
The full recipe is defined in the immutable configuration, not this summary.

Every development epoch saves clean full-training and validation predictions
and SBP/DBP/weighted MAE, alongside augmented training loss and learning rate.
Monitoring must leave model buffers, module modes and all training generators
unchanged. Five fixed context-view predictions use the same selected beat
sequence; standardized float32 outputs are averaged before target inversion.

Final epoch is primary. Earliest best validation is secondary, requiring an
improvement greater than `1e-9`; no early stopping is added. Storage retains
final, best and one rolling epoch-boundary recovery checkpoint, together with
all epoch predictions and metrics. Recovery includes model, optimizer,
scheduler, Python/NumPy/CPU/CUDA RNG and both private input generators.

BS3 uses only short, explicitly labelled training-only QA. Its monitor subset
comes from training rows and is not a held-out validation performance result.
The existing `validation` metric slot in the fitting interface is identified
as training-only in every QA receipt. The 12 full development fits, learning
curves and scientific comparisons belong to BS4 and are not launched by BS3.

## Implementation and commands

New isolated files:

- `src/bp_monitor_att_fusion/beat_models.py`: four architectures and physical time codes.
- `src/bp_monitor_att_fusion/beat_engine.py`: fitting, five-view prediction, monitoring and transactional recovery.
- `src/bp_monitor_att_fusion/beat_model_runs.py`: accepted-input binding, CLI stages and saved-model replay.
- `scripts/run_track1_att_fusion_beat_models.py`: `smoke`, `fit`, `predict` and `verify` commands.
- `scripts/verify_track1_att_fusion_bs3.py`: independent CPU/CUDA correctness acceptance.
- Separate `test_beat_models.py`, `test_beat_engine.py`, `test_beat_model_runs.py`
  and `test_beat_model_verification.py` under the attention package's test tree.

The CLI accepts explicit configuration, prepared-bundle, beat-cache, parent-cache,
raw-data and split paths, plus device and output selection. Reusing relocated
inputs requires identical content. Outputs must be separate from sources,
inputs and existing completed bundles. Completed fits can be checked with
explicit compatible resume; they are never overwritten. A full `fit` additionally
requires the matching completed BS3 CPU and GPU acceptance record.

Example saved-model replay, using a completed model bundle and a new destination:

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/run_track1_att_fusion_beat_models.py verify \
  --bundle <completed-fit-directory> --device cuda:0 \
  --prepared results/track1/att_fusion/beat_sequence_v1/bs2_prepared_v1 \
  --output <new-verification-directory>
```

## Acceptance and preservation

The declared budget is 32 CPU optimizer updates (four per arm, repeated twice)
plus 48 CUDA updates (four per arm for uninterrupted, recovered and
monitoring-disabled executions). The short QA schedule is recorded separately
from the independently checked full 1,472-step schedule. Any technical retry
must be retained and counted separately.

Independent checks cover exact shared initialization, active parameter counts,
gradients through all intended paths, averaging controls, padding/missingness,
time-code mathematics and permutation behavior. Jointly permuting beat content,
attached timestamps and masks should preserve prediction; changing the
content/time association can affect D. C receives no timestamp information.

QA selects 128 frozen training rows by coverage and original order, including
full, short and unavailable sequences. A 32-row training-only monitor subset
also includes these cases. No selection consults BP values. CPU repeats must
match; CUDA recovery and monitoring controls must match uninterrupted training.
Every saved final/best checkpoint must reproduce its recorded predictions.
Record peak GPU memory, runtime and checkpoint size for these actual models.

Before implementation, the preservation snapshot captured 17,396 historical
files and 63 installed package versions. Only the living development guide is
excluded from the unchanged-file requirement. No dependencies were installed or
changed. Existing and new test suites passed in the shared `bp-monitor`
environment.

The BS2 extraction cause remains unresolved. These models consume its accepted
guarded cache; BS3 checks do not diagnose that cause. Any new discrepancy stops
verification with retained evidence. BS3 acceptance establishes the implemented
model/input behavior on the recorded backends, not universal runtime immunity.

## Execution evidence

All 614 tests pass: 118 original, 52 hybrid and 444 attention tests, including
66 new BS3 tests. The shared environment and historical implementations are
unchanged. The implementation records per-epoch clean training and validation
metrics; full development learning curves will be produced by BS4.

The independent CUDA verifier completed all 48 planned optimizer updates on
the RTX 4090. Each arm's uninterrupted, recovered and monitoring-disabled
execution has identical model, optimizer, scheduler and RNG states. Saved
final/best predictions replay exactly. A separate public CLI replay and
saved-artifact audit also passed. These are training-only correctness results,
not validation performance measurements.

Two CPU acceptance attempts stopped before any model updates: a native process
crash, followed by an exact prepared-input replay rejection. Their causes have
not been established, and they are not assumed to share a cause. The second
event occurred while rebuilding inputs from the accepted cache, so fixed-cache
reuse does not establish immunity to the unresolved runtime behavior. The
input guard prevented those inputs from entering fitting. Both incidents are
retained with zero discarded model updates. Passing other executions does not
explain these failures.

After the checksum-bound D030 review, one observed invocation of the unchanged
CPU verifier passed all 32 planned updates. It captured actual-versus-saved
input verification before the existing guard and found no differences. Each
arm's two complete executions matched exactly. The accepted CPU and CUDA
executions total all 80 planned updates; no additional model fits or BS4
development experiments were run. Independent saved-artifact audits and final
preservation checks are recorded in the
[aggregate acceptance](../../../docs/methods/att_fusion/bs3_model_acceptance.json)
and [delivery record](../../../docs/methods/att_fusion/bs3_delivery.json).

See the [BS3 report](../../../reports/track1/att_fusion/beat_sequence_v1/bs3_models/README.md)
for execution receipts, incidents, source hashes and measured resource use.
