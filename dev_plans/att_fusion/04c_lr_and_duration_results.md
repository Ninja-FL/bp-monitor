# M4 extra exploration — execution and results

| Field | Value |
|---|---|
| Study | `m4_extra_lr32_v1` |
| Status | Complete: 18 GPU fits, independent verification and reports passed |
| Governing protocol | [Frozen extra-study protocol](04b_lr_and_duration_protocol.md) |
| Configuration | [32-epoch learning-rate grid](../../configs/methods/att_fusion/m4_extra_lr32_v1.yaml) |
| Original experiment | [Completed eight-epoch M4](04_development_comparison.md), preserved unchanged |
| Scope | Two architectures × max LR 0.002/0.004/0.008 × seeds 0/1/2, 32 epochs each |
| Environment | Existing `bp-monitor`; RTX 4090; deterministic float32 CUDA |

## Implementation and correctness

New modules `exploration.py`, `exploration_engine.py` and
`exploration_analysis.py` reuse the accepted M2 inputs and M3 models without
editing their sources. Training uses the original optimizer mathematics with
the declared longer OneCycle schedule. Clean five-view training/validation
predictions are saved after every epoch; the final epoch is primary and each
fit's earliest best-validation checkpoint is retained separately.

The new rolling recovery checkpoint commits a completed epoch atomically and
includes model, Adam state, scheduler, Python/NumPy/Torch CPU/CUDA random
states, the independent data generator, completed-epoch evidence and a copy
of best weights. The copy supports consistent recovery if publication of the
best checkpoint or prediction sidecars is interrupted. Consequently, measured
storage includes more than a minimal optimizer checkpoint; exact bytes are
reported in the completed resource accounting below. Completed fits retain only `latest.pt`, `best.pt`
and `final.pt` as checkpoint files.

Training-only GPU acceptance passed for both architectures at max LR 0.008:

- Six two-epoch correctness fits, 24 optimizer updates total; two deliberate
  epoch-boundary interruptions resumed exactly.
- Uninterrupted and recovered final states, best selections, training steps
  and predictions match exactly.
- Running clean evaluation between epochs leaves the training trajectory
  identical to an explicit training-only check with monitoring skipped.
- Final/best checkpoint predictions replay exactly; random initialization
  matches the original M4 model for the same seed.
- Only training subjects supplied these correctness inputs and monitoring
  rows. Synthetic zero predictions in the monitoring-skipped check are QA
  instrumentation, not development predictions or performance results.

The evidence is in
`results/track1/att_fusion/m4_extra_lr32_v1/cuda_preflight/verification.json`.
The full grid requires this acceptance for its exact source, input and backend.
Before fitting, all **366 tests passed**: 118 original, 52 hybrid, and 196
attention-fusion tests. After the independent prerequisite and incident-verification tests were
completed, all **371 tests passed**: 118 original, 52 hybrid and 201 attention
tests (`attention_tests_delivery.log`). A snapshot protects **4,700 historical files** and
**63 installed distributions**. The living development guide can record new
progress; completed M4 source, configurations and artifacts remain unchanged.

## Execution locations

- Study: `results/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu/`.
- Preservation snapshot: `results/track1/att_fusion/m4_extra_lr32_v1/preservation_before.json`.
- Report: `reports/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu/`.

The runner verifies each seed's full 32-epoch sampled-input sequence twice
before fitting and checks its first eight epochs against accepted M4. Every
actual training batch must then match that canonical sequence. Source and
protocol identities are frozen before the first development update.

## Commands

Run from the repository root with `bp-monitor` active and GPU device access:

```bash
python scripts/verify_track1_att_fusion_m4_extra_cuda.py \
  --output results/track1/att_fusion/m4_extra_lr32_v1/cuda_preflight \
  --device cuda:0
python scripts/run_track1_att_fusion_exploration.py \
  --output results/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu \
  --device cuda:0
```

Use `--resume` only with matching source/input/environment provenance. A
verified completed epoch can be resumed exactly; an interrupted partial epoch
is repeated from its preceding committed boundary. Completed outputs cannot
be overwritten. GPU commands run outside the agent's restricted sandbox; an
ordinary local terminal has direct access to the installed GPU.

## Technical interruptions and recovery

The fifth logical fit (`lr_0p002/temporal_patch_v1/seed1`) stopped at the
pre-update input check for step 49, after committing epoch 1 (46 updates).
The recorded transient digest differed from the canonical reference. Two
read-only CPU replays subsequently matched all first 49 canonical batches,
and the saved actual batch matched replay byte-for-byte, including floating
sign bits, IDs, masks and every saved data-generator state. Rehashing that
saved batch produces the canonical digest. The cause of the transient digest
observation remains unknown; a persistent signal or sampling difference has
not been established.

The original diagnostic and all seven epoch-1 recovery artifacts were retained
under `results/track1/att_fusion/m4_extra_lr32_v1/input_mismatch_diagnostic/`.
`relocation.json` records the byte-preserving move of the diagnostic out of the
fit's three-checkpoint inventory. The unchanged runner resumed at epoch 2,
repeating uncommitted updates 47–48 with all original checks enabled. Those two
discarded updates are additional technical work, separate from the 26,496
planned committed updates and the 24 training-only CUDA acceptance updates.
The four previously completed fits were reused with checksum verification.
A second guard stop occurred in `lr_0p004/matched_global_v1/seed1` before
step 363, after seven committed epochs (322 updates). Again, two CPU replays
matched all canonical inputs and the saved actual batch byte-for-byte; its
recorded transient hash did not recur. Evidence and the seven epoch-7 recovery
artifacts are in the sibling `input_mismatch_diagnostic_step363/` directory.
The unchanged runner resumed at epoch 8, repeating 40 uncommitted updates.
Together the incidents account for **42 discarded successful updates**, beyond
the planned committed budget. Both diagnostic paths are independently audited.
No learning rate, epoch, seed or checkpoint policy was selected in response
to either event.

## Results

All 18 fits completed their fixed 32 epochs on RTX 4090. Scores below are
raw recording-level validation MAEs in mmHg, computed after averaging the three
seeds' five-view predictions. Weighted MAE is `0.6 × SBP MAE + 0.4 × DBP MAE`.
No subject averaging, round correction or blending is included.

| Maximum LR | Architecture | Final SBP MAE | Final DBP MAE | Final weighted MAE | Best-validation ensemble weighted MAE | Selected epochs, seeds 0/1/2 |
|---:|---|---:|---:|---:|---:|---|
| 0.002 | Matched global | 8.1168 | 5.3668 | 7.0168 | 6.7867 | 13, 11, 14 |
| 0.002 | Temporal patch | 8.1098 | 5.3813 | 7.0184 | 6.8448 | 6, 20, 16 |
| 0.004 | Matched global | 8.1442 | 5.3718 | 7.0352 | 6.8204 | 16, 18, 15 |
| 0.004 | Temporal patch | 8.2578 | 5.4409 | 7.1310 | 6.9826 | 13, 19, 23 |
| 0.008 | Matched global | 8.2274 | 5.4440 | 7.1140 | 6.8961 | 17, 20, 18 |
| 0.008 | Temporal patch | 8.2568 | 5.5487 | 7.1736 | 6.9973 | 13, 25, 24 |

The final-epoch results are primary. The best-validation ensembles combine
three independently selected epochs, rather than selecting a common ensemble
epoch. Their validation scores benefit from selection on the same labels and
are secondary development-selection evidence.

### Learning-curve interpretation

The clean training error continues to fall substantially while validation
mostly plateaus near 7 mmHg. At maximum LR 0.002, global training weighted MAE
falls from 5.1036 at epoch 8 to 2.9930 at epoch 32, while validation changes
from 6.9582 to 7.0168. Temporal training falls from 5.1909 to 3.0325, while
validation changes from 7.1454 to 7.0184. The growing generalization gap and
limited benefit from later optimization are consistent with overfitting;
there is no single demonstrated onset epoch across all runs. The last epochs
have largely flat validation curves.

Higher maximum learning rates do not improve the observed final or
validation-selected ensemble scores for either architecture. The 0.002
schedule ranks first descriptively. Temporal tokens show no observed
final-epoch advantage: temporal-minus-global differences are +0.0016, +0.0958
and +0.0595 mmHg at the three rates. Their pointwise 95% subject-bootstrap
intervals are respectively [−0.1435, +0.1507], [−0.0439, +0.2325] and
[−0.0796, +0.1908]. All seven weighted-MAE contrast intervals include zero.
This does not establish equivalence or prove that higher rates are worse.

Original eight-epoch M4 scores were 6.9942 global and 6.9990 temporal. They
remain context, since stretching OneCycle changes the first eight epochs as
well as the duration. This exploration cannot isolate the effect of epoch
count alone. No test-set performance or clinical adequacy is inferred.

### Curves, models and full evidence

Local report directory:
`reports/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu/`.

- `README.md`: all seed metrics, contrasts and resource tables.
- `weighted_learning_curves.png`: clean train/validation weighted MAE.
- `target_learning_curves.png`: separate SBP and DBP evaluation.
- `learning_rates.png`: actual rates at each update.
- `optimization_curves.png`: separate augmented training loss.
- Every figure also has an SVG version.

The [portable aggregate and provenance](../../docs/methods/att_fusion/m4_extra_lr32_v1.results.json)
provides repository-visible numerical results. The local independent acceptance
receipt is `results/track1/att_fusion/m4_extra_lr32_v1/independent_verification/verification.json`.

Each `fits/<lr_tag>/<variant>/seedN/` directory under the study contains
`final.pt`, `best.pt` and `latest.pt`. `history.json` contains all 32 epoch
metrics and 1,472 update records; `predictions.npz` contains the full-precision
train/validation predictions for all epochs. The study's `ensembles/`,
`bootstrap/` and `metrics.json` retain the aggregate analysis.

## Acceptance and resource accounting

Independent verification reloaded **36 final/best weight checkpoints**, giving
**72 exact train/validation prediction replays**. It separately recomputed
all epoch metrics, seed choices, ensembles and seven 10,000-draw subject
bootstrap contrasts. Maximum history-metric discrepancy is zero; maximum
summary discrepancy is 2.84e-14 and bootstrap discrepancy is 1.33e-15, within
the declared 1e-10 tolerance. It verified all input hashes, same-seed initial
states, training-only preprocessing, original float64 targets, all recovery
states, both incident archives and the GPU prerequisite receipt. Verification
fitted no models and did not change any selection.

All **4,700 protected files** and **63 installed package versions** remain
unchanged. All **371 tests pass** (118 original, 52 hybrid, 201 attention).
All four rendered figures were visually inspected. Computational sources and
the protocol were unchanged throughout development fitting and recovery.

The 54 retained fit checkpoints occupy **208.02 MiB**: about 148.08 MiB for
18 rolling states and 29.97 MiB each for final and best weights. The completed
study occupies **254.00 MiB**, including histories, predictions and other
artifacts. Separate QA, incident archives and rendered reports are additional;
there is no archive of every epoch's model weights. Peak CUDA allocation was
191.51 MiB; process-cumulative peak CPU RSS was 1.94 GiB. These are allocator
and process measurements, not total machine occupancy.

Committed training took 498.65 seconds and monitoring 92.70 seconds; recorded
fit attempts totalled 630.50 seconds, including publication and caught
interruptions. The 18 logical fits used 20 attempts. There were 26,496 accepted
updates plus 42 discarded successful updates, or **26,538 actual development
updates**, and a separate 24-update CUDA correctness exercise. Read-only data
replays performed no optimization. The two transient checksum causes remain
unresolved; their preserved batches and RNG states matched all replays, and
accepted training retained every strict check.

Recreate verification and presentation in fresh output directories:

```bash
python scripts/verify_track1_att_fusion_m4_extra.py \
  --study results/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu \
  --output results/track1/att_fusion/m4_extra_lr32_v1/independent_verification \
  --device cuda:0
python scripts/report_track1_att_fusion_m4_extra.py \
  --study results/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu \
  --output reports/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu
```

These exact destinations are now completed and protected from overwrite;
choose new output names when repeating acceptance or rendering.

## Follow-up

The evidence supports keeping maximum LR 0.002 as the leading candidate for
M5 planning and comparing checkpoint policies explicitly. It does not
establish a temporal-token advantage. M5 must freeze a common training
schedule, duration and checkpoint-selection policy for both token designs
and both readouts before any further fitting. No M5 recipe, final refit,
blend or test submission was selected or run by this exploration.
