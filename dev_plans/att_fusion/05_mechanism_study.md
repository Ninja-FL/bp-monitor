# M5 — CLS-only readout comparison

| Field | Frozen protocol |
|---|---|
| Study | `m5_cls_readout_v1` |
| Authorization | User advanced to M5 after accepting M4 and explicitly selected final-epoch primary / best-validation secondary |
| Status | Protocol specified before new development fits; execution and results belong in a separate record |
| Predecessor | [Completed extra M4 exploration](04c_lr_and_duration_results.md) |
| Configuration | [cls_readout_v1.yaml](../../configs/methods/att_fusion/cls_readout_v1.yaml) |
| Question | How does removing the direct global-summary path affect prediction within each attention design? |

## Four conditions and fixed budget

Compare matched-global and temporal-patch attention, each with either CLS plus
five original global summaries or CLS-only readout. Reuse the six verified
CLS-plus-global controls from M4 extra at maximum LR 0.002. Train six fresh
CLS-only models: two token designs × seeds 0/1/2. All four conditions use
32 epochs, 64-record batches, 46 updates per epoch and 1,472 updates per fit.
The new development budget is **8,832 optimizer updates**. The six reused
controls contribute predictions, not new optimization. A separate training-only
CUDA acceptance exercise uses six two-epoch/four-update correctness fits,
24 updates total. No performance-driven retries, additional rates or seeds.

The frozen 720 subjects / 2,896 training recordings and 180 subjects / 724
validation recordings remain unchanged. Reuse accepted M2 preparation, input
order, target centering/scale 12, availability masks, augmentation and five-view
inference. Retain every recording. All encoders, attention and the head of
each new model are jointly trained from fresh initialization. No validation
labels fit weights or preprocessing; labels select only the declared secondary
checkpoint and support reporting. No test prediction, cross-validation,
blending, postprocessing or final refit enters M5.

LR 0.002 was chosen after inspecting M4 extra on this same validation split.
All M5 results are **exploratory development-selection evidence**, including
the fixed-epoch comparison; they are not independent confirmation.

## Exact architectural intervention

Keep the two frozen attention designs and all five input streams. Both paired
waveform branches continue through their CNN and 96→64 local projection.
Matched-global averages their position-encoded tokens before attention;
temporal-patch retains all 30 positions. The two attention layers, stream
identities, positions, learned missing tokens and key-padding policy remain
unchanged. The other three branches still provide global attention tokens.

| Component | CLS plus globals (reused control) | CLS-only (new) |
|---|---|---|
| Regression input | Updated CLS64 + five original global64 summaries: 384 values | Updated CLS64: 64 values |
| Head | Dropout(0.2), Linear(384,96), GELU, Dropout(0.2), Linear(96,2) | Same sequence, with Linear(64,96) first |
| Paired ECG / R-PPG global projections | Two mean/max Linear(192,64) projections | Removed; they exclusively feed the deleted bypass |
| Paired local projections | Retained | Retained |
| TAB, PPG morphology and ACC summaries | Supply attention and bypass | Retained to supply attention |
| Active trainable parameters | 417,218 each | 361,794 each |

The reduction is 24,704 parameters from the two paired global projections
and 30,720 from the narrower head: **55,424 parameters (13.284%)** total.
Do not retain unused parameters or dummy computation to suggest equal capacity.
This tests the practical readout designs with their resulting capacity change;
accuracy alone cannot isolate an attention mechanism or physiological timing
mechanism. A confidence interval crossing zero does not establish equivalence
or CLS sufficiency; no noninferiority margin is introduced.

## Initialization and training

Construct the frozen M3 model on CPU using the declared model seed first.
Preserve every shared encoder, embedding, attention parameter, buffer and final
96→2 layer exactly. Remove the two paired bypass projections and replace only
the first head layer. Initialize its weights and bias independently and
uniformly on `[-1/sqrt(64), +1/sqrt(64)]`, using a private CPU generator seeded
with `30000 + model_seed`. Preserve the global CPU random state while creating
this replacement layer; do not consume GPU randomness. Both CLS-only token
designs must have identical same-seed initialization. Shared initialization
must match a fresh frozen control and that control's recorded initial hash.
No trained M4 encoder or head weights initialize a new model.

Use the same AdamW mathematics, weight decay 0.05, betas (0.9,0.999), epsilon
1e-8, gradient norm clipping at 1, weighted absolute loss, batch policy and
float32 deterministic CUDA backend as M4 extra. OneCycle uses 1,472 steps,
maximum LR 0.002, cosine annealing, pct_start 0.15, div_factor 25,
final_div_factor 10000 and its existing momentum schedule. Starting LR is
0.00008 and minimum LR is 0.000000008. Train every fit for all 32 epochs.

Reuse each seed's checksum-bound 32-epoch canonical sampled-input sequence
from M4 extra and verify a fresh data-only replay before new fitting. Every
actual training batch must match before its update. Removing bypass dropout
calls naturally changes model-dropout draws; do not claim identical network
dropout masks across readouts. View/noise/modality-dropout sampling remains
identical via the separate data generator.

## Monitoring, selection and recovery

After every epoch, evaluate all training and validation recordings using the
same deterministic five fixed views, with augmentation/dropout disabled.
Verify that evaluation changes no model state, training mode or random state.
Save original-target SBP/DBP/weighted MAE and full-precision predictions for
every epoch. Preserve online augmented loss separately from clean evaluation.

**Primary:** epoch 32, for every seed and all four conditions.
**Secondary:** each seed's earliest best validation weighted MAE; require an
improvement greater than 1e-9, otherwise keep the incumbent. The secondary
ensemble averages individually selected checkpoints, potentially at different
epochs. It is not a newly selected common ensemble epoch. There is no early
stopping or feedback into training. Reused control choices stay unchanged.

Keep `final.pt`, `best.pt` and one rolling `latest.pt` per new fit. Retain
epoch metrics/predictions but not every epoch's model weights. Recovery states
include optimizer, scheduler, CPU/CUDA/Python/NumPy/data RNGs, committed epoch
history/predictions and best weights. Resume only a checksum-verified epoch
boundary with identical provenance; repeat interrupted partial epochs.
Require exact GPU recovery and monitoring-invariance acceptance before full
fits. Completed artifacts cannot be overwritten. A sampled-input mismatch
must preserve the actual batch and RNG state and stop before its update.
Technical incidents, diagnoses and discarded work must be reported separately;
never relax a guard or silently retry based on model performance.

## Comparisons and uncertainty

Average each condition's three predictions in float64 before computing errors.
Use original float64 targets. Report every seed, all epoch curves, final and
secondary ensembles, parameter counts, measured resources and storage.
For both checkpoint policies compute these five signed contrasts:

| Name | Difference | Meaning of negative value |
|---|---|---|
| Global readout effect | CLS-only global − bypass global | Favors CLS-only for global tokens |
| Temporal readout effect | CLS-only temporal − bypass temporal | Favors CLS-only for temporal tokens |
| Token effect with bypass | Temporal bypass − global bypass | Favors temporal with bypass |
| Token effect with CLS-only | Temporal CLS-only − global CLS-only | Favors temporal with CLS-only |
| Interaction | Temporal readout effect − global readout effect | Removing the bypass is more favorable with temporal tokens |

Report the corresponding three paired-seed differences as well. Use 10,000
common subject-bootstrap draws with NumPy default_rng(20261012), sorted 180
validation subjects, and replacement; retain all recordings and sampled
subject multiplicities. Reuse the same draws across conditions, policies and
targets. Construct interaction error differences within each draw, rather
than subtracting confidence-interval endpoints. Report pointwise linear
2.5/97.5-percentile intervals for SBP, DBP and weighted MAE.

The five primary intervals and five secondary intervals are exploratory and
unadjusted for multiple comparisons. They condition on fitted models and do
not include seed uncertainty or hyperparameter/epoch-selection uncertainty.
Do not reselect checkpoints within bootstrap draws. The secondary bootstrap
does not remove validation-selection optimism. No M4 advancement gate,
equivalence claim or automatic model promotion applies. Keep numerical outcomes
and uncertainty, including negative or inconclusive results.

## Isolation, control reuse and acceptance

Before implementation, snapshot **5,076 historical files** and **63 installed
distributions**, including the completed M4 extra delivery. Exclude only the
living development README from protected history so it can record progress.
Use new readout modules, scripts, configuration, results and reports in
`m5_cls_readout_v1` namespaces. Keep all old scientific implementations and
frozen protocols intact; share the unchanged `bp-monitor` environment.

Pin the reused M4 study manifest, its independent verification receipt and
the six LR-0.002 fit manifests. Verify source, environment/backend, inputs,
preprocessing, exact split/targets, schedule, seeds, checkpoint policies,
canonical batches and saved prediction identities before reuse. Preserve
control files in their original locations; persist explicit references and
copied prediction evidence in the new study. New output must not alias them.

Acceptance requires model/token/mask/initialization and active-gradient tests,
all original/hybrid/attention regression tests, training-only GPU acceptance,
six complete new fits, every declared comparison, independent saved-model
replays for both readouts and both checkpoint policies, independent metrics
and subject-bootstrap verification, exact preservation, inspected learning
curves and a provenance-backed report. Independent verification must not fit
models or preprocessing. Report readout effects with capacity and selection
limitations; a positive scientific outcome is not required for completion.

M6 integration, blending, full-data refit and test predictions remain separately
scoped follow-up work. No further architecture or optimization search is
authorized by this protocol.
