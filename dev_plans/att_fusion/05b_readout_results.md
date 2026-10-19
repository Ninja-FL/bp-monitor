# M5 — CLS-only readout execution and results

| Field | Value |
|---|---|
| Study | `m5_cls_readout_v1` |
| Status | Complete: six new GPU fits, six verified reused controls and independent acceptance |
| Governing protocol | [Frozen M5 protocol](05_mechanism_study.md) |
| Configuration | [cls_readout_v1.yaml](../../configs/methods/att_fusion/cls_readout_v1.yaml) |
| Controls | Six LR-0.002, 32-epoch models from [M4 extra](04c_lr_and_duration_results.md), unchanged |
| Primary / secondary | Final epoch 32 / earliest best-validation checkpoint per seed |
| Environment | Existing `bp-monitor`; RTX 4090; deterministic float32 CUDA |

## Implementation and execution

New `readout_models.py`, `readout_engine.py`, `readout_study.py` and
`readout_analysis.py` implement the separate study. Accepted M2 inputs and
M3/M4 implementations remain unchanged. Both token designs retain all five
input streams and two attention layers. The new head receives updated CLS64
alone, instead of CLS64 plus five original global64 summaries. The two paired
waveform projections used exclusively by the removed direct path are deleted.
Active parameters fall from **417,218 to 361,794**, a reduction of **55,424
(13.28%)**. The comparison therefore includes a capacity change.

All six new models were trained from fresh initialization, jointly updating
encoders, attention and head. Shared weights and buffers exactly match a fresh
same-seed control and the control's recorded initialization. Only the narrower
first head layer uses the separately specified private initialization. No
trained control weights initialize a new fit. Removing direct-path dropout
changes model-dropout draws; the full sampled-input sequence remains matched.

Before fitting, a fresh replay of each seed's 1,472 sampled batches matched
the accepted M4 sequence. Every actual training batch passed its pre-update
check. Six fits completed all 32 epochs at maximum LR 0.002, seeds 0/1/2,
with **8,832 new development updates**, **six attempts**, **zero interruptions**
and **zero discarded updates**. The six controls were reused without fitting.
The frozen 720/180 subject split, all 2,896/724 recordings, training-only
preprocessing and original float64 targets remain intact.

Clean five-view train/validation predictions and metrics are saved for every
epoch. Augmented optimization loss is recorded separately. Each new fit retains
only `final.pt`, `best.pt` and rolling `latest.pt`; the last includes full
optimizer, scheduler and RNG recovery state. Checkpoint selection does not
change training duration or feed validation labels into optimization.

## Results

All scores are raw recording-level validation MAEs in mmHg. Ensemble scores
average three seeds' five-view predictions before calculating errors.
Weighted MAE is `0.6 × SBP MAE + 0.4 × DBP MAE`. No blending or postprocessing
is included.

| Tokens | Readout | Final SBP MAE | Final DBP MAE | Final weighted MAE | Secondary best-validation weighted MAE | Selected epochs, seeds 0/1/2 |
|---|---|---:|---:|---:|---:|---|
| Global | CLS plus globals | 8.1168 | 5.3668 | 7.0168 | 6.7867 | 13, 11, 14 |
| Global | CLS-only | 7.9444 | 5.5992 | 7.0064 | 6.8369 | 24, 13, 27 |
| Temporal | CLS plus globals | 8.1098 | 5.3813 | 7.0184 | 6.8448 | 6, 20, 16 |
| Temporal | CLS-only | 8.2726 | 5.4874 | 7.1585 | 6.8775 | 8, 13, 14 |

The final-epoch comparison is primary, as explicitly selected by the user.
The secondary ensemble combines each seed's individually selected epoch;
it does not select a common ensemble epoch. Secondary scores benefit from
selection on the same validation labels.

### Paired weighted-MAE comparisons

Differences below include pointwise 95% intervals from 10,000 common
whole-subject bootstrap draws, with each sampled subject's recording
multiplicity retained. A negative readout effect favors CLS-only; a negative
token effect favors temporal tokens.

| Contrast | Primary final difference [95% interval] | Secondary best-validation difference [95% interval] |
|---|---|---|
| CLS-only minus CLS-plus-globals, global tokens | −0.0104 [−0.1860, +0.1654] | +0.0502 [−0.1695, +0.2657] |
| CLS-only minus CLS-plus-globals, temporal tokens | +0.1401 [−0.0558, +0.3354] | +0.0327 [−0.1707, +0.2345] |
| Temporal minus global, CLS-plus-globals | +0.0016 [−0.1435, +0.1507] | +0.0581 [−0.1020, +0.2207] |
| Temporal minus global, CLS-only | +0.1521 [−0.0118, +0.3186] | +0.0406 [−0.1588, +0.2409] |
| Interaction: temporal readout effect minus global readout effect | +0.1506 [−0.0752, +0.3761] | −0.0175 [−0.2804, +0.2502] |

The global-token CLS-only ensemble has almost the same final weighted error,
but its SBP and DBP changes oppose each other: **SBP −0.1724**, **DBP +0.2325**.
The DBP interval is **[+0.0790, +0.3953]**. The tiny weighted difference should
not be described as improvement on both targets or as equivalence.

For temporal tokens, removing the direct summaries increases final weighted
error in every paired seed: **+0.1849, +0.2470, +0.1925** mmHg. The ensemble
difference is +0.1401, with an interval including zero. Under CLS-only, temporal
tokens also have higher SBP error than global tokens, +0.3281
[+0.1038, +0.5551]; the SBP interaction is +0.3352 [+0.0398, +0.6281].
These target-specific intervals are exploratory and unadjusted for multiple
comparisons. The full report retains all targets, seed differences and policies.

All ten **weighted-MAE** intervals include zero. This does not establish
equivalence, CLS sufficiency or noninferiority. The intervals condition on
the fitted models; they exclude training-seed and selection uncertainty.
Maximum LR 0.002 was chosen after M4 inspection on these same validation
subjects. Both primary and secondary results remain **development-selection
evidence**, with no physiological-mechanism or independent-confirmation claim.

### Learning curves and interpretation

CLS-only does not remove the late training/validation gap. For global tokens,
clean ensemble training weighted MAE falls from **5.2991 at epoch 8 to 3.0423
at epoch 32**, while validation changes from **7.1025 to 7.0064**. For temporal
tokens, training falls from **5.4029 to 2.9823**, while validation remains
approximately **7.1583 to 7.1585**. This is consistent with continued fitting
of training data without corresponding validation gains; there is no single
demonstrated onset epoch of overfitting across seeds.

This study gives no clear weighted-error advantage to removing the direct
summaries or to retaining temporal tokens under CLS-only. Keep the existing
matched-global CLS-plus-globals comparator. No model or checkpoint recipe is
automatically promoted. The smaller CLS-only design may be relevant to a later
explicit size/accuracy tradeoff, but this experiment establishes no acceptable
performance margin for such a choice. M6 needs a separately recorded recipe
and integration/refit scope before execution.

## Verification and preservation

Training-only CUDA acceptance completed six short correctness fits and 24
updates, separate from development training. It verified exact epoch-boundary
recovery, monitoring invariance, shared initialization, final/best replay and
three-checkpoint retention for both token designs. Monitoring-skipped QA uses
synthetic zero predictions; those QA scores are not development results.
See the [portable CUDA acceptance](../../docs/methods/att_fusion/m5_cuda_acceptance.json).

Independent verification fitted no models or preprocessing. It reloaded
**24 weight checkpoints** across both readouts and both policies, producing
**48 exact train/validation prediction replays**. All 12 histories' epoch
metrics, best selections, ensembles, paired-seed contrasts and ten bootstrap
arrays were separately recomputed. Maximum history discrepancy was zero,
summary discrepancy **3.38e-14**, and bootstrap-array discrepancy **2.78e-15**,
within the declared 1e-10 tolerance. It also verified control copies/references,
initializations, full schedules, recovery states, targets, partitions and CUDA
prerequisites.

All **433 tests pass**: 118 original, 52 hybrid and 263 attention-fusion tests.
All **5,076 protected historical files** and **63 installed package versions**
remain unchanged. Only the living development guide is updated in historical
documentation; scientific implementations, protocols, configurations and
completed experiments are preserved. All six result figures were visually
inspected for readable labels, legends and clipping.

## Resources and artifact locations

New fits used **159.00 seconds of committed training**, **29.27 seconds of
monitoring**, and **200.69 seconds across recorded fit attempts**. The last
includes fit overhead; it excludes preparation, canonical replay and separate
acceptance work. Peak allocated CUDA memory was **126.79 MiB** for global
and **189.54 MiB** for temporal CLS-only models. Control timings in the report
are historical measurements, not simultaneous performance benchmarks.

The completed study occupies **92.67 MiB**. Its **18 new checkpoints** occupy
**61.68 MiB**. Original control checkpoints are referenced without duplication;
copied control histories/predictions/references occupy **9.70 MiB**. Correctness
test and independent-verification artifacts occupy separate directories.

- Study: `results/track1/att_fusion/m5_cls_readout_v1/20261016_gpu/`.
- New weights/histories: `fits/<variant>/seedN/` within the study.
- Control references/predictions: `controls/<variant>/seedN/` within the study.
- Report: `reports/track1/att_fusion/m5_cls_readout_v1/20261016_gpu/README.md`.
- Curves: `weighted_learning_curves.png`, `target_learning_curves.png`,
  `readout_effects.png`, `contrasts.png`, `learning_rates.png` and
  `optimization_curves.png`; each also has an SVG version.
- Independent receipt: `results/track1/att_fusion/m5_cls_readout_v1/independent_verification/verification.json`.
- [Portable results and provenance](../../docs/methods/att_fusion/m5_cls_readout_v1.results.json).

## Reproduction commands

Run in the unchanged `bp-monitor` environment with GPU access. Use fresh output
directories; completed artifacts cannot be overwritten.

```bash
python scripts/verify_track1_att_fusion_m5_cuda.py \
  --output results/track1/att_fusion/m5_cls_readout_v1/cuda_preflight \
  --device cuda:0
python scripts/run_track1_att_fusion_readout.py \
  --output results/track1/att_fusion/m5_cls_readout_v1/20261016_gpu \
  --device cuda:0
python scripts/verify_track1_att_fusion_m5.py \
  --study results/track1/att_fusion/m5_cls_readout_v1/20261016_gpu \
  --output results/track1/att_fusion/m5_cls_readout_v1/independent_verification \
  --device cuda:0
MPLCONFIGDIR=/tmp/bp-monitor-m5-mpl python scripts/report_track1_att_fusion_m5.py \
  --study results/track1/att_fusion/m5_cls_readout_v1/20261016_gpu \
  --output reports/track1/att_fusion/m5_cls_readout_v1/20261016_gpu
```

The runner's `--resume` requires matching provenance and checksum-verified
epoch boundaries or completed fits. A fresh prerequisite location can be
supplied through `--acceptance`; data, cache, preparation, split, configuration
and control locations have explicit CLI options. GPU execution in the agent
requires access outside its restricted sandbox. No test predictions, final
refit, blending or uploads were performed for M5.
