# Phase 1 experiment inventory

Inventory date: **2026-10-22**. Source commit: `ce0ac327ded23b206b3c2715f12fc68fadd9cf80`;
updated upstream commit: `7b19de2d7416fbb5b92e6c7b49d3d4821b264049`.
The original local reproduction vendors upstream `f6b0c58c47bd7a958dab013472b2908128d65020`.

This is an evidence inventory, not the completed new benchmark. Historical
scores below retain their original seed counts, checkpoint policies and
ensemble arithmetic. Recompute new main-table ensembles under the
[protocol](01_protocol.md) after completing the required seeds and adaptations.

## Evidence and readiness

| Evidence label | Meaning |
|---|---|
| Local model, replay accepted | Saved development model and historical independent replay evidence exist; current file identity checked |
| Imported predictions, verified | Saved prediction arithmetic/alignment verified; local end-to-end training not reproduced |
| Upstream log only | Rounded scores available; fitted models and full-precision candidate predictions absent |
| Ready to reuse | Existing three-seed condition can be consolidated; no new training required unless verification discovers a mismatch |
| Additional work | Required main-protocol fits, adaptation or exports still missing |

The [machine inventory](inventory.json) gives exact configuration, checkpoint,
per-seed array/key/index, metric and acceptance locations. The
[artifact audit](artifact_audit.json) records file sizes and SHA-256 identities:
**602 existing unique files checked**, **9 expected absent files**,
zero unexpected missing files and zero hash mismatches. No model was loaded or
run. This does not claim a new full model replay or complete raw-data verification.

## Classical methods

All nine learned configurations are upstream LightGBM recipes. Main ensembles
will use seeds 0/1/2 and fixed 500-iteration BP regressors; the auxiliary age
model uses 400 iterations. None has a complete verified new three-seed result yet.

| ID | Configuration | Existing evidence | Required work |
|---|---|---|---|
| C00 | Training-target median reference | Upstream rounded log, WMAE 10.773 | Compute exact training medians and predictions; deterministic reference |
| C01 | Metadata | Log only, WMAE 7.395 | Fit/save seeds 0/1/2 |
| C02 | Signals + round | Log only, WMAE 8.323 | Fit/save seeds 0/1/2 |
| C03 | Metadata + PPG | Log only, WMAE 6.864 | Fit/save seeds 0/1/2 |
| C04 | Metadata + ECG | Log only, WMAE 7.211 | Fit/save seeds 0/1/2 |
| C05 | Metadata + accelerometry | Log only, WMAE 7.472 | Fit/save seeds 0/1/2 |
| C06 | Metadata + PPG + ECG | Log only, WMAE 6.745 | Fit/save seeds 0/1/2 |
| C07 | All original features | Local seed 0 model/replay, WMAE 6.813749; upstream three-seed log 6.820 | Verify seed-0 reuse; fit seeds 1/2 |
| C08 | C07 + ECG shape | Log only, WMAE 6.697 | Keyed ECG-shape additions; fit/save seeds 0/1/2 |
| C09 | Updated full model, including chaining | Imported five-seed raw WMAE 6.561042; no saved updated estimators | Training-only age/nested chaining adaptation; fit/save seeds 0/1/2 |

Metadata includes medication and round inputs; signals-only retains round.
Except the local C07 and imported C09 scores, the figures are rounded author logs, not
new locally verified three-seed results. These logs must not be mixed into the
main table as if they had equivalent saved-model evidence.

Original C07 models, feature schema, development predictions and preprocessing:
`results/track1/hybrid_upstream/20261012_holdout_v1/development/`.
Configuration: [holdout_v1.yaml](../../configs/methods/hybrid_upstream/holdout_v1.yaml).
Acceptance and metrics: [original reproduction record](../../docs/methods/hybrid_upstream_holdout_v1.results.json).

The frozen updated source and logs are under
`/home/hshi/Documents/MyRepos/Hybrid-model-BP/best_submission_LB0.10650_20261016/`.
Its `02_train_gbm.py` defines the nine configurations. `results/main_pipeline_20261016_02.log`
contains the ablation logs; `preds/gbm_val.npy` is the five-seed updated aggregate.

### Feature and fitting gaps

- Original and updated tables contain the same 4,021 ordered recording IDs.
  Their 172 shared columns have matching targets/metadata/missingness, but some
  shared numeric features differ by up to `3.48713e-08`. Retain original shared
  values and join the ten updated ECG-shape columns by ID; pin both sources.
- Original C07 seed 0 is reusable only with its original feature values and
  training identity. Original full-data models are not extra development seeds.
- Updated vascular-age fitting used all 1,000 subjects. Its arrays therefore
  fail the new training-only policy, even though age fitting used no BP labels.
- Updated boosters, age models, per-seed updated predictions and ablation
  prediction arrays are absent. Missing `06_feature_ideas.py`/`07_blend_ideas.py`
  and their CSVs concern optional historical explorations, not the required nine.
  The updated archive's `cache/templates.npz` is also absent; it is not needed
  for the agreed tree refit or reuse of the local accepted DNN artifacts.
- Conditional Phase 2 budget: 26 main configuration-seed jobs, comprising 64 BP
  fits plus 78 auxiliary age fits (142 total); the median reference is separate.

## DNN methods and condition candidates

All scores below are historical raw WMAE in mmHg. `Selected` means the saved
per-seed best-validation checkpoint ensemble; a dash means no selected-epoch
claim exists. Fixed rows are eligible candidates, not excluded controls.

| Candidate | Architecture / condition | Seeds present | Fixed-final WMAE | Selected WMAE | Readiness |
|---|---|---|---:|---:|---|
| N01-01 | Supplied CNN–BiLSTM; 15 epochs, LR 0.001 | 42 | 7.522784 | 7.439855 | Add seeds 43/44; later final-prediction export |
| N02-01 | Original upstream four-branch FusionNet; 8 epochs, LR 0.002 | 0/1/2 | 6.955315 | — | Ready to reuse |
| N03-01 | Global tokens + CLS and global summaries; 8 epochs, LR 0.002 | 0/1/2 | 6.994171 | — | Ready to reuse |
| N03-02 | Global tokens + CLS and global summaries; 32 epochs, LR 0.002 | 0/1/2 | 7.016790 | 6.786697 | Ready to reuse |
| N03-03 | Global tokens + CLS and global summaries; 32 epochs, LR 0.004 | 0/1/2 | 7.035236 | 6.820394 | Ready to reuse |
| N03-04 | Global tokens + CLS and global summaries; 32 epochs, LR 0.008 | 0/1/2 | 7.114027 | 6.896150 | Ready to reuse |
| N04-01 | Temporal tokens + CLS and global summaries; 8 epochs, LR 0.002 | 0/1/2 | 6.999014 | — | Ready to reuse |
| N04-02 | Temporal tokens + CLS and global summaries; 32 epochs, LR 0.002 | 0/1/2 | 7.018371 | 6.844834 | Ready to reuse |
| N04-03 | Temporal tokens + CLS and global summaries; 32 epochs, LR 0.004 | 0/1/2 | 7.131049 | 6.982635 | Ready to reuse |
| N04-04 | Temporal tokens + CLS and global summaries; 32 epochs, LR 0.008 | 0/1/2 | 7.173564 | 6.997318 | Ready to reuse |
| N05-01 | Global tokens + CLS-only; 32 epochs, LR 0.002 | 0/1/2 | 7.006362 | 6.836908 | Ready to reuse |
| N06-01 | Temporal tokens + CLS-only; 32 epochs, LR 0.002 | 0/1/2 | 7.158497 | 6.877513 | Ready to reuse |
| N07-01 | A: averaged waveforms; 32 epochs, LR 0.002 | 0/1/2 | 6.953223 | 6.758506 | Ready to reuse |
| N08-01 | B: mean beat embeddings; 32 epochs, LR 0.002 | 0/1/2 | 7.046500 | 6.753747 | Ready to reuse |
| N09-01 | C: unordered beat attention; 32 epochs, LR 0.002 | 0/1/2 | 7.063533 | 6.855007 | Ready to reuse |
| N10-01 | D: timestamped beat attention; 32 epochs, LR 0.002 | 0/1/2 | 7.025192 | 6.833254 | Ready to reuse |

The ten architecture IDs N01–N10 map to the protocol table. There are sixteen
condition candidates, fifteen already available as three-seed ensembles, and
46 unique accepted development fits. M5 bypass controls reuse M4-extra fits.
Counts exclude smoke/QA fits, aborted attempts, full-data refits and duplicate
references. The inventory preserves all conditions and both checkpoint policies.

| Study | Tracked evidence | Local run root |
|---|---|---|
| N01 CNN–BiLSTM | [Report and acceptance](../../docs/results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42/report.md) | `results/track1/cnn_bilstm/20261006_114047_904409_holdout_seed42` |
| N02 upstream FusionNet | [Original reproduction](../../docs/methods/hybrid_upstream_holdout_v1.results.json) | `results/track1/hybrid_upstream/20261012_holdout_v1` |
| N03/N04, eight epochs | [M4 evidence](../../docs/methods/att_fusion/m4_development_comparison.json) | `results/track1/att_fusion/temporal_patch_v1/m4_20261015_gpu_recovered` |
| N03/N04, 32 epochs and LR grid | [M4-extra evidence](../../docs/methods/att_fusion/m4_extra_lr32_v1.results.json) | `results/track1/att_fusion/m4_extra_lr32_v1/20261015_gpu` |
| N05/N06 CLS-only | [M5 evidence](../../docs/methods/att_fusion/m5_cls_readout_v1.results.json) | `results/track1/att_fusion/m5_cls_readout_v1/20261016_gpu` |
| N07–N10 beat variants | [BS4 acceptance](../../docs/methods/att_fusion/bs4_development_acceptance.json) | `results/track1/att_fusion/beat_sequence_v1/bs4_20261016_gpu_v1` |

### Neural reuse prerequisites

- CNN seed 42 has `best.pt`, `last.pt`, selected validation predictions and
  final metrics. Final per-record predictions were not saved; replay is a later
  export task. Extra seeds 43/44 require split/training-seed decoupling in both
  runner and verifier. The old `--seed` flag would change the subjects.
- The CNN uses strict improvement for checkpoint selection; the 32-epoch
  engines require improvement greater than `1e-9`. Preserve these historical
  choices rather than reselecting all checkpoints with one new tolerance.
- Original FusionNet ensemble accumulation was float32. The new report requires
  float64 means of per-seed arrays, so historical aggregate scores are references
  and must not simply be copied into the new main table.
- Mean Beats selected-checkpoint WMAE 6.753747 is secondary in the original BS4
  study; its fixed-final primary WMAE is 7.046500. The new selection table does
  not reverse the original inconclusive matched-ablation findings.
- The imported newer FusionNet result (6.882435) is the same architecture with
  different run/centering provenance; use the local training-only reproduction.
- The supplied baseline uses different inputs and capacity from FusionNet.
  Equal seed counts do not make this an architecture-only comparison.

## Historical hybrids and postprocessing

These complete earlier experiments remain useful references. None is the new
raw-selected three-seed hybrid. All scores here are **subject-averaged plus
round-corrected** WMAE, not raw single-record scores.

| Historical experiment | Neural weight | Corrected WMAE | Why recomputation is required |
|---|---:|---:|---|
| Original GBM + local FusionNet | 0.6 | 6.587607 | One tree seed; alpha selected after averaging |
| Original GBM + Mean Beats, M6 | 0.7 | 6.428224 | One tree seed; alpha selected after averaging |
| Original GBM + Mean Beats, Oct19 rescore | 0.8 | 6.427805 | One tree seed; alpha selected after correction |
| Updated GBM + imported FusionNet | 0.3 | 6.416060 | Five-seed transductive tree; imported neural centering; processed selection |
| Updated GBM + Mean Beats | 0.5 | 6.326444 | Five-seed transductive tree; alpha selected after correction |

Evidence: [original reproduction](../../docs/methods/hybrid_upstream_holdout_v1.results.json),
[M6 accepted integration](../../docs/methods/att_fusion/m6_mean_beat_hybrid_v1.results.json),
[October 19 accepted comparison](../../docs/methods/att_fusion/updated_gbm_mean_beats_v1.results.json).
The machine inventory binds their input/prediction files, settings and independent
verifiers. Model and blend selection remain pending until the new candidate set
is complete. Subject-averaged/corrected scores cannot enter the raw ranking.

## Excluded or optional evidence

- All-900 final refits and test-submission bundles are deployment provenance,
  not development-validation evidence. The verified Mean Beats final v2 bundle
  and blocked final v1 record remain untouched.
- Older README cross-validation numbers, missing feature-idea experiments,
  PCA/residual claims and upstream log-only neural concat/tab-only variants do
  not populate the main fixed-split table.
- Earlier local Ridge/SVR/core-feature experiments are outside the agreed
  upstream-classical scope; they remain available as background.
- High-BP stretches and public-leaderboard scores are separate exploratory
  evidence. No local competition-test labels or independent test MAE exist.
- Independent test/nested evaluation and extra architecture ablations are
  optional extensions, not missing prerequisites for Phase 1.

Continue with the [ordered remaining-experiment checklist](03_remaining_experiments.md).
