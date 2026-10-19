# M6 — Completed mean-beat hybrid development comparison

The mean-beat replacement improves the complete pipeline's validation weighted
MAE from **6.5876 to 6.4282 mmHg**, using the same LightGBM predictions and
training-derived postprocessing as the original upstream pipeline. This
completes M6's authorized development comparison. Final application remains
deferred, and all results are development-selection evidence.

| Record | Location |
|---|---|
| Frozen protocol | [06_pipeline_integration.md](06_pipeline_integration.md) |
| Full report, figures, all stages and weights | [Report](../../reports/track1/att_fusion/m6_mean_beat_hybrid_v1/20261016_saved_predictions_v2/README.md) |
| Saved arrays and provenance | [Comparison](../../results/track1/att_fusion/m6_mean_beat_hybrid_v1/20261016_saved_predictions/manifest.json) |
| Independent verification | [Receipt](../../results/track1/att_fusion/m6_mean_beat_hybrid_v1/20261016_verification_v2/verification.json) |
| Acceptance and delivery | [Machine-readable record](../../docs/methods/att_fusion/m6_mean_beat_hybrid_v1.results.json) |

## Pipelines and outcomes

The candidate reuses BS4 B (`mean_beat_embeddings`), seeds 0/1/2 at previously
selected best-validation epochs 11/23/9. Its five context branches remain; the
additional beat branch averages individually encoded joint ECG/PPG beats. This
comparison does not introduce across-beat attention or replace the model with
a beat-only network.

Both pipelines use the exact upstream development LightGBM seed-0 SBP/DBP
pair. Original neural predictions retain their saved float32 ensemble mean;
candidate predictions retain BS4's float64 mean of saved float32 predictions.
The training population is 720 subjects / 2,896 recordings and validation is
the identical frozen 180 subjects / 724 recordings.

The original eleven-weight selection is reproduced, selecting neural weight
0.6. Applying the same procedure to the candidate selects **0.7 neural + 0.3
LightGBM**. Selection subject-averages predictions before scoring and precedes
round correction. Both pipelines reuse the same training-only round offsets
and target medians, without any additional fitting or calibration selection.

| Output | Original weighted MAE | Mean-beat weighted MAE | Candidate − original |
|---|---:|---:|---:|
| Neural ensemble, raw | 6.9553 | 6.7537 | −0.2016 |
| Blend, raw | 6.7702 | 6.6142 | −0.1560 |
| Blend, subject averaged | 6.6051 | 6.4491 | −0.1560 |
| **Blend, round corrected (primary)** | **6.5876** | **6.4282** | **−0.1594** |
| Separate high-BP alternative | 6.6652 | 6.5365 | −0.1287 |

| Primary corrected blend | Original | Mean-beat | Difference [pointwise 95% interval] |
|---|---:|---:|---|
| SBP MAE | 7.5043 | 7.3139 | −0.1904 [−0.3873, −0.0002] |
| DBP MAE | 5.2126 | 5.0997 | −0.1129 [−0.2616, +0.0285] |
| Weighted MAE | 6.5876 | 6.4282 | −0.1594 [−0.3129, −0.0133] |

The primary interval favors the candidate conditional on these fitted models
and selected weights. The 10,000 paired whole-subject bootstrap samples preserve
recording multiplicity and use identical draws across six stage contrasts.
They do not account for training, checkpoint, architecture, learning-rate or
blend-selection uncertainty. Target-specific and other-stage intervals are
secondary and pointwise; they have no multiplicity correction.

| Neural seed | Original corrected blend | Mean-beat corrected blend | Difference |
|---|---:|---:|---:|
| 0 | 6.6248 | 6.4682 | −0.1566 |
| 1 | 6.5554 | 6.4972 | −0.0582 |
| 2 | 6.6155 | 6.5092 | −0.1064 |

All three seed diagnostics favor the candidate. Each seed uses its pipeline's
ensemble-selected weight (0.6 or 0.7), without per-seed tuning. These are not
three independent validation cohorts or a claim that equal seed numbers make
the differently trained architectures paired training experiments.

The candidate used 32-epoch GPU training and best-validation selection; the
original used eight fixed CPU epochs. This supports a practical development
pipeline improvement, not an isolated benefit from beat retention. The same
validation set informed earlier choices and the new blend selection. BS4's
final-primary results and historical pipeline remain unchanged.

## Implementation and verification

New isolated entry points:

- [Runner](../../scripts/run_track1_att_fusion_mean_beat_hybrid.py) and
  [analysis module](../../src/bp_monitor_att_fusion/mean_beat_hybrid.py).
- [Report renderer](../../scripts/report_track1_att_fusion_mean_beat_hybrid.py).
- [Independent verifier](../../scripts/verify_track1_att_fusion_mean_beat_hybrid.py),
  which reconstructs grouping, calibration, selection, postprocessing, metrics
  and bootstraps directly using NumPy, without the runner's scientific helpers.

The original eight stage arrays are reproduced exactly. Independent float64
reductions agree within the frozen 1e-12 absolute/relative tolerance. All 64
ensemble/per-seed prediction arrays, six 10,000-draw bootstrap arrays, full
precision validation CSVs, 64 report metric rows and 32 difference rows verify.
The accepted BS4 checkpoint replay evidence is checked; no new model inference
or training is needed for this saved-prediction comparison.

All **698 tests** pass in `bp-monitor`: 118 original, 52 hybrid and 528
attention-fusion tests, including 29 new M6 tests. Checks cover partition and
target alignment, training-only calibration, selection order and ties, incomplete
rounds, fixed high-BP stretching, per-seed weights, invalid/corrupt artifacts,
frozen configuration and refusal to overwrite existing output.

All **18,907 protected historical files and 63 installed package versions** are
unchanged. Three PNG/SVG figure sets were inspected. A legend overlapped the
first plot's panel title; a layout-only renderer revision generated a fresh
`_v2` report and verification. The original report, renderer and passing receipt
are retained in the [layout review](../../results/track1/att_fusion/m6_mean_beat_hybrid_v1/report_layout_revision/review.json).
Scientific arrays, scores and protocol were unchanged. No new integrity failure
occurred; the prior runtime-integrity causes remain unresolved.

## Reproduction and next boundary

From the repository root, use fresh output paths; existing completed or
incomplete directories cannot be overwritten:

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/run_track1_att_fusion_mean_beat_hybrid.py \
  --output results/track1/att_fusion/m6_mean_beat_hybrid_v1/reproduction
MPLCONFIGDIR=/tmp/bp-monitor-m6-mpl /home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/report_track1_att_fusion_mean_beat_hybrid.py \
  --study results/track1/att_fusion/m6_mean_beat_hybrid_v1/reproduction \
  --output reports/track1/att_fusion/m6_mean_beat_hybrid_v1/reproduction
/home/hshi/anaconda3/envs/bp-monitor/bin/python scripts/verify_track1_att_fusion_mean_beat_hybrid.py \
  --study results/track1/att_fusion/m6_mean_beat_hybrid_v1/reproduction \
  --report reports/track1/att_fusion/m6_mean_beat_hybrid_v1/reproduction \
  --output results/track1/att_fusion/m6_mean_beat_hybrid_v1/reproduction_verification
```

The runner also accepts explicit `--config`, `--upstream-run`, `--beat-study`
and `--beat-report` paths, preserving content checksums. `--verify-only` checks
an existing output and its referenced inputs. The independent acceptance command
additionally requires the historical repository paths recorded in the frozen
configuration to remain available.

No new development models, final refits, competition-test predictions,
submission files or uploads were produced. A later full-data application must
first specify its training durations, ensemble seeds, preprocessing/refit policy
and saved-bundle interface. The selected 0.7 blend weight can then stay frozen;
the development best epochs do not automatically define the final recipe.
