# Completed matched FusionNet comparison

All three missing original upstream FusionNet fits completed on 23 October 2026. The main comparison now contains nine fusion architectures with the same 32-epoch, maximum-LR-0.002, AdamW, batch-64 recipe and per-seed validation checkpoint selection. The official CNN–BiLSTM remains the declared 15-epoch exception.

The common population, preprocessing, target scaling, augmentation and selection rules are specified in the [protocol amendment](07_matched_fusion_protocol.md). The updated [study report](study_report_matched.md) replaces the mixed-budget main table for current reporting; the original Phase 1–4 artifacts remain unchanged.

## Newly completed fits

| Seed | Epochs completed | Optimizer updates | Selected epoch | Selected validation WMAE | Final validation WMAE |
|---|---:|---:|---:|---:|---:|
| 0 | 32 | 1,472 | 13 | 7.0536 | 7.1850 |
| 1 | 32 | 1,472 | 16 | 7.0704 | 7.1963 |
| 2 | 32 | 1,472 | 22 | 7.0025 | 7.0297 |

The new upstream FusionNet ensemble achieves **6.8711 mmHg** validation WMAE, with SBP MAE **7.8764** and DBP MAE **5.3630**. Its epoch-32 ensemble WMAE is **7.0201**. Selection averages the saved seed predictions, not their errors.

## Main DNN comparison

| Candidate | Method | Validation WMAE (mmHg) |
|---|---|---:|
| N01-01 | Supplied CNN–BiLSTM | 7.2996 |
| N02-02 | Original attention FusionNet (matched 32 epochs) | 6.8711 |
| N03-02 | Global tokens + CLS and global summaries | 6.7867 |
| N04-02 | Temporal tokens + CLS and global summaries | 6.8448 |
| N05-01 | Global tokens + CLS-only | 6.8369 |
| N06-01 | Temporal tokens + CLS-only | 6.8775 |
| N07-01 | A: averaged waveforms | 6.7585 |
| N08-01 | B: mean beat embeddings | 6.7537 |
| N09-01 | C: unordered beat attention | 6.8550 |
| N10-01 | D: timestamped beat attention | 6.8333 |

Mean Beats (N08-01) remains the selected DNN. Updated LightGBM (C09) remains the selected classical model. Searching all eleven blend weights again selects 60% LightGBM + 40% Mean Beats.

| Selected pipeline | Raw WMAE | After subject averaging and round correction |
|---|---:|---:|
| Updated LightGBM | 6.5524 | 6.4389 |
| Mean Beats | 6.7537 | 6.4623 |
| 60% LightGBM + 40% Mean Beats | 6.4675 | 6.3252 |

The revised pool therefore leaves the selected hybrid, postprocessing outcomes and associated uncertainty unchanged. The raw hybrid gain over LightGBM remains small and uncertain. These are development-validation estimates with selection reuse, not independent test results. Historical fixed-final ablations remain supplements with their original interpretations.

## Verification and report materials

- All three fits completed before any saved-checkpoint replay. All six best/final checkpoints replayed on training and validation (12 checks).
- All 14 reconstructed prepared input tensors matched the accepted M2 hashes exactly. No raw MAT rereads or feature re-extraction were required.
- Maximum replay prediction difference: 0.00151062 mmHg, below the pre-existing 0.002 mmHg tolerance. All metric differences were below 0.0002 mmHg. Small differences were recorded as diagnostics; no experiment was stopped.
- Independent analysis verified 45 metric rows, 24 paired contrasts, all eleven blend weights and 10,000 shared whole-subject bootstrap draws.
- Twelve focused tests passed, including unchanged-model forward equivalence, modality masking, checkpoint policy and dynamic reselection. All five PDF figures were rendered and visually checked.

Artifacts:

- Training/checkpoints: `results/track1/report_matched_fusion_v1/20261023_upstream32/`; each `seed0`, `seed1`, `seed2` contains `best.pt`, `final.pt`, `history.json` and epoch predictions.
- Raw comparison: `results/track1/report_matched_fusion_v1/20261023_raw/`.
- Final analysis: `results/track1/report_matched_fusion_v1/20261023_final/`.
- Each run has a sibling `_verification/verification.json` acceptance receipt.
- [Report tables and five figure sets](../../reports/track1/report_matched_fusion_v1/20261023_final/README.md).
- [Portable aggregate results](matched_results.json) and [completion/verification summary](matched_verification.json).

## Reproduction entry points

Use the `bp-monitor` environment and fresh output directories. The training runner supports resuming an interrupted run at a saved epoch boundary; completed runs are immutable.

```bash
python scripts/run_track1_matched_fusion.py --output <fresh-training-directory> --device cuda:0
python scripts/verify_track1_matched_fusion.py --run <training-directory> --output <fresh-training-verification-directory> --device cuda
python scripts/run_track1_matched_comparison.py --help
python scripts/verify_track1_matched_analysis.py --help
python scripts/run_track1_matched_analysis.py --help
python scripts/report_track1_matched_analysis.py --help
```

The three new configurations are `report_matched_training_v1.json`, `report_matched_fusion_v1.json` and `report_matched_fusion_final_v1.json` under `configs/methods`. No additional experiment remains to complete this matched main comparison.
