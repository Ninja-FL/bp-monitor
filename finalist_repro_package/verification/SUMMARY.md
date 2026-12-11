# Verification summary

The delivered checkpoints reproduce the approved submission directly from raw test MAT recordings. **All five generated CSVs are byte-identical to their approved references on the original CUDA backend.** The root `final_submission.csv` is the unchanged approved stretch-1.7 file, not a fresh-fit replacement.

## Standalone installation and inference

A new Python 3.13.15 virtual environment was installed from `requirements.txt`; `pip check` reported no broken requirements. Tests ran in a relocated copy under `/tmp`, with no development-repository imports. The final clean-environment inference copy had **all reference CSVs and its root final submission removed**, and was supplied only the official test MAT files and optional sample-submission ID order. There was no training-data directory in its input tree.

Both CPU and CUDA execution completed from fresh preprocessing caches. Each produced all 401 recordings, including 22 with unavailable beat inputs, in the official order with finite SBP/DBP values and six decimals. The reference CSVs were made available only to the separate verification command.

| Method | CUDA maximum difference (mmHg) | CPU maximum difference (mmHg) | CPU original tolerance |
|---|---:|---:|---|
| LightGBM | 0 | 0 | Pass |
| Mean Beats FusionNet | 0 | 0.000188 | 59 / 802 values exceed |
| 50/50 hybrid | 0 | 0.000094 | Pass |
| Hybrid + stretch 1.3 | 0 | 0.000094 | Pass |
| Hybrid + stretch 1.7 | 0 | 0.000121 | Pass |

The original tolerance is `atol=1e-5, rtol=1e-6`. CPU FusionNet does not strictly meet that tolerance; this is disclosed rather than hidden by rounding or a prediction lookup. All CPU discrepancies are below 0.0002 mmHg. The verification CLI separately allows reported native roundoff up to 0.0005 mmHg unless `--require-tolerance` is supplied. Structural errors and larger numerical discrepancies fail.

Clean-environment wall times, including raw preprocessing, were approximately **55.3 s CPU** and **45.2 s CUDA** on this workstation. These are package reproduction times, not the mobile app's inference benchmarks. CUDA used the RTX 4090 and PyTorch 2.11.0+cu128. No model fitting occurred during inference.

Evidence: `clean_cuda_predictions_verification.json`, `clean_cpu_predictions_verification.json`, and their `inference_run` records.

## Recording independence and numerical preprocessing

CPU and CUDA checks passed for reversed full-cohort ordering; individual records; batch sizes 1 and 128; and representative full, partial and unavailable beat pools. All five postprocessing transformations are exactly elementwise. Fresh singleton extraction matched the corresponding batched features, templates and beat pools exactly. Small native batching differences remained within the original tolerance. Evidence: `independence_cpu.json`, `independence_cuda.json`.

Fresh raw test preprocessing exactly matches the historical shared features, float16 templates, raw beat arrays and all prepared neural inputs. Eight added ECG-shape fields have tiny scalar differences (maximum approximately 2.53e-7), with unchanged missingness; these do not change the frozen classical predictions. Evidence: `raw_test_parity.json`, `neural_preparation_parity.json`, `raw_edge_checks.json`.

## Complete fresh training exercise

The standalone `train.py` completed on all **900 labelled subjects / 3,620 recordings** in a separate output directory in **509.3 s**, using no test recordings. It executed all **96 LightGBM fits** and three neural fits of **11 epochs / 627 updates each**, retaining the original 32-epoch scheduler. Its generated model directory was successfully loaded by the same `inference.py --model-dir ...` interface and produced all five valid 401-row CSVs.

The fresh full-training inputs matched the original shared features, metadata, labels, ordering, three template arrays, **260,404 beats**, and all fitted neural normalization statistics. Tiny ECG-shape differences (maximum 4.71e-7) affected some saved LightGBM split thresholds; its fresh test predictions remained exactly equal to the approved predictions.

**Fresh neural training was not numerically identical to the archived fit.** All initializations, prepared training tensors/beat pools, and 1,881 learning-rate/momentum steps across the three seeds matched. The first observed training discrepancies were one or two float32 rounding units after long exact prefixes. Final differences were materially larger: Mean Beats test predictions differed by **1.112 mmHg mean absolute difference and 6.141 mmHg maximum**; stretch-1.7 predictions differed by **0.790 mmHg mean and 5.219 mmHg maximum**. These describe prediction differences, not accuracy against unknown test labels. The precise runtime cause remains unresolved; no recipe mismatch was found. They must not be described as tiny final-output roundoff.

The fresh-fit run therefore verifies the complete training recipe and reloadable output interface, but does **not** establish bitwise or numerical equivalence of newly fitted neural weights. Frozen-weight inference does establish exact submitted-prediction reproduction. The newly fitted weights were kept separate and are **not** the delivery weights or the package's final submission.

Evidence: `refit_execution.json`, `refit_classical_audit.json`, `refit_seed*_history.json`, `refit_neural_audit.json`, `raw_training_parity.json`, `refit_preparation_parity.json`, and `refit_predictions_vs_reference.json`. `executed_training_sources.json` records a later cache-read performance optimization that does not affect the fresh extraction/training path.

## Delivery identity

All seven classical inference models and three neural checkpoints are unchanged copies of the approved full900 assets. Five method configurations share those weights. `MANIFEST.json` maps methods, assets and references; `SHA256SUMS` records package-file hashes. The ZIP is checked for integrity and each archived member is compared byte for byte with the unpacked package during assembly.

Approved/root final submission SHA-256:

```text
ebc07d84b2eb7110538f0023a44485b6e581ef1e453754e7bc4623d7ebbc2bdb
```

The report PDF is intentionally omitted. Add `final_report.pdf`, rebuild the archive and apply the official team/version filename before submission. The external ZIP checksum supplied with this working archive will change after those manual additions.
