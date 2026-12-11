# Phase 2 — completed classical comparison

**Status: complete and independently verified, 2026-10-22.** All six Phase 2
tasks in the [frozen checklist](03_remaining_experiments.md) are complete.
The nine LightGBM configurations now have development results for seeds 0, 1
and 2, alongside the training-median reference. Phase 3 (DNN consolidation and
raw hybrid selection) and Phase 4 (processing, analysis and report writing)
remain pending.

The Phase 1 protocol, inventory, audit and checklist remain unchanged as the
pre-experiment record. This document records their Phase 2 completion. The
root README now links here; its Phase 1 navigation snapshot consequently has
a historical checksum. Scientific source and input pins remain unchanged.

## Raw development-validation results

All methods use the same **720 training subjects / 2,896 recordings** and
**180 validation subjects / 724 recordings**. Errors are in mmHg and weight
recordings equally. `WMAE = 0.6 × SBP MAE + 0.4 × DBP MAE`. For C01–C09,
unrounded predictions are averaged equally across the three seeds in float64
before calculating metrics. C00 is a deterministic reference.

| ID | Method | SBP MAE | DBP MAE | WMAE |
|---|---|---:|---:|---:|
| C00 | Training-target medians | 12.9862 | 7.4530 | 10.7729 |
| C01 | Demographics | 8.0885 | 6.3540 | 7.3947 |
| C02 | Signals plus recording round | 9.7208 | 6.2252 | 8.3226 |
| C03 | Demographics + PPG | 7.7818 | 5.4870 | 6.8639 |
| C04 | Demographics + ECG | 7.7620 | 6.3850 | 7.2112 |
| C05 | Demographics + accelerometry | 8.0943 | 6.5380 | 7.4717 |
| C06 | Demographics + PPG + ECG | 7.5402 | 5.5532 | 6.7454 |
| C07 | All original features | 7.6493 | 5.5771 | 6.8204 |
| C08 | All original features + ECG shape | 7.5111 | 5.4760 | 6.6971 |
| C09 | Updated full model, training-only adaptation | 7.3362 | 5.3767 | 6.5524 |

The [aggregate JSON](phase2_results.json) retains all unrounded train,
validation, per-seed and ensemble metrics, plus descriptive seed spread and
artifact hashes. The [generated detailed report](../../reports/track1/report_classical_v1/20261022_development/README.md)
contains both tables and local CSV exports. Seed spread describes training
randomness on one fixed cohort; it is not a confidence interval.

These results are ready for the classical-methods section. They are raw
development evidence from a repeatedly examined validation cohort. They do
not establish independent test performance or isolate the causal contribution
of each added feature. Cross-family selection and uncertainty analysis remain
in the later phases.

## Method fidelity and training-only adaptation

- C01–C08 retain the upstream fixed recipe: separate SBP/DBP regressors, 500
  boosting iterations and no validation early stopping. The canonical table
  retains the original shared feature values and joins ten ECG-shape columns
  from the updated upstream cache by verified recording ID. Subject metadata
  and targets agree exactly between sources.
- C07 seed 0 reuses the original development SBP/DBP models after exact replay
  and checks of their split, predictors, parameters, package versions and
  checksums. Seeds 1 and 2 are new fits. All other classical seed jobs are new.
- C09 adds vascular-age gap, medication interactions, ECG-shape features and
  SBP-to-DBP chaining. Age fits use 400 iterations and only the applicable
  development-training subjects. Five-fold subject out-of-fold age predictions
  supply fitting features; a separate full-training age model supplies
  inference features. Medication interactions preserve missing values.
- Each of the four subject folds used for SBP-to-DBP chaining repeats the age
  cross-fitting within that fold's training population. Its held-out subjects
  are excluded from both age and SBP fitting. The age learner seed is 0; age
  partition seed is 7; SBP partition seed is 100 plus the main seed.
- C09 training errors use its final inference pipeline, including full-training
  age predictions and final SBP predictions as DBP inputs. They do not score
  the construction-time out-of-fold inputs as if those were inference outputs.

C09 is explicitly a training-only adaptation of the updated upstream method.
The archived transductive age stage used validation/test subjects; those
archived predictions are not substituted into this comparison. The updated
upstream source is pinned in the Phase 1 inventory. C09 has 175 SBP predictors
and 176 DBP predictors; the extra DBP predictor is estimated SBP.

## Execution and verification

The run completed **26 new primary configuration-seed jobs**, with one reused
C07 job, covering 27 jobs in total. It performed **142 new LightGBM fits**:
64 BP regressors and 78 auxiliary age regressors. Together with the two reused
C07 models, it saves **144 native model files**. The median reference requires
no booster fit. No extra search or retry was performed.

The independent verifier reconstructs feature matrices and nested folds from
the pinned source tables and saved models without importing the training or
feature-building implementations. Model fitting is disabled during replay.
It passed the following checks:

- All 144 saved models, fitting-matrix/target fingerprints and training-only
  subject populations.
- All 30 intermediate diagnostic arrays and 74 prediction arrays, with
  **maximum absolute replay difference 0.0 mmHg**.
- All 74 raw metric sets, equal seed averaging and C07 seed-0 recovery.
- All 602 historical artifact hashes unchanged, with nine historical expected
  absences preserved.
- The fit-event ledger, source hashes, fixed iteration counts and complete
  artifact inventory.

See the [independent acceptance record](../../results/track1/report_classical_v1/20261022_development_verification/verification.json)
and [completion manifest](../../results/track1/report_classical_v1/20261022_development/complete.json).
The timed training/output stage took 27.795 seconds on this workstation;
preflight, verification and report rendering are outside that timing.

All **31 focused unit tests passed** without fitting models. They cover source
alignment, subject leakage, nested folds, matrix identity, ensemble arithmetic,
altered metrics, incomplete inventories, output preservation and the verifier's
training guards. The [Phase 2 implementation checks](phase2_verification.json)
record these tests, output identities and final documentation/artifact checks.

## Implementation and artifacts

| Artifact | Purpose |
|---|---|
| [Frozen configuration](../../configs/methods/report_classical_v1.json) | Protocol/input hashes, seed/iteration settings and declared fit counts |
| [Data construction](../../src/bp_monitor_report/classical_data.py) | Keyed source join, feature schemas and nested subject folds |
| [Training runner](../../src/bp_monitor_report/classical_training.py) | Training, C07 reuse, saved models and per-fit population/input receipts |
| [Independent verifier](../../src/bp_monitor_report/classical_verify.py) | No-fit replay and acceptance checks |
| [Report renderer](../../src/bp_monitor_report/classical_reporting.py) | Verified raw tables and descriptive seed spread |
| [Run directory](../../results/track1/report_classical_v1/20261022_development) | Models, folds, predictions, diagnostics, provenance and metrics |
| [Detailed local report](../../reports/track1/report_classical_v1/20261022_development/README.md) | Markdown, unrounded CSVs, JSON and checksummed report manifest |
| [Aggregate results](phase2_results.json) | Repository copy of the report summary without individual predictions |

Models are in `results/track1/report_classical_v1/20261022_development/models/`.
The run, verifier output and generated report remain local under the existing
Git exclusions. The source, configuration, tests, completion document and
aggregate JSON can be versioned. A Git checkout alone does not include fitted
models or the feature caches required for replay.

The accepted environment is Python 3.13.15, LightGBM 4.7.0, NumPy 2.5.3,
pandas 3.0.6 and scikit-learn 1.9.1. Source paths and hashes are recorded in
`configuration.json` and `input_manifest.json`; exact replay intentionally
requires those sources and environment versions.

From the repository root in that environment, the commands used were:

```bash
python scripts/run_track1_report_classical.py \
  --run-dir results/track1/report_classical_v1/20261022_development

python scripts/verify_track1_report_classical.py \
  --run results/track1/report_classical_v1/20261022_development \
  --output results/track1/report_classical_v1/20261022_development_verification

python scripts/report_track1_report_classical.py \
  --run results/track1/report_classical_v1/20261022_development \
  --verification results/track1/report_classical_v1/20261022_development_verification/verification.json \
  --output reports/track1/report_classical_v1/20261022_development
```

Each command requires a fresh output directory. The commands above document
the completed execution; use a new directory name for another run, replay or
render. The runner does not overwrite, resume or silently retry existing runs.

## Next phase

Phase 3 completes the CNN seeds while retaining the frozen split, exports and
verifies the eligible DNN predictions, assembles the 16-condition DNN table,
then selects the classical/DNN components and evaluates the eleven declared
raw blend weights. No component or blend has been selected by this Phase 2
implementation. The [Phase 1 checklist](03_remaining_experiments.md) retains
the detailed requirements for Phases 3 and 4.
