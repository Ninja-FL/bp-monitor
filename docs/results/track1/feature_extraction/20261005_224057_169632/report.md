# Track 1 core feature extraction quality report

Acceptance checks passed after extraction: all 3,620 training and 401 test rows
are present, test IDs/order match the official sample submission, all nonmissing
features are finite, and every training target matches its raw adjacent-cuff
average. All 49 automated tests passed. SHA-256 checks confirmed the 16 preserved
baseline/run files are unchanged. See the [aggregate acceptance record](acceptance.json).

The full run took **286.2 seconds with four CPU workers**, including hashing,
table publication and report generation. A sixteen-subject training pilot (`20261005_224013_061080`)
was reviewed before this run. No regression model was trained.

Feature set: `track1_core_v1`. Fingerprint: `843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e`.

**1576 numeric features per recording.** IDs, subject IDs, and round ordinals are bookkeeping columns excluded from the feature registry. Targets are stored separately.

The generated feature tables and targets remain local under
`data/processed/track1/features/track1_core_v1/843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e/`.
Input verification and provenance are described in the [reproduction guide](../../../../REPRODUCIBILITY.md).

| Split | Records | Missing feature values | Mean PPG valid fraction | Mean PAT match coverage | Motion unavailable |
|---|---:|---:|---:|---:|---:|
| train | 3620 | 6.38% | 0.966 | 0.948 | 12 |
| test | 401 | 6.42% | 0.966 | 0.942 | 0 |

PPG valid fraction is accepted bounded pulses divided by peak candidates. PAT coverage is matched pulses divided by valid PPG pulses. Unavailable channels contribute zero to the aggregate coverage summaries. These are algorithm diagnostics, not manually established detection accuracy. Missing morphology is retained without imputation.

Test summaries are descriptive only. All annotated examples come from training data; extraction settings were not selected using test examples.

![Coverage distributions](coverage.png)

## Runtime and missingness

This execution spent 277.3 seconds before report generation (including hashing and any cache verification). Summed per-record extraction times are in [summary.json](summary.json); parallel CPU time differs from wall time.

Full feature missingness: [training](missingness_train.csv), [test](missingness_test.csv). Polarity choices and aggregated failure reasons are in [summary.json](summary.json). Per-record/channel diagnostics are in the artifact's `quality_diagnostics.jsonl.gz`.

Optional notch and APG landmarks are heuristic detections. High missingness or apparently plausible timing does not establish physiological correctness. The supplied clock alignment is retained; PAT includes pre-ejection time and is not interchangeable with PTT. No predictive model or BP performance assessment is included.

## Export scope and provenance

This curated report preserves aggregate findings from run `20261005_224057_169632`.
Individual annotated recordings and per-record diagnostics remain in the local run.
[Channel quality: training](channel_quality_train.csv) · [test](channel_quality_test.csv).
The [export manifest](manifest.json) identifies original artifacts and source hashes.
See the [feature method](../../../../methods/track1_core_v1.md).
