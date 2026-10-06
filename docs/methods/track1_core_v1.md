# Track 1 core multimodal features

`track1_core_v1` is a deterministic feature extractor for the BHI Track 1 release.
It produces one numerical feature vector per one-minute recording. Features can
later be reused by conventional regressors or a waveform/feature hybrid. This
command does not train a model, select features by BP error, impute missing values,
or generate a competition submission.

The feature families are informed by
[González et al.'s benchmark](https://www.nature.com/articles/s41597-023-02020-6)
and its [published implementation at commit 813e1a6](https://github.com/inventec-ai-center/bp-benchmark/tree/813e1a6a938e2698d348129f2bcc01de44450df9).
This is a BHI adaptation with explicitly defined units and record aggregation, not
an exact reproduction of that benchmark or the source study's 1,446-feature
pipeline. The checked-in configuration and generated feature schema are the
authoritative implementation definitions. The selected adaptations and MIT notice
are recorded in [third-party notices](../../THIRD_PARTY_NOTICES.md).

## Inputs, targets and identity

Use all 16 channels named `PPG_{IR,R,G,B}_{1,2,3,4}` and ECG at 500 Hz, three-axis
acceleration at its native 100 Hz, and age, sex, height and weight. Do not pad
acceleration to the PPG length. The reader preserves original sample positions,
channel names and per-subject round order. Record IDs reproduce the supplied
loader's `subject_<filename stem>_<round ordinal>` convention, including its
numeric sorting of suffixed round names.

The extractor receives only waveform arrays and those four demographic fields.
Separate target loading reads the training cuff matrix, checks that there is one
more cuff row than recording, converts to floating point, and averages successive
rows. Target columns are named `SBP` and `DBP` in mmHg; targets never enter feature
calculations. Test targets are not read. Administrative fields, medication details
and subject/record IDs are excluded from predictors.

The complete released inventory is 900 training subjects / 3,620 recordings and
100 test subjects / 401 recordings. Pilot invocations intentionally use a smaller
training inventory and are distinguished in the cache identity and run metadata.

## Signal processing and feature families

The defaults are in `configs/features/track1_core_v1.yaml`. Processing stays within
one recording. Filters use forward/backward second-order sections; the first and
last second are excluded from landmark and statistical analysis. This is an
offline full-record procedure. ECG and PPG are never shifted to maximize their
correlation, since such alignment would change the delay used for PAT.

| Family | Calculations and interpretation |
|---|---|
| PPG pulse shape, separately for all 16 channels | Pulse duration, rise/fall timing, widths at defined amplitude levels, areas, slope/derivative measures and supported secondary landmarks; summarize valid per-pulse values using median and IQR |
| PPG recording descriptors and quality | Signal statistics, frequency descriptors, accepted-pulse coverage and waveform consistency; retain the physical channel identity in every name |
| ECG | R-peak and valid-RR counts, detection coverage, median/IQR of RR duration, heart rate, sample RR standard deviation and RMSSD |
| ECG–PPG timing | PAT to pulse onset, maximum upslope and systolic peak, median/IQR across valid matches, matched count and match coverage for each PPG channel |
| Demographics | Age in years, male=1/female=0, height in cm, weight in kg and BMI in kg/m² |
| Motion | Per-axis population SD/IQR, RMS and 95th percentile of mean-centered acceleration magnitude, and RMS jerk magnitude |

The registered schema contains **1,576 features**: 89 PPG features and 8 PAT
features for each of 16 optical channels, plus 9 ECG, 5 demographic and 10 motion
features. The three index columns are additional bookkeeping, not predictors.

Each channel's 35 pulse measurements produce median and IQR columns (70 total):
duration/rise/decay times and rise fraction; rising, falling and total widths at
25%, 50% and 75% amplitude and their falling/rising ratios; normalized area and
rising-area fraction; maximal rising/minimal falling slopes and their phases;
second-derivative (APG) a/b amplitudes, b/a, c/a, d/a, e/a and
`(b-c-d-e)/a`; notch/secondary-peak phases and amplitudes; skewness and excess
kurtosis. Optional APG and notch values require their corresponding extrema rather
than substituted boundary points.

The remaining per-channel features are eight recording-level spectral descriptors
and eleven quality/raw-statistics descriptors. Welch spectra use 8-second Hann
windows with 50% overlap: dominant frequency in 0.5–3.5 and 0.5–8 Hz, spectral
centroid and normalized spectral entropy in 0.5–8 Hz, and relative band powers in
0.5–1, 1–2, 2–4 and 4–8 Hz. Quality includes raw SD/IQR, availability, candidate and
valid-pulse counts, valid fraction, notch and APG coverage, and median/IQR of
correlation to a within-record median pulse template resampled to 100 phase points.

PPG filtering uses a fourth-order 0.5–8 Hz bandpass. Candidate pulse peaks use a
0.30-second minimum separation. Accepted pulse durations lie within 0.30–2.00
seconds. Derivative calculations use an odd sample window corresponding to 0.051
seconds with polynomial order 3. Timings are expressed in seconds and spectral
locations in Hz. Pulse-normalized amplitudes are dimensionless; their derivatives
and areas use the corresponding time factors. Recorded sensor units are not
assumed to be calibrated physiological units.

Both PPG polarities are considered independently. Selection favors the polarity
with more accepted pulses whose peak occurs in the first half of the pulse, then
the higher median template correlation; an exact tie retains the supplied sign.
Pulse boundaries are minima between neighboring candidate peaks. Each pulse is
detrended between its endpoints and divided by its resulting peak amplitude for
shape measurements. Derivatives are computed over the continuous filtered signal
before the corresponding per-pulse baseline and amplitude corrections.

ECG uses a separate 5–25 Hz detection signal and 0.5–40 Hz refinement signal. The
detection envelope is squared derivative energy averaged over a centered odd
window of about 150 ms. Candidates exceed its median plus 0.5 IQR, are separated by
at least 0.30 seconds, and are refined to the largest absolute ECG excursion within
100 ms. Duplicate refined indices are removed. RR intervals outside 0.30–2.00
seconds are excluded. RMSSD uses only differences between originally adjacent RR
intervals that are both valid; it never bridges an invalid interval.

PAT pairs each accepted PPG onset with its immediately preceding ECG R peak. The
onset delay must be 0.05–0.60 seconds; each R peak can be matched at most once per
PPG channel. The same R peak supplies onset, upslope and peak delays for a pulse.
The bounds apply to onset delay, not to every later landmark delay. These are pulse
arrival times, including pre-ejection delay, rather than isolated arterial transit
times. [PAT interpretation](https://www.nature.com/articles/s41598-021-01358-4)

Motion remains at 100 Hz. Magnitude summaries subtract each axis's mean first;
jerk divides first differences by the sampling interval. Values retain recorded
sensor units because a physical-unit calibration is not available. All-three-axis
zero recordings are marked unavailable rather than interpreted as perfect
stillness. Valid individual-axis statistics can remain available if another axis
is missing, while joint magnitude and jerk statistics require all three axes.

## Missing values, quality and limits

At least three finite observations are required for a median/IQR aggregate; RMSSD
requires at least three valid adjacent RR differences. Missing or invalid
landmarks remain missing for the affected feature. A missing notch does not discard
other pulse features or an entire recording. Availability, counts and coverage
describe what was measurable. Missing continuous values are empty CSV fields, not
zeros. Zero is meaningful for counts/coverage and selected indicators.

Missing, empty, nonfinite, constant or otherwise unusable channels generate quality
diagnostics and missing channel features. They do not remove the recording. A
malformed subject structure, ambiguous record order, training cuff-count mismatch
or ID/inventory failure stops extraction because silently guessing would break
feature/target alignment. Unknown sex remains missing; valid positive age, height
and weight are preserved without speculative clinical corrections.

The fixed core feature set is an engineering starting point. Short-record RR
variability is not a comprehensive clinical HRV assessment. Quality indicators are
not validated clinical signal-quality scores. Cross-channel interaction features,
reconstructed optical channels, learned quality thresholds, supervised feature
selection and alternative feature banks belong in separately versioned follow-up
experiments.

## Running and checking extraction

The verified full-release run is `20261005_224057_169632`.
It retained **3,620 training and 401 test recordings**, with 1,576 feature columns,
and completed in **286.20 seconds using four CPU workers**. Its
[report](../results/track1/feature_extraction/20261005_224057_169632/report.md)
records 6.3754% missing feature values in training and 6.4154% in test, no entirely
missing feature columns in either split, and 12 unavailable all-zero acceleration
records in training. These are processing diagnostics, not BP accuracy metrics.
The local cache at
`data/processed/track1/features/track1_core_v1/843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e/`
contains the feature tables and separate training targets. Repeating extraction
with unchanged inputs and code requires `--resume` to reuse that cache.
The [acceptance record](../results/track1/feature_extraction/20261005_224057_169632/acceptance.json)
confirms all 3,620 target averages against the original cuffs, finite nonmissing
features, exact test IDs/order, 49 passing tests and unchanged baseline artifacts.
For a fresh checkout, follow the [reproduction guide](../REPRODUCIBILITY.md):
source changes can produce a new extraction fingerprint, even when the frozen
configuration is reused. Do not rename a new cache to the old fingerprint.

From the checkout root in the `bp-monitor` environment:

```bash
python scripts/extract_track1_features.py \
  --config configs/features/track1_core_v1.yaml \
  --train-only --limit-train-subjects 16 --workers 1
```

Inspect the training pilot's representative waveform/landmark overlays, feature
missingness, pulse/PAT coverage and extraction failures before freezing settings.
Any feature-definition change requires a new source/config fingerprint. Once the
definitions are fixed, extract both released partitions:

```bash
python scripts/extract_track1_features.py \
  --config configs/features/track1_core_v1.yaml --workers 4
```

The full pass checks train/test subject separation, required row counts, unique
record IDs and exact test ID coverage against `Sample_Submission.csv`. It preserves
a row even when all waveform features are missing. No imputation or population
normalization is fitted here; later model comparisons must fit those transformations
inside their training subjects only.

Add `--resume` to the same command after an interruption or to reuse a completed
matching cache. The runner verifies cache provenance and the checksums of completed
per-subject shards before reusing them. Changed definitions or input content produce
a different cache identity. Existing artifacts are refused without `--resume`;
completed tables are not silently overwritten by another configuration.

| Artifact | Contents |
|---|---|
| Cache: `features_train.csv.gz`, `features_test.csv.gz` | Ordered feature tables with index columns and missing-value fields; a training-only pilot has no test records |
| Cache: `targets_train.csv` | Separate named training targets, averaged from adjacent cuff readings |
| Cache: `feature_schema.json`, `scientific_config.json` | Ordered feature definitions and the scientific settings that generated them |
| Cache: `provenance.json`, `input_manifest.json` | Extractor/configuration/input identity and input inventory |
| Cache: `quality_diagnostics.jsonl.gz`, `completion.json` | Per-record quality details and final completion evidence |
| Cache: `shards/<split>/<subject>.json` | Checksummed per-subject checkpoints used for verified resumption |
| Result directory | `resolved_config.yaml`, `environment.json`, `source_manifest.json`, `source/`, `artifact_reference.json`, `execution.log`, `status.json`, `metrics.json` |
| Report directory | `report.md`, `summary.json`, `missingness_train.csv`, `missingness_test.csv`, `channel_quality_train.csv`, `channel_quality_test.csv`, `coverage.png`, `selected_examples.json`, and `annotated_examples/*.png` |

See [the script guide](../../scripts/README.md) for environment and CLI details and
[repository organization](../REPOSITORY_STRUCTURE.md) for cache/result/report
locations. Consult each run's generated schema for ordered feature names,
definitions, units, prerequisites, aggregation rules and attribution. A successful
extraction verifies data processing and traceability; it is not evidence of BP
prediction performance.
