# Upstream hybrid model on the frozen Track 1 development split

`hybrid_upstream_holdout_v1` reproduces the feature extraction, LightGBM,
FusionNet and prediction-blending recipe from
[Ninja-FL/Hybrid-model-BP](https://github.com/Ninja-FL/Hybrid-model-BP/tree/f6b0c58c47bd7a958dab013472b2908128d65020),
pinned to commit `f6b0c58c47bd7a958dab013472b2908128d65020`. It evaluates that
recipe using this project's existing 720/180-subject development split and then
refits on all 900 labelled subjects for competition-test prediction.

This is a reproduction of the prediction method with an explicitly adapted
evaluation protocol. It does not reproduce upstream's five-fold CV scores.
There is **no inner cross-validation, model hyperparameter search or epoch
selection**. The eleven candidate blend weights are the only choices selected
using development-validation labels.

The implementation lives in the separate
[`bp_monitor_hybrid` package](../../src/bp_monitor_hybrid/__init__.py), with its
own [configuration](../../configs/methods/hybrid_upstream/holdout_v1.yaml),
[entry point](../../scripts/run_track1_hybrid.py) and
[upstream attribution](../../src/bp_monitor_hybrid/upstream/NOTICE.md).
The existing `track1_core_v1` feature bank, Ridge/SVR/LightGBM study, CNN–BiLSTM
runner, frozen manifests and historical artifacts retain their original
implementations and locations. Upstream medication and recording-round inputs
are specific to this separately named reproduction; they do not change the
predictor policy of the earlier core-feature methods.

## Data and upstream representations

The same checksum-verified official release supplies 3,620 labelled recordings
from 900 subjects and 401 unlabelled recordings from 100 other subjects. Raw
PPG/ECG are sampled at 500 Hz and acceleration at 100 Hz. Upstream uses the
official `Data_Loader.py` and retains the first 6,000 acceleration samples from
its padded output. Original downloaded files remain unchanged.

The upstream extractor creates two kinds of input per recording:

- Five heartbeat-template views: a whole-minute average and averages from each
  of four 15-second quarters. Each template spans 1.2 seconds at 100 Hz, giving
  120 samples. Sparse quarters use upstream's whole-minute fallback.
- A table of engineered pulse shape, timing, signal-quality, optical strength,
  ECG/PAT, motion and demographic measurements.

| Waveform branch | Channels per view | Alignment |
|---|---:|---|
| PPG | 16: four wavelengths at four sites | PPG upstroke; window from −0.3 to +0.9 seconds |
| ECG/timing | ECG plus four site-averaged PPG wavelengths | ECG R-peak; window from −0.2 to +1.0 seconds |
| Acceleration | Three axes | ECG R-peak; same 1.2-second window |

The ECG/timing branch therefore also contains PPG information. These are
averaged, aligned heartbeat templates, not the original minute-long sequences.
The original extractor's filtering, quality thresholds, fallback values,
float32 subject shards, lexicographic shard merge and float16 merged template
storage are preserved. The upstream loader converts the stored templates back
to float32 before modelling. Extraction failures remain represented by rows
and upstream's zero-template fallback, with a recorded failure count.

The LightGBM feature bank contains exactly **161 predictors**:

| Group | Columns |
|---|---:|
| PPG | 116 |
| ECG, including PAT | 28 |
| Accelerometry | 8 |
| Demographics and other metadata | 9 |

The nine metadata columns are age, male indicator, height, weight, BMI,
medication-history indicator, medication-today indicator, numerical medication
type and recording round. This differs from our earlier five-variable
demographic control. The upstream helper for adding subject-mean feature
columns is not called by this pipeline.

FusionNet retains all four branches. Each waveform encoder generates a
64-dimensional token. Its tabular branch takes **309 inputs**: 159 standardized
values (nine metadata plus 150 signal values, excluding `ecg_ok` and
`ecg_guided`) and 150 missing-value indicators. It also generates a
64-dimensional token. One four-head Transformer layer pools the four tokens
through a learned CLS token, and the prediction head receives the CLS output
concatenated with the original modality tokens. The waveform derivative inputs,
modality dropout, architecture and attention settings remain upstream's.

## Fixed development and final training

The exact subject and recording IDs come from the existing
[frozen manifest](../../reproducibility/track1/subject_holdout_80_20_seed42.json):

| Stage | Fitting population | Prediction population |
|---|---|---|
| Development | 720 subjects, 2,896 recordings | 180 subjects, 724 recordings |
| Final refit | All 900 subjects, 3,620 recordings | 100 test subjects, 401 recordings |

All views from a recording remain with its subject. The new run copies the
assignments into its own split manifest, records the original split digest,
and associates them with its own upstream feature-cache fingerprint. It does
not rewrite the original manifest or its historical core-feature identity.

LightGBM fits separate SBP and DBP regressors with upstream's fixed Huber
objective, `alpha=10`, 500 trees, learning rate 0.03, eight leaves, minimum leaf
size 40, row subsampling 0.8, column subsampling 0.5 and L2 regularization 5.
There is no validation early stopping. Development uses seed 0; final fitting
averages predictions from seeds 0–4. Native model threads are limited to four.

FusionNet trains for exactly eight epochs with batch size 64, AdamW learning
rate 0.002, weight decay 0.05, the upstream OneCycle schedule, gradient-norm
limit 1.0, and 0.03 waveform noise. Development averages seeds 0, 1 and 2;
the final refit averages seeds 1000–1004. Prediction also averages the five
template views. Upstream's independent random view selection for each waveform
branch during training is retained. Training histories describe augmented
training loss, not fixed-model training-set error or a validation learning
curve.

All model arrays and saved predictions use named targets or column order
`[SBP, DBP]`. The metric is recording-weighted MAE in mmHg:

```text
weighted_MAE = 0.6 * SBP_MAE + 0.4 * DBP_MAE
```

## Fitting statistics, blending and postprocessing

Development tabular and acceleration-scalar statistics are fitted on the
2,896 development-training recordings, then reused for validation. The
upstream clipping, missingness flags and zero filling after standardization
are preserved. Target centering uses the fitting partition's mean instead of
upstream's hardcoded all-training means; the common target scale remains
12 mmHg. Per-template waveform normalization is the upstream operation and
does not learn population statistics from validation or test.

The development predictions select one global neural-network weight:

```text
prediction = (1 - weight) * LightGBM_prediction
           + weight * FusionNet_prediction
```

The candidate weights are 0.0, 0.1, …, 1.0, shared across both targets and all
recordings. Each candidate is subject-averaged before computing validation
weighted MAE. Round offsets and the high-BP alternative do not participate in
weight selection. Ties within the upstream tolerance of `1e-9` retain the lower
weight. This uses development-validation predictions, not out-of-fold
predictions. The chosen weight stays fixed for final refitting.

The pipeline saves separate outputs for raw LightGBM, raw FusionNet, raw blend,
subject-averaged predictions, and the following postprocessing:

1. **Round correction:** estimate each round's median deviation from the
   participant's mean reference BP using development-training subjects only.
   At prediction time, center these offsets over the rounds actually available
   for each subject, preserving that subject's average prediction.
2. **Optional high-BP variant:** for each target, leave predictions below its
   training median unchanged and multiply deviations above that median by
   1.3. This predefined alternative is saved separately; it is not selected
   using test labels or evidence that the test distribution is enriched.

Training-only round calibration and target medians are intentional changes from
the upstream script's use of the full labelled table for postprocessing its
OOF predictions. Final refitting estimates all preprocessing and calibration
again on the full 900 labelled subjects. It does not retune the blend weight.

Raw recording predictions are the direct comparison with the existing
recording-level baselines. Subject-averaged and round-corrected rows additionally
use the subject's other recordings and must be reported separately. Different
feature definitions, metadata and selection budgets mean these comparisons
do not isolate the effect of a neural architecture. Validation is reused for
blend selection, so its reported error is a development-selection result.
Official test labels are unavailable; no local competition-test MAE is implied.

## Environment and commands

Use the existing `bp-monitor` Conda environment. The only package added for this
integration was **pandas 3.0.6**; previously installed packages and historical
environment snapshots were preserved. The new
[hybrid environment snapshot](../../requirements.bp-monitor.hybrid.lock.txt)
records the complete installed environment. It is a workstation provenance
snapshot, not a platform-independent installer. The supplied loader imports
PyTorch and Lightning; the hybrid trainer uses PyTorch directly.

From the repository root:

```bash
conda activate bp-monitor
python scripts/verify_track1_inputs.py

# Optional extraction-only pilot: first two subjects in each official split.
python scripts/run_track1_hybrid.py extract --pilot 2 --workers 1

# Full extraction, or add --resume to verify and reuse the same cache.
python scripts/run_track1_hybrid.py extract --workers 4

# Full development study, fixed final refit and local test submissions.
python scripts/run_track1_hybrid.py study \
  --device auto --workers 4 \
  --run-dir results/track1/hybrid_upstream/NEW_RUN_ID
```

The study also extracts or verifies/reuses the compatible full cache when run
without a separate extraction command. A pilot cache is never accepted for
the full study. `--device auto` is the default and can use CPU; `--device cuda`
fails clearly if CUDA is unavailable. `--config PATH` selects the new method's
configuration, and `--data-root PATH` supports a relocated copy of the verified
official inputs. Scientific settings remain fixed in this version.

Resume the same extraction or study with the same inputs and configuration:

```bash
python scripts/run_track1_hybrid.py extract --resume
python scripts/run_track1_hybrid.py study --device auto --resume \
  --run-dir results/track1/hybrid_upstream/EXISTING_RUN_ID
```

Saved-bundle inference requires no model fitting:

```bash
python scripts/run_track1_hybrid.py predict \
  --bundle results/track1/hybrid_upstream/RUN_ID/final/bundle.json \
  --output-dir results/track1/hybrid_upstream/RUN_ID_predictions
```

Independently regenerate and verify development or final predictions:

```bash
python scripts/run_track1_hybrid.py evaluate \
  --run-dir results/track1/hybrid_upstream/RUN_ID \
  --stage development \
  --output-dir results/track1/hybrid_upstream/RUN_ID_verify_development

python scripts/run_track1_hybrid.py evaluate \
  --run-dir results/track1/hybrid_upstream/RUN_ID \
  --stage final \
  --output-dir results/track1/hybrid_upstream/RUN_ID_verify_final
```

Prediction/verification destinations must be new directories separate from the
saved bundle. `--cache-dir PATH` permits relocating the same verified cache.
Evaluation compares regenerated arrays with absolute tolerance `1e-5` mmHg and
requires byte-identical final submission CSVs. Prefer the original execution
device and environment for reproduction.

## Artifacts, provenance and resume

Reusable upstream inputs live under
`data/processed/track1/hybrid_upstream/<fingerprint>/`. The fingerprint includes
the new implementation and pinned upstream source, scientific configuration,
selected raw-input content, supplied external files, numerical environment and
pilot scope. Worker count is execution metadata rather than feature identity.
The cache retains checksummed subject shards, the original upstream-format
`features.csv` and `templates.npz`, the derived feature schema, input verification
and completion manifests. The original `track1_core_v1` cache is separate.

Runs live under `results/track1/hybrid_upstream/<run_id>/`:

| Artifact | Purpose |
|---|---|
| `run.json`, `split.json` | Resolved configuration, source/environment/input identities and exact assignments |
| `development/models/` | Development seed models, preprocessing, training histories and model manifests |
| `development/selection.json` | All eleven blend candidates and the selected weight |
| `development/calibration.json` | Training-only round offsets and target medians |
| `development/validation_predictions.csv` / `.npz` | Unrounded base and postprocessed predictions, with local validation references |
| `development/validation_metrics.json` | Per-stage validation metrics |
| `final/models/`, `final/calibration.json` | Full-data fitted models and preprocessing/calibration |
| `final/test_predictions.csv` / `.npz` | Base and postprocessed test predictions |
| `final/sub_blend.csv`, `final/sub_blend_aami.csv` | Standard and optional high-BP submissions in official ID order, rounded to two decimals |
| `development/bundle.json`, `final/bundle.json` | Inference metadata and artifact checksums |
| `summary.json`, `report.md`, `complete.json` | Results, comparison scope and final checksums |

Resume reuses verified completed extraction shards and model seeds. An
interrupted neural seed restarts from its original seed; this is not exact
mid-epoch continuation. Incompatible provenance and corrupt or uncommitted
extraction shards are refused. Simultaneous writers to the same cache or run
are blocked. Source or numerical-environment changes require a new compatible
cache/run identity, rather than relabelling old artifacts.

The code retains native file paths inside local provenance; official input and
cache overrides support relocation. Generated waveforms, participant rows,
models, submissions and reports stay in the ignored local artifact trees.
Neither submission is uploaded automatically.

## Verification and execution status

Focused checks exercise upstream extraction/float16 parity, metadata and target
alignment, cache corruption/resume, train-only transformations, inference
round trips, blend selection, calibration, and the no-inner-CV boundary.
Run both the established suite and the isolated hybrid suite:

```bash
python -m unittest discover -s tests -v
PYTHONPATH=src python -m unittest discover -s src/bp_monitor_hybrid/tests -v
```

The completed run is `20261012_holdout_v1`, executed on CPU. Extraction retained
all 3,620 training and 401 test recordings, with zero failed records. The selected
blend uses **0.6 FusionNet + 0.4 LightGBM**. The
[aggregate results and acceptance evidence](hybrid_upstream_holdout_v1.results.json)
record source/environment identities and verification results without exporting
participant-level predictions.

| Recording-level method | SBP MAE | DBP MAE | Weighted MAE |
|---|---:|---:|---:|
| Upstream LightGBM | 7.6437 | 5.5689 | 6.8137 |
| Upstream FusionNet | 7.9772 | 5.4224 | 6.9553 |
| Selected upstream blend | 7.6969 | 5.3800 | 6.7702 |
| Existing all-feature LightGBM | 7.7061 | 5.5473 | 6.8426 |

| Blend postprocessing | SBP MAE | DBP MAE | Weighted MAE |
|---|---:|---:|---:|
| Subject averaging | 7.5340 | 5.2118 | 6.6051 |
| Subject averaging and round correction | 7.5043 | 5.2126 | 6.5876 |
| Predefined high-BP alternative | 7.5878 | 5.2812 | 6.6652 |

All errors are in mmHg on the same 724 development-validation recordings.
These are selection results, not competition-test performance or evidence of
an isolated architecture effect. The second table additionally uses each
subject's repeated recordings.

Both final submission CSVs contain 401 rows in the official order. Independent
saved-model loading reproduced all development and test predictions exactly
and regenerated both CSV files byte-for-byte. A separate fit using the pinned
upstream LightGBM helper also reproduced all 724 development predictions exactly.
The fixed-seed neural parity test likewise matched the original training loop.

All 118 original tests and 52 hybrid tests passed in the shared environment.
Preservation verification confirmed that 3,213 historical files and all 62
pre-existing package versions were unchanged; only pandas 3.0.6 was added.
The full local report, saved models and submissions are under
`results/track1/hybrid_upstream/20261012_holdout_v1/`. The separate verification
directories end in `_verify_development` and `_verify_final`. Neither submission
has been uploaded.
