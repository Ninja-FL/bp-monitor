# Repository structure

Each method has a stable name, each execution has a unique run ID, and each reusable
feature table has a content fingerprint. These serve different purposes: changing
the regression model should not require extracting identical signal features again.

| Location | Purpose |
|---|---|
| `configs/features/` | Versioned signal-processing and feature definitions, independent of a regressor |
| `configs/methods/<method>/` | Study and model configurations for implemented methods |
| `src/bp_monitor/data/` | Shared record identity, MAT reading, metadata and training targets |
| `src/bp_monitor/features/` | Reusable per-record extraction, aggregation and feature schema |
| `src/bp_monitor/methods/` | Classical preprocessing and Ridge, LightGBM, SVR adapters |
| `src/bp_monitor/experiments/` | Extraction and classical-study orchestration, provenance and reports |
| `scripts/` | Named terminal entry points; substantial reusable code belongs in the package |
| `tests/` | Synthetic signal, data-contract and pipeline checks |
| `data/bhi-2026-data-challenge-competition-track1/` | Original downloaded files, unchanged |
| `data/processed/track1/features/<feature_set>/<fingerprint>/` | Reusable feature tables, manifests and extraction shards |
| `results/track1/<method>/<run_id>/` | Execution config, provenance, progress, status and method-specific machine outputs |
| `reports/track1/<method>/<run_id>/` | Human-readable findings, quality summaries and figures for that execution |
| `docs/methods/` | Maintained method descriptions, feature meanings, limitations and reproduction commands |
| `docs/results/track1/` | Curated, versioned aggregate reports, comparison tables, figures and export hashes |
| `reproducibility/track1/` | Frozen split and input identity/checksums; no waveform or target values |
| `references/` | Literature survey and reference material |
| `runs/` | Existing baseline history, retained in its original location |

The extraction method is `feature_extraction`, with feature set `track1_core_v1`.
The classical study uses `feat2lab_study` for shared outputs and `feat2lab_ridge`,
`feat2lab_lgbm`, `feat2lab_svr` for model-specific configurations and artifacts.
Each model run separates its feature combinations into named subdirectories.
The versioned split is in `reproducibility/track1/`; historical executions also
retain their local copies under `data/processed/track1/splits/`.
The baseline's shared-split validation uses `cnn_bilstm`; see the
[CNN–BiLSTM validation method](methods/cnn_bilstm_validation_v1.md).
Later methods can include `hybrid`; add working implementations
without empty placeholder folders. See the
[classical method](methods/track1_classical_v1.md) for its interfaces and protocol.

## Configuration and provenance

Keep feature definitions separate from future choices of model, train/validation
split, imputation, scaling, feature selection and tuning. Extraction is deterministic
within a recording and uses no BP labels to select features or landmarks. Fitted
transformations belong to a later training pipeline and must be fitted only on its
training subjects.

The feature fingerprint identifies the resolved feature configuration, extraction
source and input content. Changing any of these creates a different cache. Execution
details such as worker count are recorded with the run; they do not define a new
feature set. Store a resolved configuration, source/environment information, input
manifest, cache reference and completion state with every extraction run.

Feature tables contain index columns (`ID`, `subject_id`, `round_index`) for
alignment and numerical feature columns. A manifest records the input inventory;
BP targets live in a separate training-label table. Future trainers must select
feature columns from the saved schema, excluding every index column and target
from predictors. Never use identifiers, round ordinals or administrative fields as
model inputs.

Generated data and results are local artifacts, excluded from Git. Generated
Track 1 method reports are also excluded because diagnostic figures can contain
individual waveforms. Maintained prose under `docs/` and the reviewed
[aggregate result exports](results/track1/README.md) are versioned. Exports record
the original run ID, source hashes and checksums without publishing model binaries,
individual observations, predictions or submissions. The original environment lockfile remains the
baseline snapshot. `requirements.bp-monitor.classical.lock.txt` records classical
additions; runs also record their actual installed versions.

New extraction run IDs use UTC (`YYYYMMDD_HHMMSS_microseconds`); they are opaque
execution identifiers, not Europe/London local times. Legacy baseline directory
timestamps use Europe/London. Use recorded timestamps and timezone information when
comparing run times across the two conventions.

## Existing baseline compatibility

The downloaded official code is an external input. Obtain and verify it using the
[reproduction guide](REPRODUCIBILITY.md), which also describes feature-cache and
split restoration in a fresh checkout.

The original downloaded `Baseline.py` and `Data_Loader.py`, existing terminal
commands and the completed `runs/baseline_20261005_145311_527137/` directory remain
unchanged. That directory contains the completed 15-epoch full-training baseline,
its source snapshot and 401 submission predictions. Its metrics are training
metrics, not held-out performance.

The baseline runner continues to default to `runs/`. A future baseline execution
can follow the new layout by explicitly setting a new directory, for example:

```bash
python scripts/run_track1_baseline.py \
  --device cuda \
  --run-dir results/track1/cnn_bilstm/full_train_02
```

Do not move old outputs or rewrite their source snapshots to fit the new layout.
Link them from the project experiment register instead. Avoid a second copy of the
same run under both `runs/` and `results/`.

## Package and terminal entry points

Feature extraction requires Python 3.11 or newer with NumPy 2.0 or newer, SciPy,
PyYAML, tqdm and Matplotlib; these are already in the verified `bp-monitor`
environment. The NumPy minimum is required by the pulse-area integration API. It does not
import PyTorch or Lightning. Run the scripts from the checkout as documented in
[the script guide](../scripts/README.md); an editable installation is optional for
importing `bp_monitor` in other local code:

```bash
python -m pip install --no-deps --no-build-isolation -e .
```

This optional command installs the local package into the activated environment.
The baseline's additional PyTorch and Lightning requirements are unchanged.
