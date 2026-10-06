# Reproducing the Track 1 experiments

Run commands from the repository root. Published aggregate results are indexed
in [the report collection](results/track1/README.md). Original large artifacts
remain local under `data/`, `results/`, `reports/track1/`, and `runs/`; references
to those paths below describe generated files rather than GitHub downloads.

## Obtain and verify external inputs

Open the official [Track 1 data page](https://www.kaggle.com/competitions/bhi-2026-data-challenge-competition-track1/data)
in a browser. Sign in and complete any access steps shown there, then download
the competition files. Extract the supplied data and code into this layout:

```text
data/bhi-2026-data-challenge-competition-track1/
  Baseline.py
  Data_Loader.py
  Sample_Submission.csv
  train/                       # 900 subject MAT files
  test/                        # 100 subject MAT files
```

If the download adds an enclosing directory, arrange the files so `train/` and
`test/` are directly inside the data root above. Preserve the downloaded file
contents and names. `Baseline.py` and `Data_Loader.py` come from that release;
the CNN runner imports them from this directory. They are not vendored in this
repository. Both the selected CNN architecture and its data-loader behavior
therefore depend on these exact supplied files.

Verify the release before running any experiment:

```bash
python scripts/verify_track1_inputs.py
```

For downloads stored elsewhere:

```bash
python scripts/verify_track1_inputs.py --data-root /path/to/track1
```

The verifier checks all 1,000 MAT files, the two supplied Python files, and the
sample submission against the [versioned inventory](../reproducibility/track1/README.md).
A mismatch means the bytes differ from the release used in the reported study;
do not silently substitute the new files into the historical experiment.
No credentials or downloaded recordings are stored in Git.

## Environment and source identity

The completed runs used the project's `bp-monitor` environment, Python 3.13.15,
and the exact package versions in
[the classical environment snapshot](../requirements.bp-monitor.classical.lock.txt).
The [earlier baseline snapshot](../requirements.bp-monitor.lock.txt) preserves
its original environment. These snapshots include Linux/CUDA packages; they
record the experiment environment, not a platform-independent installation lock.
The [package definition](../pyproject.toml) lists extraction dependencies and the
optional `classical` group. CNN training additionally uses PyTorch and the
supplied loader's Lightning dependency. See [the script guide](../scripts/README.md)
for environment and command details.

CLI wrappers locate this checkout from their own location; they do not require
the original workstation's home directory. Refits can take explicit feature-cache
and sample-submission paths, and CNN verification accepts a relocated data root.
Completed runs retain their original source snapshots and provenance. The new
commands write separate artifacts rather than replacing historical wrappers.

## Extract features and run the classical study

```bash
python scripts/extract_track1_features.py \
  --config configs/features/track1_core_v1.yaml
```

The command prints its feature-cache directory. The committed historical
[study configuration](../configs/methods/feat2lab_study/track1_core_v1.yaml)
references the cache fingerprint used for the published results. If that verified
cache is already present locally, the standard study command can use it directly:

```bash
python scripts/run_track1_classical.py study \
  --config configs/methods/feat2lab_study/track1_core_v1.yaml
```

For a fresh extraction with a different fingerprint, copy the study configuration
to a new experiment file under `configs/methods/feat2lab_study/`, set `feature_cache`
to the directory printed by extraction, and set `split_manifest` to a new local
JSON filename under `data/processed/track1/splits/`. Keep `seed: 42` and
`validation_subjects: 180`, then pass the new file through `--config`. A new
fingerprint is expected when source or numerical versions change. Do not rename
a cache to the historical fingerprint or overwrite the historical split.

The study reconstructs subject assignments from the sorted subject IDs and seed;
compare the resulting assignments with the [frozen split](../reproducibility/track1/subject_holdout_80_20_seed42.json).
The frozen manifest also records the old cache identity, so a newly generated
cache requires its own manifest even when the subject assignments agree.

The full study evaluates 385 candidate pairs, saves 21 selected comparisons,
and refits the overall winner. Its result directory is printed at completion.
Checkpoint-based resume remains restricted to matching scientific provenance.

## Refit any selected classical comparison

After a completed study, use its actual `STUDY_ID` and choose a feature set:

```bash
python scripts/refit_track1_classical.py \
  --study-dir results/track1/feat2lab_study/STUDY_ID \
  --model lgbm --feature-set ppg_demo \
  --output-dir results/track1/feat2lab_lgbm/STUDY_ID/ppg_demo/refit_reproduced
```

Use `--feature-set ppg_ecg_pat_demo` and a different output directory for the
second requested refit. The command reads the selected comparison's parameters
and target-specific boosting rounds; it does not tune again. It refits
preprocessing and regressors on all 900 training subjects and verifies the
401-row submission and saved-model prediction round trip. Optional
`--feature-cache PATH` and `--sample-submission PATH` support relocated artifacts.
Use `--resume` only to continue/reuse an output from this new helper with matching
provenance. Historical `final_fit/` outputs remain separate.

For the completed study, the selected PPG + demographics configuration uses
570 SBP / 617 DBP boosting rounds, and PPG + ECG + PAT + demographics uses
373 SBP / 595 DBP rounds. The [published report collection](results/track1/README.md)
retains parameters, counts, and original submission checksums without the
individual test-prediction files.

## Train and verify the CNN development baseline

```bash
python scripts/run_track1_baseline.py \
  --device cuda --epochs 15 --batch-size 16 --lr 0.001 \
  --seed 42 --num-workers 4 --val-fraction 0.2 --skip-predict \
  --run-dir results/track1/cnn_bilstm/NEW_RUN_ID

python scripts/evaluate_track1_baseline.py \
  --run-dir results/track1/cnn_bilstm/NEW_RUN_ID \
  --output-dir results/track1/cnn_bilstm/NEW_RUN_ID_verification \
  --device cuda
```

The verifier defaults to the versioned 720/180 subject split. It reads raw cuff
targets independently, checks training-only target scaling and saved checkpoint
metadata, reloads the selected model, and verifies all validation predictions.
It writes a separate report and verification results. Use `--data-root PATH` for
a relocated download and `--split-manifest PATH` for another explicitly defined
experiment. The optional `--feature-cache PATH` adds a target cross-check.
The old generated per-run verifier is not required.

## Validate the implementation

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic fixtures and small models for correctness checks. The
input-verification command checks the external release separately. Heavy feature
extraction and training are explicit commands, not side effects of the test suite.

On 6 October 2026, all 118 tests passed. The reusable refit command reproduced
both additional LightGBM submission CSVs byte-for-byte; the CNN verifier
reproduced all 724 saved predictions exactly. Original experiment artifacts
were preserved. The [validation record](../reproducibility/track1/tool_validation.json)
identifies the verified source files and records these results.
