# BHI 2026 Track 1: finalist reproduction package

This package reproduces the five final Table 4 pipelines from raw competition recordings. The default weights were fitted on **900 labelled subjects / 3,620 recordings**. The supplied `final_submission.csv` is an exact copy of the approved **50/50 hybrid with upper-tail stretch k=1.7** submission.

## Using a Git checkout

From this directory, copy the official loader from your competition download before running the pipeline.

```bash
cp /path/to/competition_data/Data_Loader.py pipeline/raw_vendor/Data_Loader.py
```

Follow the refit commands below to train from the official recordings and pass the resulting directory to `inference.py --model-dir`. To reproduce the submitted predictions with the original weights, supply the finalist delivery's `model_weights/` directory. The reference comparison in `verify.py` also requires `reference_submissions/` and `final_submission.csv` from that delivery.

## Install

Tested on Linux x86_64 with Python **3.13.15**, PyTorch **2.11.0+cu128**, and an NVIDIA RTX 4090 for CUDA execution. The same pinned environment supports CPU inference without an available GPU. The CUDA libraries in this environment make the download larger; they preserve the tested backend. A compatible NVIDIA driver is needed only for `--device cuda`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Run the following commands from this directory. No installation of the development repository, sibling repository, or mobile application is required. Dependencies are pinned, including the organiser loader's PyTorch Lightning dependency.

## Inputs

Obtain the official competition data separately; it is not redistributed here.

```text
competition_data/
  train/                 # 900 subject .mat files; needed only for train.py
  test/                  # 100 subject .mat files; 401 recordings
  Sample_Submission.csv  # optional; only its ID order is used
```

Inference needs only `test/`. It also accepts a directory containing the test MAT files directly. When the sample CSV is omitted, filenames and measurement order define the same canonical output order. The included organiser loader is used rather than any loader from the supplied data directory. Test BP labels are neither requested nor exposed to the models.

## Reproduce the submitted predictions

```bash
python inference.py --data-root /path/to/competition_data --output-dir reproduced --device cpu
python verify.py --output-dir reproduced
```

For the original numerical backend, use `--device cuda`. CPU execution can differ slightly through native floating-point arithmetic. `verify.py` reports byte equality, maximum absolute error and every tolerance exceedance, using `atol=1e-5, rtol=1e-6`. The tested CPU discrepancy is below 0.0002 mmHg. By default, reported differences up to 0.0005 mmHg are allowed as roundoff; larger differences or structural errors fail. `--require-tolerance` instead fails on any exceedance of the original tolerance. Consult `verification/SUMMARY.md` for measured differences.

Every inference call produces:

| Prefix | Pipeline |
|---|---|
| `01_lightgbm_...csv` | Core + ECG shape + auxiliary-feature LightGBM |
| `02_fusionnet_...csv` | FusionNet with mean beat embeddings |
| `03_hybrid_...csv` | Equal-weight component ensemble |
| `04_hybrid_...stretch_1p3.csv` | Hybrid with upper-tail stretch 1.3 |
| `05_hybrid_...stretch_1p7.csv` | Hybrid with upper-tail stretch 1.7 |
| `final_submission.csv` | Exact alias of that run's `05_...csv` |

Outputs use `ID,Predicted_SBP,Predicted_DBP`, the official 401-record order, and six decimal places. The inference folder also contains newly computed unrounded predictions, run metadata and an optional reusable raw preprocessing cache. Reference CSVs are used **only by verification**, never as inference inputs. Cached features are accepted only when source code, inputs and numerical-library versions match; use a new output directory after changing them.

## Refit the final recipes

```bash
python train.py --data-root /path/to/competition_data --output-dir retrained_models --device cuda
python inference.py --data-root /path/to/competition_data --output-dir retrained_predictions --model-dir retrained_models --device cuda
```

The training output must be new or empty; approved packaged weights are preserved. CPU training is supported with `--device cpu`, but CUDA is recommended for practical run time. There is no development-validation selection or test-data access in this command.

* **LightGBM:** seeds 0, 1, 2; 500 Huber-loss BP boosting iterations. The 400-iteration auxiliary age model uses five subject folds. SBP-to-DBP chaining uses four subject folds per seed, with nested age folds within each SBP fitting partition. This entails 96 fits: 78 age helpers, 12 out-of-fold SBP models and 6 final BP models. Seven native inference models are saved.
* **FusionNet:** seeds 1000, 1001, 1002; 11 fixed epochs, 627 updates per seed. AdamW, batch size 64, maximum learning rate 0.002, weight decay 0.05, and the original 32-epoch OneCycle schedule (1,824 steps) are preserved. Training stops after epoch 11 without compressing the schedule. All models are initialized from scratch.

Training writes model weights, fitted preprocessing, OOF audits and learning-rate/loss histories. The recorded fresh refit completed all prescribed fits and loaded successfully through the inference interface. Its neural predictions differed from the archived models, despite identical inputs, initializations and learning-rate schedules. Thus fresh training is recipe reproduction, **not a promise of identical trained weights**. Use the unchanged bundled checkpoints to reproduce the submitted predictions. `verify.py` quantifies fresh-fit differences but will correctly fail its frozen-reference comparison for this refit. See `verification/SUMMARY.md` for details.

## Computation and data disclosure

The raw pipeline extracts metadata, engineered features, waveform templates and aligned ECG–PPG beats per recording. It preserves historical CSV parsing, float16 template/beat storage precision, missing-input handling, and five-view neural evaluation. The 22 test recordings with no usable beat pool remain in the output.

LightGBM uses the frozen full-training age helper; each seed's SBP prediction feeds that seed's DBP regressor. Neural scaling and target conversion use saved training-only statistics. Each component averages its three seeds in float64. The hybrid combines the two unrounded component predictions equally. With frozen training medians `m=(115, 74.5)` mmHg, stretch is applied separately to SBP and DBP of each recording:

```text
hybrid = 0.5 * lightgbm + 0.5 * fusionnet
stretched = hybrid + (k - 1) * max(hybrid - m, 0)
```

Only predictions above the corresponding median are expanded. There is **no participant averaging, recording-round correction, test-cohort normalization or fitting at inference**. Recording round remains an ordinary model input, as in training. Missing signals do not cause recording exclusion.

No external pretrained weights or external pretraining/fine-tuning datasets were used. Final learned preprocessing, age estimation and BP models use the competition's 900 labelled subjects only. Test signals and metadata are used only for prediction. The report's historical **720/180 subject development split** supplied validation comparisons and fixed recipe selection; these results are separate from the final 900-subject fits and must not be described as validation of the full900 models.

The hybrid and stretches share the two component ensembles; they require no additional checkpoints. `MANIFEST.json` maps all five methods to configurations, shared assets, reference CSVs and SHA-256 checksums. `SOURCE_PROVENANCE.json` and `THIRD_PARTY_NOTICES.md` identify the upstream extractors and organiser loader. Historical source paths in attribution/manifest fields are provenance only, never runtime dependencies.

## Additional verification

```bash
python tests/check_independence.py --data-root /path/to/competition_data --device cpu --output independence.json
```

This exercises reversed recording order, different batch sizes, raw singleton extraction, and full/partial/unavailable beat inputs. `verification/` contains recorded checks of relocated raw-data inference and a complete separate refit. No raw data or historical feature caches are bundled.
