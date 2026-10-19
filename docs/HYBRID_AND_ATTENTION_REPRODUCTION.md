# Hybrid and attention-fusion reproduction and artifacts

This guide connects the versioned implementation and scientific record to the
external inputs and local artifacts needed to run or verify an experiment.
Run commands from the repository root. The original classical and CNN methods
retain their [existing reproduction guide](REPRODUCIBILITY.md).

## Where to start

| Method or study | Versioned entry point |
|---|---|
| Original upstream hybrid reproduction | [Method, settings and commands](methods/hybrid_upstream_holdout_v1.md) |
| Template-token, readout and individual-beat studies | [Development guide and milestone index](../dev_plans/att_fusion/README.md) |
| Mean Beats plus original LightGBM | [Development comparison](../dev_plans/att_fusion/06b_pipeline_results.md) |
| Mean Beats full-data refit | [Accepted v2 execution and commands](../dev_plans/att_fusion/10_mean_beat_final_v2_results.md) |
| Updated LightGBM plus Mean Beats | [Frozen protocol](../dev_plans/att_fusion/11_updated_gbm_mean_beats.md) and [completed comparison](../dev_plans/att_fusion/12_updated_gbm_mean_beats_results.md) |

The original hybrid implementation is in
[`src/bp_monitor_hybrid/`](../src/bp_monitor_hybrid/); the exploration is in
[`src/bp_monitor_att_fusion/`](../src/bp_monitor_att_fusion/). Their tests remain
separate from the original `tests/` directory. Named commands live in
[`scripts/`](../scripts/). Detailed milestone records specify which commands
train models, replay saved models, or only combine saved predictions.

Development uses the frozen 720 training subjects / 2,896 recordings and 180
validation subjects / 724 recordings. Final applications use all 900 labelled
subjects and 401 competition-test recordings. Validation results are
development-selection evidence; test BP labels are unavailable locally.
Historical unsuccessful attempts and superseded execution policies are retained
and labelled. Their presence does not make them accepted final results.

## Environment and official inputs

Use the shared `bp-monitor` environment. The exact installed versions used for
the hybrid studies are recorded in
[`requirements.bp-monitor.hybrid.lock.txt`](../requirements.bp-monitor.hybrid.lock.txt).
The baseline and classical snapshots remain separate historical records.
These include Linux/CUDA packages and describe the tested workstation; they are
not platform-independent installation recipes. The base package definition
alone does not install every neural-model dependency.

Obtain the official competition download, including `Data_Loader.py` and
`Sample_Submission.csv`, as described in the
[input acquisition instructions](REPRODUCIBILITY.md#obtain-and-verify-external-inputs).
The normal data root is `data/bhi-2026-data-challenge-competition-track1/`.
Verify external inputs against the committed inventory before extraction or
training. The original hybrid CLI accepts `--data-root` for relocated official
inputs; consult the method's documented commands for other path overrides.

The original upstream reference source is pinned to commit
`f6b0c58c47bd7a958dab013472b2908128d65020`. Its unmodified files and hashes are
listed in the [snapshot manifest](../src/bp_monitor_hybrid/upstream/manifest.json).
Keep its [source notice](../src/bp_monitor_hybrid/upstream/NOTICE.md) and the
[attention-fusion adaptation notice](../src/bp_monitor_att_fusion/NOTICE.md).
The snapshot records that upstream supplied no license file. The separately
distributed competition loader and data are external inputs, not repository
contents.

## What Git preserves

Git preserves source and tests, frozen configurations and split assignments,
development protocols, method descriptions, aggregate results, acceptance
receipts, environment snapshots and attribution. Numerical conclusions for the
new studies can be read in the linked milestone documents without downloading
model checkpoints or raw data.

The following trees remain excluded by `.gitignore`:

| Local tree | Contents |
|---|---|
| `data/` | Competition downloads, labels, extracted features/templates/beats and prepared inputs |
| `results/` | Fitted models, predictions, submissions, execution state and detailed verification outputs |
| `reports/track1/` | Full generated reports and figures, including diagnostic examples |
| `runs/` | Historical supplied-baseline artifacts |

A Git clone therefore is **not a backup of the trained models or submissions**.
Back up needed artifact directories separately, retaining their manifests and
relative layout. Restoring a saved experiment requires all referenced artifacts
and matching checksums. Otherwise, perform a new extraction/training run under
a new identity; do not assign newly generated files a historical fingerprint.

Some historical Markdown links and JSON references point into these ignored
trees or contain the original workstation's absolute paths. Those targets are
local artifact references, not files available from GitHub. Frozen protocols,
configurations and receipts are checksum-bound; leave their bytes unchanged.
Use supported command-line relocation options and new documentation to explain
locations instead of rewriting historical provenance.

The historical preservation inventories also cover documentation such as the
root `README.md`. This publication update adds README navigation; it does not
change scientific code, frozen configurations or completed experiment files.
To repeat an old verifier's full preservation audit, use a separate verification
checkout with the exact historical file contents. For the accepted studies in
this commit, the prior root README is available at commit `d348965`; restore
those README bytes in that separate checkout alongside the required artifacts.
Do not rewrite a historical checksum receipt to make a newer README pass.

## Updated-LightGBM saved-prediction baseline

This baseline reuses archived predictions rather than training the updated
LightGBM model. In addition to this repository, it needs the upstream archive
`best_submission_LB0.10650_20261016` from
[`Ninja-FL/Hybrid-model-BP`](https://github.com/Ninja-FL/Hybrid-model-BP/tree/7b19de2d7416fbb5b92e6c7b49d3d4821b264049/best_submission_LB0.10650_20261016)
at commit `7b19de2d7416fbb5b92e6c7b49d3d4821b264049`, plus the accepted local
M6 development and final-v2 prediction artifacts named in the
[frozen configuration](../configs/methods/att_fusion/updated_gbm_mean_beats_v1.yaml).

Restore those project artifacts at their recorded repository-relative paths.
The upstream archive can be placed elsewhere with `--upstream-root`; this
option changes its location without changing the expected source-file hashes.
For example, after restoring the required artifacts:

```bash
python scripts/run_track1_att_fusion_updated_gbm_mean_beats.py \
  --config configs/methods/att_fusion/updated_gbm_mean_beats_v1.yaml \
  --upstream-root /path/to/Hybrid-model-BP/best_submission_LB0.10650_20261016 \
  --output results/track1/att_fusion/updated_gbm_mean_beats_v1/NEW_RUN_ID
```

Choose a fresh output directory. The independent verifier accepts the same
upstream relocation option; the [completed record](../dev_plans/att_fusion/12_updated_gbm_mean_beats_results.md)
documents verification and reporting commands. Restoring only the Git checkout
does not provide the prediction arrays or prove the original fitted models.
This baseline is not a reloadable updated-LightGBM model bundle for new data.

The imported age-feature construction uses validation/test signals and ages as
well as training data, and the 1.7 high-BP factor has an upstream
leaderboard-informed origin. The protocol and report retain these limitations.

## Verification without launching an experiment

The last accepted test run on 19 October 2026 passed **840 tests**: 118 original,
52 hybrid and 670 attention-fusion tests. Its evidence is referenced by the
[latest acceptance record](methods/att_fusion/updated_gbm_mean_beats_v1.results.json).
These are existing experimental checks, not a claim that this documentation
commit reran the tests or fits.

To run the three suites later in the shared environment while keeping GPUs
hidden from the test processes:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -q
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s src/bp_monitor_hybrid/tests -q
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s src/bp_monitor_att_fusion/tests -q
```

Tests include small correctness fits and consume CPU resources. Full experiment
verification additionally needs its external inputs and saved artifacts; it is
distinct from running these suites. Use each milestone's verifier and a fresh
verification output directory. Production extraction, training, inference and
submission generation are separate explicit operations. No upload is performed
by the documented submission-generation workflows.
