# M6 — Mean Beats full-data refit and test submissions

Frozen 2026-10-16, before new extraction or model fitting. This is the final
application of the development-selected Mean Beats hybrid. It preserves the
upstream submission recipe and changes its neural component. It is not a new
validation experiment or a test-feedback search.

## Authorized recipe

The user requested full-labelled-data refitting and both standard and high-BP
test submissions, and explicitly selected five seeds trained for 11 epochs each
using the first 11 epochs of the original 32-epoch learning-rate schedule.

| Component | Fixed choice |
|---|---|
| Neural architecture | BS4 B, `mean_beat_embeddings`, unchanged encoders, five context paths and mean of individual joint ECG/PPG beat embeddings |
| Training population | All 900 labelled subjects / 3,620 recordings; original frozen training plus validation subjects |
| Test population | 100 competition-test subjects / 401 recordings, official submission IDs/order, no labels |
| Neural ensemble | Five fresh seeds 1000–1004, matching upstream final ensemble size |
| Training duration | 11 epochs per seed, the median of development best epochs 11/23/9, chosen before refitting |
| Learning-rate schedule | AdamW/OneCycle unchanged; max LR 0.002, 32-epoch cycle, stop after its first 11 epochs; do not compress cycle into 11 epochs |
| Updates | Batch size 64, 57 updates/epoch, 627 per seed, 3,135 total; schedule budget 1,824 per seed |
| Checkpoint | Fixed epoch 11; no validation checkpoint selection, no early stopping or new search |
| LightGBM | Reuse the exact five upstream full-data SBP/DBP pairs, seeds 0–4, and verified test predictions |
| Blend | Frozen development-selected 0.7 neural + 0.3 LightGBM, shared across SBP and DBP |
| Standard output | Blend, subject averaging, training-derived recording-round correction |
| High-BP output | Standard output plus the upstream fixed 1.3 stretch above full-training medians |

The selected duration is a prospective full-data recipe, not a claim that
11 epochs are optimal for every new seed or dataset size. Compared with the
original upstream submission, both methods use all labelled subjects and five
neural/five tree seeds with the same postprocessing. Architecture, learned
blend weight and neural training schedule differ; this is a comparison of the
completed pipelines, not an isolated architecture effect. Development scores
continue to describe their original development models.

## Data and preprocessing

Reuse the accepted guarded individual-beat cache for all 3,620 labelled
recordings and the immutable upstream cache containing full training and test
templates/features. Verify all source, input, identity, dependency, target and
file hashes. Add a separate test beat cache, using the unchanged BS1 extraction
definitions and D028 two-independently-loaded-input/two-exact-extraction guard.
Compare with the matching upstream test record under the original tolerances;
do not loosen gates. Retain every test recording, including unavailable beats.
Record failures and missingness explicitly. Identity/parity mismatches stop.

Fit context tabular/scalar preprocessing and target means using all labelled
rows, never test rows. Preserve sample-standard-deviation scaling, missingness
flags and target scale 12. Individual beat normalization remains per recording
over its complete quality-selected pool. Preserve K32 sampling, shared channel
alignment, training augmentations/dropout and deterministic inference sampling.

Keep historical development-only adapters unchanged. A new isolated adapter
may use their evaluation name internally for test tensors, while retaining the
public role `test`, original IDs and absence of target tensors. It must not make
test rows available to fitting, target centering, calibration or selection.

## Training, inference and postprocessing

Train jointly from fresh seeded initialization in deterministic float32 on the
RTX 4090 in the shared `bp-monitor` environment. Preserve optimizer, loss,
gradient clipping, stochastic input sampling and modality dropout. Record all
epoch losses, learning rates, steps, time and backend. Keep final and rolling
epoch-boundary recovery states, rather than every epoch's model file. No
validation partition remains after refitting; test predictions are produced
only from the final fixed checkpoint and cannot select settings.

Verify canonical sampled inputs before updates. Resume only checksum-verified
completed seeds or committed epoch states with matching inputs/source/recipe.
Stop and retain evidence on any new integrity mismatch. A subsequent recovery
requires a specific technical review; no automatic retry, hash substitution or
silent restoration. Account for discarded updates separately. Existing runtime
integrity causes remain unresolved; this stage does not claim to fix them.

For each seed, average the five standardized context-view predictions in
float32, then apply float32 target scale and training mean. Average the five
per-seed mmHg predictions in float64. Verify saved-model reload predictions
against the saved outputs. Reuse verified upstream five-seed full-data LightGBM
predictions in exact ID order, and verify their saved-model inference separately.

Use the unchanged upstream blending/postprocessing mathematics. Recompute
round median-deviation offsets and target medians on all labelled subjects,
checking equality with the accepted upstream final calibration. Center offsets
within each recipient test subject's available rounds. The high-BP alternative
is `p` below/equal to the target median `m`, otherwise `m + 1.3*(p-m)`.
No parameter is selected using test predictions, labels or leaderboard scores.

## Deliverables and acceptance

Use new `m6_mean_beat_final_v1` result/report/cache namespaces and isolated new
source files. The existing methods, completed M6 development analysis and all
historical artifacts remain unchanged; only the living development README is
updated. Snapshot and verify historical files and installed package versions.

Deliver a frozen configuration; input/test-extraction proofs; fitted
preprocessing and target transform; all five final neural models and histories;
the exact reused LightGBM bindings; per-view, per-seed and ensemble predictions;
all eight postprocessing stages; calibration; a reusable saved-pipeline
prediction command; unrounded CSV/NPZ outputs; report and independent acceptance.
Generate `sub_blend.csv` and `sub_blend_aami.csv` locally in the official three
columns and ID order, rounded to two decimals, with 401 unique rows, finite
values and SBP greater than DBP. Upload nothing.

Run isolated new tests and all original/hybrid/attention-fusion suites. Verify
training math and schedule prefix, no test labels/selection, full cohort
membership, deterministic sampling, saved-model replay, blend/calibration
arithmetic, exact CSV rounding and inventory, resume/overwrite safeguards and
historical preservation. Independent acceptance reconstructs preprocessing,
target transformation and postprocessing without the new pipeline calculations.
Report test prediction summaries only: test MAE is unavailable without labels.

Execution, incidents and outcomes go in a separate completion record; this
frozen specification is not rewritten to match results.
