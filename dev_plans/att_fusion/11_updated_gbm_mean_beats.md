# Updated upstream LightGBM plus Mean Beats — frozen comparison protocol

Frozen on 2026-10-19 **before computing this candidate's blend weights or
comparison scores**. Method identifier: `updated_gbm_mean_beats_v1`.
This is the user-authorized saved-prediction baseline. Implementation and
execution status belong in the [results record](12_updated_gbm_mean_beats_results.md)
and the [living guide](README.md); this protocol remains unchanged after freezing.

## Purpose and scope

Combine the updated upstream LightGBM predictions with our accepted Mean Beats
predictions, without reproducing or refitting LightGBM, rerunning neural
inference, extracting raw signals, or changing historical implementations.
There are **zero new model fits and zero optimizer updates**. New arithmetic
fits only the specified round calibration from saved training targets and
selects a blend weight on validation.

The upstream source is the local clone at commit
`7b19de2d7416fbb5b92e6c7b49d3d4821b264049`, specifically
`best_submission_LB0.10650_20261016`. The archived arrays, feature/identity table,
split, source files and published CSVs are pinned individually in the
[configuration](../../configs/methods/att_fusion/updated_gbm_mean_beats_v1.yaml).
The original reproduction remains pinned to
`f6b0c58c47bd7a958dab013472b2908128d65020`.

## Inputs and partitions

| Input | Development | Competition-test application |
|---|---|---|
| Updated upstream LightGBM | Archived `preds/gbm_val.npy` | Archived `preds/gbm_test.npy` |
| Updated upstream FusionNet | Archived `preds/fusion_val.npy` | Archived `preds/fusion_test.npy` |
| Original LightGBM | Accepted M6 `inputs.npz`, `gbm` | Accepted final v2 `test_predictions.npz`, `gbm` |
| Mean Beats | Accepted M6 `inputs.npz`, `candidate_nn` | Accepted final v2 `test_predictions.npz`, `neural` |

Use full-precision raw recording predictions in `[SBP, DBP]` order. Never blend
rounded submissions or already postprocessed predictions. The Mean Beats
development ensemble uses the saved best-validation checkpoints of seeds
0/1/2 at epochs 11/23/9. Its accepted final ensemble uses seeds 1000–1004,
11 fixed epochs per seed, from the original 32-epoch schedule. These historical
choices remain fixed; this experiment does not select checkpoints or duration.

Read the exact frozen project manifest: 720 training subjects / 2,896 records,
180 validation subjects / 724 records. The archived upstream manifest must
agree exactly. Match recording IDs, subjects, rounds and training/validation
targets against accepted project artifacts. Bind the ID-less upstream arrays
to the archived feature table and the ordering used by its source scripts.
Require unique IDs and finite two-output predictions. Confirm the official
test order: 100 subjects / 401 records. No test BP labels are available.

## Three comparison arms

| Identifier | Tree component | Neural component |
|---|---|---|
| `original_gbm_mean_beats` | Original saved LightGBM | Mean Beats |
| `updated_gbm_fusion` | Updated archived LightGBM | Updated archived FusionNet |
| `updated_gbm_mean_beats` | Updated archived LightGBM | Mean Beats |

Reselect the blend weight for **all three arms using the identical rule below**.
Historical M6 weights and scores remain historical; do not silently treat them
as scores under this revised selection rule. The primary comparison replaces
FusionNet within the updated tree pipeline; the secondary comparison replaces
the trees within the Mean Beats pipeline. These are comparisons of saved
pipelines with different training and selection histories, not controlled
architecture-only experiments.

## Selection, calibration and test application

1. For each arm, consider neural shares `0.0, 0.1, …, 1.0` using the upstream
   `numpy.arange(0, 1.01, 0.1)` grid. One share is used for both BP outputs.
   Raw blend = `(1 - alpha) * LightGBM + alpha * neural`.
2. Fully average each candidate within each validation subject.
3. Apply upstream recording-round corrections estimated **only from the 720
   training subjects**: median deviations from training subjects' target means,
   followed by centering the applicable offsets within each recipient subject.
4. Select the minimum `0.6 * SBP MAE + 0.4 * DBP MAE` **after averaging and round
   correction, before any high-BP stretch**. Require improvement greater than
   `1e-9`; otherwise retain the smaller neural share.
5. Freeze each arm's selected share. Recompute only round offsets and target
   medians on all 900 labelled subjects / 3,620 records for test application.
   The saved test model predictions already come from final model fits; no
   refitting or further weight selection occurs here.
6. Produce standard corrected predictions and two separate alternatives:
   for target median `m` and corrected prediction `p`, use `p` when `p <= m`,
   otherwise `m + k * (p - m)`, with fixed `k = 1.3` and `k = 1.7`.
   Development medians use only the 720 training subjects; test medians use
   all 900 labelled subjects. Neither alternative enters blend selection.

The factor 1.7 is inherited from the upstream submission selected using public
leaderboard feedback; it is not a newly tuned value or an independent test
choice. This run uses no new leaderboard feedback and uploads nothing.

## Reporting and uncertainty

Report SBP MAE, DBP MAE and weighted MAE for all three arms at nine stages:
`gbm_raw`, `fusion_raw`, `blend_raw`, `gbm_subject_average`,
`fusion_subject_average`, `blend_subject_average`, `blend_round_corrected`,
`blend_high_bp_1_3`, and `blend_high_bp_1_7`. Here `fusion` denotes the arm's
neural component, including Mean Beats where applicable. Save all 11 selection
scores per arm, unrounded arrays, selected weights and fitted calibration.

Primary contrast: candidate minus `updated_gbm_fusion`, at
`blend_round_corrected`. Secondary contrast: candidate minus
`original_gbm_mean_beats`, at that same stage. Negative differences favour
the candidate. Use 10,000 paired bootstrap draws of the 180 validation subjects,
seed **20261019**, retaining all recordings and their multiplicity per sampled
subject. Use the same draws for both contrasts and all three metrics. Report
percentile 95% intervals; these are conditional on the fitted models and chosen
weights and do not include selection uncertainty. All other stage differences
are descriptive. No automatic promotion or additional search follows a result.

All validation results are **development-selection evidence**. Mean Beats
checkpoint selection and earlier development decisions used this validation
set. Test prediction distributions and submission validity are not test scores.
No inference about individual-beat mechanisms follows from this pipeline swap.

## Upstream provenance limits

The updated tree features include an auxiliary vascular-age model cross-fitted
across all 1,000 subjects, using signals and age information from development
validation and competition test as well as training subjects. Its BP regressors
use the prescribed labelled BP training partitions, but the whole feature
pipeline is not fitted exclusively on our 720 development subjects. Reusing
the archived predictions preserves that transductive upstream feature policy.
Do not describe it as a strict train-only reproduction or proof that LightGBM
alone achieved the reported leaderboard score.

The upstream archive supplies prediction arrays and source, not a complete
fitted tree-model bundle. This baseline can reproduce its combination from the
frozen arrays; independently regenerating the updated LightGBM predictions on
new recordings is outside this experiment. It also preserves upstream neural
target-centering choices and training seeds rather than harmonizing them with
our neural training retrospectively.

## Isolation, verification and acceptance

Use the shared `bp-monitor` environment without installing or updating packages.
Create new source, configuration, result and report files in this method's
namespace. Only the living development guide may change among existing files.
A new preservation snapshot extends and verifies the historical snapshot.

The runner must reject corrupt/misaligned inputs and refuse to overwrite
completed outputs. Save source/configuration/environment/input identities,
calibration, scores, predictions, bootstrap draws and completion checksums.
Path relocation is permitted only for identical files. Verification must
independently reopen the pinned inputs, recompute selection/postprocessing and
bootstrap contrasts, and reproduce the archived updated FusionNet pipeline's
three submission CSVs as a reference check. Saved-file checksums protect input
artifacts; optional repeated extraction or tensor-hash diagnostics are not part
of this workflow.

Run meaningful separate tests for selection ordering and ties, calibration,
identity alignment, corrupt input and overwrite rejection, then the existing
original, hybrid and attention-fusion suites. Independently verify all three
new candidate CSVs: `sub_blend.csv`, `sub_blend_aami.csv` and
`sub_blend_stretch_k1_7.csv`, each with 401 official IDs in order, finite values,
and SBP greater than DBP. Inspect report plots and verify protected historical
files and installed package versions after execution.

Acceptance is an implemented, repeatable saved-prediction baseline with an
honest comparison, three local submissions and a provenance-backed report.
Improvement over a reference is not a condition of acceptance.
