# M6 — Mean-beat hybrid development comparison

| Field | Frozen specification |
|---|---|
| Date | 2026-10-16 |
| Method | `m6_mean_beat_hybrid_v1` |
| Scope | Development comparison using saved predictions; no new model fitting |
| User decision | Replace the upstream neural component with the mean-beat best-checkpoint ensemble, reuse upstream LightGBM and postprocessing, and compare both pipelines |
| Training population | Existing frozen 720 subjects / 2,896 recordings |
| Validation population | Exact frozen 180 subjects / 724 recordings; retain all recordings |
| Configuration | [mean_beat_hybrid_v1.yaml](../../configs/methods/att_fusion/mean_beat_hybrid_v1.yaml) |
| Historical reference | [Upstream reproduction](../../docs/methods/hybrid_upstream_holdout_v1.md) |
| Candidate evidence | [Completed BS4](beat_sequence_v1/04_development_comparison.md) |

This protocol is frozen before computing the new blend-selection results.
Execution and outcomes belong in a separate results record. The living guide
may change status; completed BS4 and upstream artifacts remain unchanged.

## Question and two pipelines

Does substituting the selected mean-beat neural ensemble into the upstream
LightGBM blending and postprocessing recipe lower validation error for the
complete pipeline?

| Component | Original upstream pipeline | Mean-beat hybrid candidate |
|---|---|---|
| Neural model | Original four-branch attention FusionNet | BS4 B, `mean_beat_embeddings`, retaining the five context branches and adding a mean-pooled individual-beat branch |
| Neural seeds | 0, 1, 2 | 0, 1, 2 |
| Neural checkpoints | Fixed final epoch 8 | Previously selected best-validation epochs 11, 23, 9 |
| Prediction aggregation | Saved upstream three-seed/five-view ensemble | Float64 mean of the three saved five-view best-checkpoint predictions, as in BS4 |
| LightGBM | Existing upstream development seed-0 SBP/DBP pair | The exact same saved predictions |
| Blend selection | Reproduce its existing eleven-candidate selection | Apply the same eleven-candidate procedure once |
| Postprocessing | Existing training-derived calibration | The exact same calibration |

There are two declared pipelines, not a new neural model search. Do not add
final-epoch candidates, fixed-0.6 ablations, other BS4 arms, checkpoint reselection,
learning-rate searches or alternative calibration rules. The candidate's best
checkpoint policy is explicitly selected for this new pipeline study; BS4's
final-primary/best-secondary policy and conclusions are not rewritten.

The original neural model used eight fixed epochs on CPU; the candidate used
32 epochs on GPU, more parameters and validation-based checkpoint selection.
The candidate also followed earlier architecture and learning-rate exploration.
This is a practical pipeline comparison, not an isolated effect of retaining
beats, attention, architecture or training duration.

## Inputs and preservation

Read and checksum-verify the existing upstream development bundle, calibration,
selection, unrounded predictions and original targets; BS4's completed study,
report, selected-checkpoint bindings and accepted exact saved-model replay; and
the frozen split. Verify exact recording/target alignment and subject/round
identity before combining predictions. Original targets retain float64 precision.
Different subject-ID formatting may be normalized only through verified recording
identity, not an inferred row reorder or fuzzy match.

Verify calibration fitting IDs are exactly the frozen training IDs, with no
validation subjects included. Independently recompute its median round deviations
and target medians from the same training records. Reuse the accepted numerical
environment. Saved prediction reuse needs no waveform extraction, normalization
fit, model forward pass, optimizer update or new model checkpoint.

Preserve all historical scientific sources, configurations, manifests, caches,
reports, models, dependency snapshots and installed versions. The only historical
document edited is `dev_plans/att_fusion/README.md`. New code/configuration/tests
and outputs use their own names. The before snapshot protects 18,907 files and
63 installed distributions. Recheck preservation at completion.

Existing input/runtime and archived-file integrity incidents remain documented;
this study does not claim to diagnose or resolve them. A new checksum or identity
failure stops execution and retains evidence. Do not silently retry, replace
expected hashes or accept corrupted data. Any technical correction or exact
restoration needs a recorded cause/evidence review before a fresh execution.

## Blend selection and postprocessing

For each pipeline, form

`blend = (1 - alpha) * LightGBM + alpha * neural_ensemble`.

Evaluate exactly eleven shared SBP/DBP neural weights `0.0, 0.1, ..., 1.0`,
using the unchanged upstream numerical helper. For each weight:

1. Fully average blended predictions within each validation subject.
2. Compute recording-weighted `0.6 * SBP_MAE + 0.4 * DBP_MAE`.
3. Retain the smaller weight unless a candidate improves by more than `1e-9`.

Select before applying round correction or the high-BP stretch. Reproduce the
original upstream selected weight and historical outputs before interpreting
the candidate. Do not force its 0.6 neural weight onto the new pipeline.

Apply the existing per-round median-deviation offsets fitted only on training
labels. Center offsets over the available rounds within each recipient subject,
preserving that subject's mean prediction. Keep the predefined high-BP output
separate: multiply positive deviations above training target medians by 1.3.
The stretch and its medians are fixed and do not enter weight selection.

## Endpoints, uncertainty and seed diagnostics

The **primary endpoint** is candidate minus upstream recording-weighted MAE
after subject averaging and round correction (`blend_round_corrected`). Lower
is better. Report the numerical difference and its pointwise 95% interval;
there is no automatic promotion or new equivalence/noninferiority margin.

Report SBP, DBP and weighted MAE for all eight unchanged pipeline outputs:

- `gbm_raw`, `fusion_raw`, `blend_raw`;
- `gbm_subject_average`, `fusion_subject_average`, `blend_subject_average`;
- `blend_round_corrected`, `blend_high_bp`.

Compute six paired candidate-minus-upstream contrasts, excluding the two
identical LightGBM-only outputs. Only `blend_round_corrected` weighted MAE is
primary; neural-only, intermediate-stage, target-specific and high-BP results
are secondary/descriptive and cannot replace the primary endpoint.

Use 10,000 whole-subject bootstrap draws, `numpy.default_rng(20261012)`, from
sorted distinct validation subject IDs. Share draws across all stages/targets.
Each sampled subject contributes every recording with multiplicity; MAE remains
recording-weighted. Use linear 2.5th/97.5th percentiles. Hold fitted models,
checkpoint selections, blend weights, subject averages and calibration fixed
inside resampling. Do not reselect weights on bootstrap samples. Intervals are
conditional and pointwise, without multiple-comparison adjustment or accounting
for training-seed/selection uncertainty.

For each seed, also report both pipelines' stage metrics and differences,
using that pipeline's **ensemble-selected weight** for every seed. Do not tune
separate per-seed weights. These diagnostics describe optimization variability;
three seeds are not independent validation cohorts. Ensemble scores average
predictions before MAE, rather than averaging seed MAEs.

All results are **development-selection evidence** on repeatedly used validation
subjects. The candidate's checkpoint selection and this blend selection both
use their labels. No result is an unbiased test estimate or a causal claim
about physiological information.

## Outputs and verification

Use separate result/report namespaces under `att_fusion/m6_mean_beat_hybrid_v1/`.
Persist resolved configuration, source/environment/input identities, both
eleven-candidate score tables, selected weights, calibration, all unrounded
per-seed/ensemble stage predictions with exact IDs, metrics, bootstrap arrays,
plots, report and sealed output manifests. Refuse to overwrite completed output.
An incomplete attempt is retained; a corrected rerun uses a new output directory.

An independent verifier must reconstruct grouping, selection, calibration,
postprocessing, metrics and bootstrap calculations without using the new
analysis calculations. Check identical original arrays exactly and allow at
most `1e-12` absolute/relative tolerance for independently ordered float64
reductions. Reproduce the historical upstream results from its saved inputs.
Verify source/configuration/target identities, output checksums, label-free
postprocessing, per-seed weight consistency and historical preservation.

Tests cover grouping and incomplete rounds, selection order/ties, fixed high-BP
behavior, training-only calibration, shuffled/mismatched identities, corrupt
artifacts, invalid arrays and completed-output refusal as appropriate to the
new interfaces. Run the original, hybrid and isolated attention-fusion suites
in the shared environment. Visually inspect the exported scientific figures.

## Boundary with final application

This delivers only the M6 development integration comparison. It creates no
new model fits, competition-test predictions or submission files and uploads
nothing. All-900-subject refitting remains deferred. Its final ensemble seeds,
training durations, preprocessing/refit policy and saved-bundle interfaces must
be explicitly frozen later; the current best epochs do not automatically
define a full-data five-seed training recipe.
