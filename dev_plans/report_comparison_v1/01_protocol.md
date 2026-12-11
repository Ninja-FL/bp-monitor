# Three-family development report: comparison protocol v1

Status: agreed reporting protocol, recorded 2026-10-22 (Europe/London).
Study ID: `report_comparison_v1`. Phase 1 is documentation and artifact auditing;
it performs no model fitting, model forward passes, new checkpoint selection or
new blend optimisation. Existing results were already examined before this
protocol: only the remaining experiments and analyses are prospectively fixed.

## Purpose and estimand

Compare classical feature-based methods, DNN methods and their hybrid on the
same development subjects. This is a comparison of available model pipelines,
not an isolated test of architecture: inputs, training duration, optimisation
and historical tuning budgets differ. Preserve the primary endpoints of the
earlier matched ablation studies alongside this report's selected-pipeline view.

The user agreed to three-seed main ensembles, existing completed DNN variants,
fixed upstream tree training lengths, validation-selected neural checkpoints
where available, raw-output model/blend selection, and separate postprocessing.
Independent test or clinical-generalisation claims are outside this study.

## Population, alignment and primary endpoint

- Use the exact [frozen manifest](../../reproducibility/track1/subject_holdout_80_20_seed42.json):
  720 training subjects / 2,896 recordings and 180 validation subjects / 724
  recordings. Its SHA-256 is
  `57a84f3927aee0e4c241b004d5d0c4a0204844b65714d0c1ee81b498560d267a`.
- Split seed 42 describes membership, not a requirement to use training seed 42.
  No new random split, subject crossover, recording omission, or validation
  denominator change is allowed. Retain missing-signal cases with each method's
  declared handling. Report coverage separately.
- Join artifacts by unique recording ID, verify subject membership and reference
  targets, then reorder to the manifest. An equal row count is insufficient.
- Standard report/prediction target order is `[SBP, DBP]`, in mmHg. The supplied
  CNN stores `[DBP, SBP]` internally; convert explicitly, with named columns.
- Primary endpoint is raw recording-weighted
  `WMAE = 0.6 * MAE_SBP + 0.4 * MAE_DBP` on all 724 validation recordings.
  Report the two component MAEs as well. Calculate from unrounded predictions;
  round only display tables (normally four decimals).
- Convert each seed's unrounded mmHg predictions to float64, average equally
  across the three declared seeds in ascending seed order, then calculate MAE
  in float64. Preserve each model's historical inference/view-averaging
  arithmetic; standardise ensemble accumulation, not its forward pass.
  Do not average seed MAEs and call that ensemble MAE. Also report per-seed
  errors and their descriptive spread. Recompute the new main-table aggregates
  from per-seed arrays: some historical ensembles used float32 accumulation and
  their archived aggregate scores may differ slightly. Keep those scores intact.
- Full-900-subject refits, competition-test predictions, leaderboard results and
  model-transfer bundles cannot supply development-validation rows.

## Fitted transformations and feature provenance

Population-level imputation, standardisation, target centring, learned feature
generation and postprocessing calibration must fit only the development
training partition. Per-record deterministic signal processing may process
each validation recording independently. The old preprocessing states remain
attached to their accepted models. Never recompute them using all labelled data.

For the classical comparison, use the accepted original extraction's shared
feature values for all configurations. For C08/C09, join the ten ECG-shape
columns from the frozen updated upstream cache by recording ID. Require matching
metadata/targets, exact feature names/order and full ID coverage. The two caches
have small shared-value precision differences, so silently substituting the
updated CSV would prevent exact reuse of original C07 seed 0. Pin both sources
and the joined output; do not merge their shared numeric values. This is an
explicit feature-source choice in the adapted comparison, not byte-identical
reproduction of the author's updated predictions.

For updated C09, fit the vascular-age transformation inside development training
only. Make five-fold subject-out-of-fold age predictions for training features
(fold seed 7, age learner seed 0); additionally fit one age model on all 720
training subjects for validation features. No validation/test
signals or demographic ages may enter age-model fitting. The age target is
demographic age, not BP; its availability does not exempt it from the split.

For SBP-to-DBP chaining, DBP training inputs must use subject-out-of-fold SBP
predictions within the 720 training subjects. Fit learned feature transforms
inside each relevant inner training fold as well; avoid fitting an age feature
on an inner held-out subject before claiming a wholly out-of-fold SBP pipeline.
Use four SBP folds per main seed, with fold seed `100 + main seed`. Within each
fold, construct five-fold OOF age features on that fold's training subjects
(age-fold seed 7), and fit an additional age model on all of those subjects for
the inner held-out predictions. Save the actual fold assignments before fitting.
This requires six top-level age fits (shared across the three main seeds) plus
`3 * 4 * 6 = 72` inner age fits: **78 age fits**. Do not share inner fitted states
between different populations. Save every auxiliary and final model. Reference SBP
must never be supplied as the validation DBP input.

The existing author arrays used vascular-age fitting across all 1,000 subjects;
they remain historical/transductive references, ineligible for main selection.
The imported FusionNet also retains full-900 target constants. Use the local
training-only FusionNet reproduction for the main report.

## Classical configurations and stopping rule

All nine configurations are LightGBM variants of the upstream method. The
earlier local Ridge/SVR/core-feature search is background, not part of this
agreed upstream comparison. The metadata group contains age, sex, height,
weight, BMI, medication history/today/type and recording round; do not label it
as age/sex-only demographics. The signals-only arm retains round metadata.

| ID | Predictors | Count before chaining |
|---|---|---:|
| C00 | Training SBP and DBP medians, constant predictor | 0 |
| C01 | Metadata | 9 |
| C02 | PPG + ECG + accelerometry + recording round | 153 |
| C03 | Metadata + PPG | 125 |
| C04 | Metadata + ECG | 37 |
| C05 | Metadata + accelerometry | 17 |
| C06 | Metadata + PPG + ECG | 153 |
| C07 | All original features | 161 |
| C08 | All original features + ECG shape | 171 |
| C09 | C08 + vascular-age gap + medication interactions; SBP-to-DBP chain | 175 |

C09 adds predicted SBP as a further input to its DBP regressor. Preserve the
fixed upstream Huber recipe: 500 boosting iterations, learning rate 0.03,
eight leaves, minimum leaf size 40, row subsampling 0.8, column subsampling 0.5
and L2 regularisation 5; no validation early stopping. Auxiliary age models use
400 iterations and their archived L2 recipe. Any change requires an explicit
protocol amendment before affected runs, not an unreported tuning search.

C01–C09 use training seeds `[0, 1, 2]`. C00 is deterministic and is reported as
a reference, not a contender for selecting the classical hybrid component.
Retain C07 seed 0 only after confirming identical original inputs, parameters
and saved-model replay. Its existing five-seed *full-data* ensemble is not a
source of development seeds 1/2. The imported updated five-seed ensemble cannot
be reduced to a three-seed ensemble because its component predictions are absent.

## DNN scope, conditions and checkpoint policy

Ten architecture variants form the fixed candidate scope. Existing learning-rate
and duration conditions are candidate recipes, not additional architectures.

| ID | Architecture | Eligible existing conditions | Main checkpoint policy |
|---|---|---|---|
| N01 | Supplied raw-signal CNN–BiLSTM | 15 epochs, LR 0.001 | Best validation epoch per seed |
| N02 | Local upstream four-branch attention FusionNet | 8 epochs, LR 0.002 | Fixed epoch 8 |
| N03 | Matched global tokens, CLS + global summaries | 8 epochs at LR 0.002; 32 epochs at LR 0.002/0.004/0.008 | Fixed 8; best per seed for each 32-epoch condition |
| N04 | Temporal patch tokens, CLS + global summaries | Same condition grid as N03 | Same as N03 |
| N05 | Global tokens, CLS-only readout | 32 epochs, LR 0.002 | Best validation epoch per seed |
| N06 | Temporal patch tokens, CLS-only readout | 32 epochs, LR 0.002 | Best validation epoch per seed |
| N07 | Individual-beat study A: average waveform | 32 epochs, LR 0.002 | Best validation epoch per seed |
| N08 | Individual-beat study B: mean beat embeddings | Same | Same |
| N09 | Individual-beat study C: unordered beat attention | Same | Same |
| N10 | Individual-beat study D: timed beat attention | Same | Same |

There are 16 condition candidates, before supplementary final-epoch rows.
The M5 CLS-plus-global controls reuse M4-extra LR-0.002 fits; count them once.
The author's newer FusionNet run is not an eleventh architecture. No additional
concatenation/branch-removal or new LR/epoch search is required by this protocol.

Use seeds `[0, 1, 2]` for N02–N10 and `[42, 43, 44]` for N01 to retain the
accepted CNN seed 42. Equal seed counts do not mean identical random initial
states across architectures. A future baseline runner must separate training
seed from fixed split membership: the existing `--seed` changes both.

Preserve historical selected checkpoints and their recorded tie conventions.
For the new CNN seeds, retain the existing strict score-improvement rule
(zero tolerance; exact ties keep the earlier epoch). The 32-epoch engines
require an improvement exceeding `1e-9`; preserve that historical rule.
Do not optimise an ensemble by searching combinations of
different seeds' checkpoints or by selecting only favourable seeds. Confirm
saved choices from the original metrics/histories. Fixed-only N02 and 8-epoch
M4 remain eligible fixed-checkpoint candidates in the sixteen-condition pool;
invent no best-epoch score for them. Unlike C00, they participate in selection.

Report each selected condition alongside its final-epoch result where available.
The original M4/M4-extra/M5/BS4 fixed-final-epoch primary comparisons remain
primary in their own ablation tables. In particular, N08's secondary selected
result does not replace its unfavourable original fixed-final-epoch contrast.

## Model and blend selection

1. Compare the three-seed C01–C09 raw validation ensembles and select the lowest
   WMAE. C00 remains a reference. Do not predeclare C09 the winner.
2. Compare the 16 eligible DNN condition ensembles under the checkpoint rules
   above. Show all conditions, and identify the best condition per architecture
   and the best overall DNN. Do not predeclare Mean Beats the winner.
3. Treat WMAEs within `1e-9` mmHg as ties to the minimum. Resolve family ties by
   ascending C/N ID, then ascending condition ID from the inventory. This is a
   deterministic reporting rule, not evidence of a meaningful difference.
4. For the selected pair, evaluate
   `p(alpha) = (1-alpha) * p_classical + alpha * p_DNN`,
   with shared SBP/DBP alpha in `[0.0, 0.1, ..., 1.0]`. Select by the same raw
   validation WMAE; a tied minimum selects the lower alpha. Retain all candidates
   and their unrounded predictions. Endpoints are valid outcomes; do not force
   an interior blend or claim improvement if the optimum is a standalone model.
5. Freeze the selected pair and alpha before postprocessing. This is the hybrid
   of the best individual components, not an exhaustive search for the best
   complementary pair. Historical alphas 0.6/0.7/0.8/0.3/0.5 used other selection
   rules and must not be inherited as the new raw-selected alpha.

## Postprocessing and reporting analyses (Phase 4)

Apply identical compatible stages to the selected classical model, selected
DNN and raw-selected hybrid: raw; within-subject averaging; and averaging plus
training-derived round correction. Preserve the same model pair and alpha
through all stages. Subject averaging uses other recordings from the same
participant; it is a separate multi-recording prediction setting, not a direct
single-record output. Estimate round offsets and target medians from training
subjects only. No validation labels enter those fitted offsets.

Fixed high-BP stretch factors 1.3 and 1.7, if included, are exploratory rows after
the standard corrected pipeline. They do not select the main model or alpha.
Label 1.7's upstream public-leaderboard provenance; neither factor provides
clinical-standard compliance or a measured competition-test score.

For descriptive uncertainty use 10,000 paired whole-subject bootstrap draws,
seed `20261022`, sorted validation subjects, retaining every recording and
sampled multiplicity. Reuse draws across comparisons. Compute percentile 95%
intervals (linear 2.5th/97.5th percentiles) for errors and paired differences.
Minimum planned contrasts: hybrid minus each selected component at the same
stage; averaging minus raw; round correction minus averaging; C09 minus C07/C08.
Report SBP, DBP and weighted differences. Original matched neural ablations
retain their own frozen analysis and archived intervals.

These are conditional, pointwise development intervals with models/checkpoints/
weights fixed, not selection-adjusted or training-uncertainty intervals. Avoid
confirmatory significance or general superiority claims. Repeated use of this
validation set is a limitation even when the subject split is perfectly obeyed.
An independent cohort or nested subject-level evaluation is optional future work.

If reporting training error, recompute fixed-checkpoint evaluation-mode errors
on the training partition. Optimiser-time augmented/dropout losses are learning
diagnostics, not equivalent training MAE. For C09, use the full-720 age predictor
and final SBP-to-DBP inference chain even when scoring training rows; cached OOF
age/SBP construction features are separate diagnostics, not fitted-pipeline
training inference. For any training-stage pipeline
comparison use the same frozen validation-selected alpha; never retune on train.

## Deliverables and preservation

Save configurations, ordered feature schemas, model/preprocessing/auxiliary
states, split and source digests, per-seed unrounded predictions with IDs,
ensemble predictions, metrics, checkpoint/condition choices and replay evidence.
Do not commit individual reference targets, patient-level arrays or model
binaries into these planning documents. Record their local paths and hashes.

Write new experiments into fresh namespaces. Preserve historical source,
configs, predictions, acceptance records, primary interpretations and incomplete
run evidence. A successful historical verification is evidence of that run;
Phase 1's path/hash checks are not a fresh forward-pass reproduction.

Use the existing `bp-monitor` environment for the planned experiments, record
its actual packages/backend in each new run, and check compatibility with the
accepted source/environment identities before reusing models. No package
upgrade is part of this protocol. The inventory records the original tree
environment and each neural run's configuration; equal seed counts do not
erase backend or optimisation differences.

Phase 1 completes with this protocol, the [inventory](02_inventory.md),
[remaining-experiment checklist](03_remaining_experiments.md), machine-readable
artifact audit and working navigation links. Phases 2–4 remain unexecuted by
this phase. Any later protocol amendment must state its timing, reason and
effect on reuse or selection before running the affected new experiment.
