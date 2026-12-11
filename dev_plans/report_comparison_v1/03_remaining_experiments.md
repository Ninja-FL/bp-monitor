# Remaining experiments and report checklist

Recorded 2026-10-22. Governing document: [protocol v1](01_protocol.md).
Checked boxes below describe Phase 1 only. Unchecked work is planned, not run.
The [inventory](02_inventory.md) and machine-readable audit identify the inputs.

## Phase 1 — protocol and inventory (steps 1–2)

- [x] Record the user's three-family scope, three-seed policy, fixed classical
  stopping rule, neural checkpoint policy, raw selection and separate processing.
- [x] Pin the frozen split and verify the available upstream split membership.
- [x] Inventory nine classical configurations plus the median reference, ten
  neural architectures / sixteen conditions, and historical hybrid pipelines.
- [x] Locate accepted models, per-seed predictions, configs and verification
  evidence; check artifact existence and hashes without loading models.
- [x] Identify additional seeds, training-only updated features, baseline split
  coupling, missing prediction exports and historical reuse restrictions.
- [x] Record the ordered implementation tasks and completion criteria below.

## Phase 2 — classical methods (steps 3–4)

Implementation of step 4 precedes the final experiment execution in step 3.

| Task | Work | Completion criterion |
|---|---|---|
| P2.1 | Add a separate report-study runner/configuration and immutable run namespace | Frozen manifest consumed directly; feature schema, source hashes, seeds, no-early-stopping settings and intended fit counts recorded before fitting |
| P2.2 | Build the canonical shared-feature table and keyed ECG-shape additions | Full ID/metadata/target agreement; original shared values preserved; added columns and joined artifact hashed; no validation/test fitting |
| P2.3 | Implement training-only vascular-age features and subject-OOF SBP-to-DBP chaining | Auxiliary fitting populations and nested fold assignments auditable; models/states persisted; leakage and reload/inference checks pass |
| P2.4 | Recover C07 development seed 0 | Original cache, feature order, targets, parameters and saved predictions match; accepted model retained without retraining |
| P2.5 | Fit C01–C06 and C08/C09 at seeds 0/1/2; add C07 seeds 1/2 | All nine configurations have exactly three declared development seeds and all 724 predictions; C00 medians fitted on training only |
| P2.6 | Independently verify and assemble classical results | Saved-model replay, exact ID/target alignment, finite outputs, individual and ensemble metrics, three-seed inventory and source/fit-scope evidence |

Expected additional primary configuration-seed jobs: **26**, assuming C07 seed 0
passes reuse checks: 24 jobs for eight remaining configurations and two for C07.
These are not individual booster counts: the plan has **64 new BP regressors**
(46 ordinary and 18 chained/inner-fold) plus **78 age regressors** under the
protocol's nested cross-fitting, or **142 new LightGBM fits** in total. Count
all fits explicitly in the Phase 2 execution record. If reuse fails, preserve the
reason and declare one replacement C07 job (144 total fits); do not silently
change the count.

No additional hyperparameter, early-stopping, feature-idea or public-leaderboard
search is in this phase. Existing rounded ablation logs and the imported updated
five-seed predictions are historical references, not substitutes for these jobs.

## Phase 3 — DNN consolidation and raw hybrid (steps 5–6)

| Task | Work | Completion criterion |
|---|---|---|
| P3.1 | Separate CNN training seed from split membership in an additive runner/verifier | Split seed/membership remains 42/frozen; training seed independently controls model, batches and workers; historical seed-42 artifacts still verifiable |
| P3.2 | Train CNN seeds 43 and 44 | Exactly two additional 15-epoch runs with the supplied recipe, best and final checkpoints, histories and unrounded predictions; same 2,896/724 IDs |
| P3.3 | Export/verify all eligible neural predictions | Reuse N02–N10 accepted three-seed fits; align target order and IDs; verify historical selected checkpoints without changing their tie rules; recover missing final CNN prediction arrays by explicit replay |
| P3.4 | Produce the complete DNN condition table | Sixteen condition candidates; three-seed N01 ensemble; original fixed-primary rows retained; M5 reused controls counted once; final-epoch supplements separately labelled |
| P3.5 | Select classical and DNN components | C01–C09 and all eligible DNN conditions compared under the frozen raw metric and deterministic tie rule; record candidate scores and provenance |
| P3.6 | Evaluate the eleven raw blend weights | Shared SBP/DBP alpha selected on raw validation WMAE, including endpoints; save all candidate predictions/metrics and the chosen pair/alpha |
| P3.7 | Verify the new raw comparison | Recompute metrics/ensemble/blend arithmetic from saved arrays; retain a source-bound acceptance record before postprocessing |

The baseline's current `--seed` flag changes the split as well as training
randomness. **Do not obtain the extra seeds by running the old CLI with
`--seed 43` or `--seed 44`.** The existing baseline verifier also couples these
values, so both the additive runner and verification contract need attention.
The existing seed-42 model should reproduce its accepted validation predictions
before being combined with the two new seeds.

Fixed-checkpoint clean training errors, if included in the report, require
evaluation-mode inference. Some later DNN studies already saved these arrays;
reuse them after verification. The CNN and original FusionNet optimisation
histories are not substitutes. No new training is needed merely to export
missing predictions from an accepted checkpoint.

N02 remains the existing eight-epoch upstream architecture; its newer imported
run is not a new model variant to train. Historical best Mean Beats is a likely
candidate, not a preselected winner. No additional DNN architecture or LR search
is included. Model selection must wait for the complete required candidate set.

## Phase 4 — processing, analysis and writing (steps 7–8)

| Task | Work | Completion criterion |
|---|---|---|
| P4.1 | Apply the same subject-averaging and training-derived round-correction stages to both selected components and the hybrid | Frozen component pair and raw-selected alpha unchanged; single-record and multi-recording settings distinguished |
| P4.2 | Include fixed high-BP alternatives only as exploratory results | If shown, factors 1.3/1.7 and training-only medians; leaderboard provenance of 1.7 disclosed; no main-model reselection |
| P4.3 | Compute descriptive uncertainty and matched contrasts | Paired whole-subject bootstrap under the protocol; SBP/DBP/WMAE differences; conditional/pointwise interpretation; existing neural ablation primary analyses preserved |
| P4.4 | Build report tables and figures | Protocol/input table; classical ablations; all DNN conditions; selected models/raw blend; postprocessing stages; selected learning curves and error plots, all traceable to verified arrays |
| P4.5 | Write Methods, Results and Discussion | Methods follow the frozen protocol; distinguish local fits/imported/log-only evidence, input and tuning-budget differences, repeated validation use and missing independent test evidence |
| P4.6 | Final evidence and presentation audit | Every reported number traceable; IDs/denominators consistent; captions and units checked; all required runs and negative findings retained; document matches final verified results |

Methods can be drafted from Phase 1 while later experiments run. Full-data
refitting, deployment/iPhone conversion, competition uploads and independent
test acquisition are separate workstreams; they are not prerequisites for this
development report.

## Optional extensions, outside the required experiment count

- New attention-versus-concatenation, tab-only or branch-removal DNN experiments.
  A removed waveform branch is not necessarily a removed modality because
  tabular and ECG/timing branches also contain signal information.
- Separate leave-one-addition-out studies for vascular age, medication
  interactions and chaining. The required C07/C08/C09 comparison does not
  individually attribute the complete updated-model gain to all three changes.
- Recovery of historical feature-idea scripts missing from the upstream archive.
- Nested subject-level evaluation or an untouched external evaluation cohort.
- Exhaustive model-pair blending or a processed-objective selection study.

These extensions require separately named protocols and accounting. Their
absence does not block completion of the agreed report.
