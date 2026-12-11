# Three-family development report — Phase 1

**Status: Phase 1 complete; verification passed.**

Phase 1 (steps 1–2) records the agreed protocol and audits reusable evidence for
the classical ML, DNN and hybrid comparison. Date: **2026-10-22**, Europe/London.
No model fitting, forward passes, new checkpoint choices or new blend search
are part of this phase. Phases 2–4 remain pending.

| Document | Purpose |
|---|---|
| [Comparison protocol](01_protocol.md) | Population, methods, feature fitting, seeds, checkpoints, model/blend selection and reporting rules |
| [Experiment inventory](02_inventory.md) | Human-readable method/status tables and links to accepted evidence |
| [Remaining experiments](03_remaining_experiments.md) | Ordered tasks, dependencies and completion criteria for Phases 2–4 |
| [Machine-readable inventory](inventory.json) | Exact model/configuration/prediction/acceptance locations, policies and historical metrics |
| [Artifact audit](artifact_audit.json) | Source identities, split checks, checked artifact hashes and scope of verification |
| [Phase 1 verification](verification.json) | Documentation, inventory and preservation checks performed at completion |

The report uses the fixed 720/180-subject split, training-only fitted
transformations and raw recording-level weighted MAE. Main stochastic results
target three-seed ensembles. Classical models retain fixed upstream iteration
counts; DNNs use saved selected checkpoints where available and explicit
fixed-checkpoint references otherwise. Earlier studies retain their original
primary analyses. Postprocessing is assessed after raw model/blend selection.

The main remaining work is a training-only reproduction of the updated tree
pipeline and upstream ablations, completion of missing classical/CNN seeds,
then selection and recomputation of the raw hybrid. Most accepted neural fits
can be reused. The existing updated-tree blend is a historical saved-prediction
result, not the new report's completed main comparison.

Two implementation prerequisites are explicit: the CNN runner must decouple
training seeds from split membership; classical feature sources must preserve
the original cache values while adding ECG-shape features by ID. The inventory
records these findings rather than silently changing historical artifacts.

This is a development-selection report. The validation set has already informed
methods, checkpoints and blend choices. A common split and confidence intervals
do not convert it into an independent test estimate.

Completion checks passed: 26 metadata/documentation checks, 38 local Markdown
links, 602 existing artifact file hashes and nine expected absent-file checks.
The artifact inventory covers ten classical rows (including the median
reference), ten neural architectures / sixteen conditions, and historical
hybrid evidence. The next implementation stage is Phase 2 in the checklist.
