# M6 — Mean Beats v2 execution record

Status: **complete and independently verified**. Updated 2026-10-16.
All five fresh neural fits, separate saved-model prediction replay and both
401-row submissions are complete. The original and hybrid methods, historical
artifacts and installed package versions are unchanged. No files were uploaded.

## Scope and policy

The user authorized [D045's execution revision](09_training_diagnostics_separation.md):
separate optional numerical repeatability diagnostics from ordinary training,
while retaining artifact checksums, IDs/target alignment, schema/masks and
finite-value checks. A completed epoch's recovery state is committed before
clean training monitoring. The model, inputs, sampling, augmentations, loss,
optimizer and scientific recipe remain unchanged.

This is a fresh five-model application under one execution policy, not a resume
or merge of the interrupted v1 neural fits. BS1–BS4, the completed M6 development
comparison and original upstream submissions remain historical results. V1's
stopped run and evidence remain in [its execution record](08_mean_beat_final_results.md).
No claim is made that the underlying cause of earlier numerical discrepancies
or native crashes has been identified or fixed.

## Frozen application

| Item | Choice |
|---|---|
| Model | BS4 B, `mean_beat_embeddings`; unchanged five context branches and joint ECG/PPG beat encoder with masked mean pooling |
| Training | All 900 labelled subjects / 3,620 recordings |
| Test | 100 subjects / 401 recordings; no labels or test selection |
| Neural ensemble | Five fresh seeds 1000–1004; no v1 checkpoint imports |
| Duration | 11 fixed epochs each, 627 updates per seed / 3,135 total |
| Schedule | First 11 epochs of the original 32-epoch OneCycle schedule; maximum LR 0.002, batch size 64 |
| Inputs and transform | Reuse the completed accepted train/test arrays and fitted full-training preprocessing; common target scale 12 |
| Tree ensemble | Reuse original upstream full-data LightGBM, five SBP/DBP pairs, seeds 0–4 |
| Blend | Frozen neural grid value `0.7000000000000001`, with its LightGBM complement |
| Outputs | Standard subject-averaged/round-corrected blend and separate fixed 1.3 high-BP stretch |
| Upload | None |

The full [scientific recipe](07_mean_beat_final_refit.md) and new
[configuration](../../configs/methods/att_fusion/mean_beat_final_v2.yaml) remain
the source of settings. The accepted v1 preparation supplies both partitions;
**no new raw extraction or preprocessing fit** is performed in v2. Test
recordings with unavailable beats are retained. The full-data run has clean
training metrics each epoch; it has no held-out validation set or test MAE.

## Implementation and verification completed

- Added isolated v2 importer, training engine, orchestration, CLI, independent
  verifier and report renderer. Historical scientific source files are unchanged.
- **811 tests passed:** 118 original, 52 hybrid and 641 attention-fusion tests.
  The [revision freeze](../../results/track1/att_fusion/m6_mean_beat_final_v2/implementation_freeze_revision1.json)
  binds the test logs and computational source identities.
- A short GPU recovery/monitoring smoke check completed **four QA updates**.
  These updates and synthetic checkpoints do not contribute to the production
  ensemble. See the [GPU smoke receipt](../../results/track1/att_fusion/m6_mean_beat_final_v2/gpu_smoke_v1/receipt.json).
- Final preservation verification passed: **19,739 historical files and all 63
  installed distributions remain unchanged**. The independent acceptance checks
  preservation both before and after its scientific verification.

## First launch and source correction

The first v2 production launch stopped at a combined timestamp/order guard
during read-only input loading, before creating a neural fit or performing an
optimizer update. The exception did not identify which subcondition failed.
A subsequent inspection of the saved arrays found no timestamp or index
differences. Review identified that the new importer still required exact
equality between saved timestamps and floating-point division of their source
sample indices. That exact recomputation gate did not belong in the ordinary
v2 loading path; correcting it does not establish the transient failure's cause.

The revised guard checks whether each timestamp maps to its original **500 Hz
sample index**; integer ordering, finite values and saved-file checksums remain
mandatory. Tests accept `1e-10` seconds of timestamp roundoff and reject a
whole-sample displacement of `0.002` seconds. This changes validation policy,
not saved arrays, timestamps, extraction or model inputs.

The original loader, original freeze and first-launch log are preserved in the
[loader revision receipt](../../results/track1/att_fusion/m6_mean_beat_final_v2/loader_revision_0001/receipt.json).
That launch performed **zero production updates**. A new source freeze and
fresh run directory were created before starting the revised execution:
[20261016_full_refit_r2](../../results/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2).
Its [production log](../../results/track1/att_fusion/m6_mean_beat_final_v2/production_r2.log)
records all five uninterrupted fits. Each completed 11 epochs and 627 optimizer
updates: **3,135 production updates total, zero discarded**. The first v2 loader
launch contributed zero updates, and the four synthetic GPU QA updates remain
separate from this accounting.

## Completed outputs and acceptance

| Deliverable | Record | Status |
|---|---|---|
| Five final neural fits and histories | [Saved fits](../../results/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2/fits/) | Complete; fresh seeds 1000–1004 |
| Standard submission | [sub_blend.csv](../../results/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2/final/sub_blend.csv) | Verified; 401 rows |
| High-BP submission | [sub_blend_aami.csv](../../results/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2/final/sub_blend_aami.csv) | Verified; 401 rows |
| Separate saved-pipeline replay | [Replay receipt](../../results/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2_replay/replay.json) | Passed; zero fitting updates |
| Independent acceptance | [Verification receipt](../../results/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2_verification/verification.json) | Passed |
| Curves and final report | [Results report](../../reports/track1/att_fusion/m6_mean_beat_final_v2/20261016_full_refit_r2/README.md) | Complete |
| Accepted aggregate | [Machine-readable result](../../docs/methods/att_fusion/m6_mean_beat_final_v2.results.json) | Bound completion record |

Saved-model replay reproduced all five seeds' training and test predictions,
including every inference view, with **maximum absolute difference 0.0 mmHg**.
Both submission CSVs are byte-identical between original inference and separate
replay. These observations are stronger than the prospectively required
numerical tolerance `abs(actual-reference) <= 1e-5 + 1e-6 * abs(reference)`;
the policy remains numerical comparison rather than mandatory tensor hashing.

Independent verification checked the full-training preprocessing, target
transform, learning-rate schedule prefix, view/seed averaging, frozen blend,
all postprocessing stages and exact within-output arithmetic. Both submissions
contain the 401 official IDs in order, finite values and SBP greater than DBP.
Prediction summaries and training curves appear in the results report. They
are not test-performance measurements; competition-test labels are unavailable.

## Commands

Run from the repository root in the shared `bp-monitor` environment. These are
reproduction commands using a new run name. Fresh output paths are required;
completed outputs cannot be overwritten. Explicit `--resume` is only for
matching v2 committed state. Use the accepted result paths above to inspect
the completed application without fitting again.

```bash
BP_PY=/home/hshi/anaconda3/envs/bp-monitor/bin/python
BP_BASE=results/track1/att_fusion/m6_mean_beat_final_v2
BP_RUN=$BP_BASE/reproduction_run
BP_REPORT=reports/track1/att_fusion/m6_mean_beat_final_v2/reproduction_run

$BP_PY scripts/run_track1_att_fusion_mean_beat_final_v2.py study --run "$BP_RUN" --device cuda
$BP_PY scripts/run_track1_att_fusion_mean_beat_final_v2.py predict --run "$BP_RUN" --output "${BP_RUN}_replay" --device cuda
$BP_PY scripts/verify_track1_att_fusion_mean_beat_final_v2.py --run "$BP_RUN" --prediction-replay "${BP_RUN}_replay" --output "${BP_RUN}_verification"
$BP_PY scripts/report_track1_att_fusion_mean_beat_final_v2.py --run "$BP_RUN" --verification "${BP_RUN}_verification/verification.json" --output "$BP_REPORT"
```

The CLI also exposes `prepare`, `train` and `finalize` separately. Its `verify`
command checks completed run artifacts; the separate verifier above performs
independent scientific acceptance. Optional `diagnose --run ... --output ...`
writes into a fresh separate directory and performs no fitting; it is not
invoked by `study` and does not choose or invalidate a training checkpoint by
itself. Corrupt files, invalid identities and nonfinite computations remain
hard failures.
