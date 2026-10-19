# M6 — Mean Beats full-data execution record

**Status: blocked and incomplete, 2026-10-16.** Repeated runtime integrity
failures prevent completion of the
[frozen full-data protocol](07_mean_beat_final_refit.md). Production execution
has stopped. Seed 1000 completed 11 epochs / 627 updates; seed 1001 retains a
verified epoch-two checkpoint / 114 committed updates, with 171 further
updates discarded across three failed attempts. Seeds 1002–1004 have not
started. The 401-record test beat cache is verified, but the five-model
ensemble, final blending, saved-pipeline replay, acceptance and both Mean
Beats submission files are unavailable. This record is not a completion or
acceptance statement.

## Fixed recipe and comparison scope

The user authorized the Mean Beats full-data refit and selected five neural
seeds, each trained for 11 epochs. The
[configuration](../../configs/methods/att_fusion/mean_beat_final_v1.yaml) and
[protocol freeze](../../results/track1/att_fusion/m6_mean_beat_final_v1/protocol_freeze.json)
precede production execution.

| Component | Frozen choice |
|---|---|
| Training cohort | All 900 labelled subjects / 3,620 recordings, the exact union of the frozen development training and validation assignments |
| Test cohort | 100 subjects / 401 competition-test recordings; no test labels |
| Neural method | BS4 B, `mean_beat_embeddings`; unchanged five context paths and mean of individual joint ECG/PPG beat embeddings |
| Neural ensemble | Five fresh seeds, 1000–1004 |
| Duration | Fixed epoch 11 for every seed; 11 is the median of development-selected best epochs 11, 23 and 9 |
| Learning-rate schedule | Maximum LR 0.002; the first 11 epochs of the original 32-epoch OneCycle schedule, without shortening the cycle |
| Batch/update budget | Batch size 64; 57 updates per epoch; 627 per seed; 3,135 planned production updates in total |
| Optimizer and training mathematics | Existing AdamW, weighted loss, gradient clipping, augmentations, modality dropout and beat/context sampling |
| Preprocessing | Fit normalization, target means and round calibration on all labelled rows only; retain target scale 12 |
| LightGBM | Reuse the exact upstream full-data five SBP/DBP pairs, seeds 0–4; verify their saved-model predictions |
| Blend | Frozen development-selected 0.7 Mean Beats + 0.3 LightGBM, shared across SBP and DBP |
| Standard submission | Blend, full subject averaging and training-derived recording-round correction |
| High-BP alternative | Standard predictions plus the unchanged fixed 1.3 stretch above full-training medians |

The configuration retains the selected grid value `0.7000000000000001` exactly.
No blend-weight search, checkpoint selection or early stopping takes place in
this full-data stage. Test predictions do not select any parameter.

The planned comparison gives both the original upstream pipeline and the Mean
Beats pipeline all labelled subjects, five neural seeds, the same five fitted
LightGBM pairs and the same postprocessing definitions. The neural architecture,
learned blend weight and neural training schedule differ. When completed, this
would compare full pipelines, not isolate the architecture's effect. The Mean
Beats full-data pipeline is currently incomplete, so that comparison is not
available.
The selected 11-epoch duration is a prospective recipe; it is not established
as optimal for the fresh seeds or the larger training cohort.

For each neural seed, the five context-view predictions are averaged in
standardized space using float32, then transformed to mmHg with the fitted
float32 target mean and scale. The five seed predictions are averaged in
float64 before blending. The high-BP output uses `m + 1.3 × (p − m)` when the
standard prediction `p` exceeds the corresponding training median `m`, and
leaves predictions at or below the median unchanged. Full-training medians
are 115 mmHg SBP and 74.5 mmHg DBP.

## Execution and integrity record

The accepted labelled beat cache supplies all 3,620 training recordings. A new
test beat cache uses the unchanged BS1 extraction definitions, two independent
official-loader reads, two exact extractions and the existing parent-cache
parity gates. Recordings with unavailable beats remain in the cohort. A guard
mismatch stops the run and retains evidence.

Both the retained v2 and current v3 test extractions completed for 100 subjects /
401 recordings. The
effective quality-selected pools contain 25,758 beats: 364 recordings have at
least 32 usable beats, 15 have 1–31, and 22 have no usable R-reference. The
median pool size is 68 and the maximum is 110. These are the usable-pool counts
before K32 selection, not the number of embeddings sent to the model. All 401
recordings are retained, including those with unavailable beat inputs. The
[continuation outcome](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0002/continuation_outcome.json)
records the counts and independent checks.
The fresh v3 run re-extracted all 100 subjects under its revised source identity.
All 100 accepted NPZ files match the archived v2 files byte for byte; all 1,100
array members and record/guard metadata also match exactly. Their source-bound
cache fingerprints remain distinct. The
[v3 continuation outcome](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0003/continuation_outcome.json)
records this comparison and confirms preservation of the rejected incident
files and the 52 shards committed before continuation.

The production fits used the NVIDIA GeForce RTX 4090 in the shared `bp-monitor`
environment, with deterministic float32 settings. These settings and earlier
passing tests did not establish stable execution: subsequent monitoring-input
checks failed repeatedly, and the final workload diagnostic failed while
loading prepared inputs, before GPU computation.

| Check or execution | Observed outcome at the block |
|---|---|
| Original regression suite | 118 passed |
| Hybrid suite | 52 passed |
| Attention-fusion suite, reviewed invocation after the I/O correction | 584 passed |
| Total across the three suites | 754 passed earlier, including 56 new tests; later runtime failures remain unresolved |
| Initial production run, `20261016_full_refit` | Native process failure before the prepared directory existed; no completed test extraction shards and no optimizer updates |
| CPU-only input diagnostic | Passed the same parent/labelled cache and full-cohort checks; no extraction, fitting or CUDA initialization |
| Reviewed run, `20261016_full_refit_v2` | All 401 test records extracted after review; intentionally interrupted before fitting at repeated NPZ decompression; retained unchanged |
| Fresh run, `20261016_full_refit_v3` | All 100 subject shards / 401 test records accepted; all 100 NPZ files exactly match archived v2 |
| Neural seed 1000 | Complete: 11 epochs / 627 committed updates |
| Neural seed 1001 | Incomplete: verified epoch-two checkpoint / 114 committed updates; 171 discarded updates across three failures; stopped |
| Neural seeds 1002–1004 | Not started |
| Executed production updates | 741 committed + 171 discarded = 912; the 3,135-committed-update recipe is not fulfilled |
| Separate saved-pipeline prediction replay | Not run; completed ensemble unavailable |
| Independent complete-pipeline verification | Not run; completion prerequisites unmet |
| Final blending and submission acceptance | Not run; neither Mean Beats submission exists |

Test evidence is retained in
[original tests](../../results/track1/att_fusion/m6_mean_beat_final_v1/original_tests.log),
[hybrid tests](../../results/track1/att_fusion/m6_mean_beat_final_v1/hybrid_tests.log)
and the
[reviewed attention tests for the revised source](../../results/track1/att_fusion/m6_mean_beat_final_v1/preparation_revision_0001/diagnostic/tests.log).
The
[implementation freeze](../../results/track1/att_fusion/m6_mean_beat_final_v1/implementation_freeze.json)
retains the original source identities. The
[revised implementation freeze](../../results/track1/att_fusion/m6_mean_beat_final_v1/implementation_freeze_v2.json)
binds three changes before v3 production: the prepared-array I/O correction,
its regression test and the report narrative revision. The scientific
configuration and numerical tolerances are unchanged.
The later
[report narrative revision](../../results/track1/att_fusion/m6_mean_beat_final_v1/report_revision_0001/receipt.json)
adds the observed incidents and this execution-record link to the report. It
changes no numerical calculation, figure calculation, training, configuration
or verification logic.

### Retained incidents and bounded continuations

1. **Preflight synthetic resume test.** The first full attention-suite invocation
   rejected a canonical inference checksum during a synthetic resumed fit. Its
   log was retained; the temporary test fixture had already been cleaned up, so
   the original mismatch tensor was unavailable. A single instrumented
   diagnostic captured 60 inference batches and did not reproduce the failure.
   Following a specific review, one full-suite invocation retained its test
   fixtures and passed all 583 tests. See the
   [initial review](../../results/track1/att_fusion/m6_mean_beat_final_v1/preflight_incident_0001/review.json),
   [diagnostic manifest](../../results/track1/att_fusion/m6_mean_beat_final_v1/preflight_incident_0001/diagnostic/manifest.json)
   and
   [continuation review](../../results/track1/att_fusion/m6_mean_beat_final_v1/preflight_incident_0001/continuation_review.json).

2. **Native failure during initial production input checks.** The first
   production process exited with SIGSEGV/139. Its redirected Python log was
   empty; only its configuration and run identity had been written. No test
   extraction shard or model update had completed. A separate CPU-only
   diagnostic verified the same input caches and full-cohort identities once
   without reproducing the failure. A technical review authorized one fresh
   production attempt with Python fault tracing and unbuffered output in
   `20261016_full_refit_v2`. Scientific sources, settings and guards were
   unchanged. The failed directory remains retained. See the
   [incident](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0001/incident.json),
   [diagnostic result](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0001/diagnostic/result.json)
   and
   [fresh-attempt review](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0001/continuation_review.json).

3. **Test-extraction guard rejection.** The fresh attempt stopped when the
   two-load extraction guard rejected recording `0995_1`. No rejected output
   was accepted and no production fit began. The per-record arrays and detailed
   guard report, supervisor receipt and top-level failure were retained.
   See the
   [record-level report](../../results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v2/prepared/test_cache/incidents/subject_0995_1_1.json),
   [retained arrays](../../results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v2/prepared/test_cache/incidents/subject_0995_1_1.npz)
   and
   [run failure](../../results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v2/failure.json).
   An
   [independent analysis](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0002/independent_analysis.json)
   verified the 96 completed subject shards containing 385 recordings. A
   [specific continuation review](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0002/continuation_review.json)
   authorized reuse of those unchanged shards and guarded extraction of the
   four remaining subjects / 16 recordings. The
   [continuation outcome](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0002/continuation_outcome.json)
   confirms all 401 records passed the unchanged guards, all 96 previously
   committed shards and their markers remained unchanged, and every original
   incident file was preserved. The new extraction of `0995_1` passed both
   exact extraction checks and parent parity; the earlier rejected outputs
   remain rejected. No source, configuration or tolerance changes were made,
   and the root cause remains unresolved.

4. **Prepared-data loading performance correction.** After completing the v2
   test cache, the process was intentionally interrupted with SIGINT before
   any model fit. The traceback located `_load_partition` repeatedly decoding
   the same approximately 622 MB packed array, once for each of 3,620 training
   recordings. The revised function loads each packed array once, then uses
   the same offsets and copies to reconstruct recording pools. The old source,
   interrupted outputs and
   [traceback](../../results/track1/att_fusion/m6_mean_beat_final_v1/preparation_revision_0001/interrupted_log.txt)
   are retained. The
   [performance review](../../results/track1/att_fusion/m6_mean_beat_final_v1/preparation_revision_0001/review.json)
   records unchanged array values, dtypes, ordering, read-only flags, guards
   and scientific calculations. An
   [exact real-data round trip](../../results/track1/att_fusion/m6_mean_beat_final_v1/preparation_revision_0001/full_training_roundtrip.json)
   loaded all 3,620 recordings / 900 subjects in 2.8869 seconds and matched the
   original saved metadata record. This correction addresses a localized I/O
   problem; it does not resolve the numerical or native-runtime incidents.

5. **Revision test invocation failures and controlled diagnostic.** The first
   targeted test command passed 51 tests but had one module-import error because
   the repository `src` directory was absent from its import path, preventing
   that module's five tests from running. Its
   [log](../../results/track1/att_fusion/m6_mean_beat_final_v1/preparation_revision_0001/tests.log)
   is retained. A corrected invocation exited with SIGSEGV before producing
   test-log output. A
   [specific diagnostic review](../../results/track1/att_fusion/m6_mean_beat_final_v1/preparation_revision_0001/controlled_full_suite_review.json)
   authorized one full attention-suite invocation with fault tracing, explicit
   import/thread settings and retained synthetic fixtures. That invocation
   passed all 584 tests, including the new single-decompression regression.
   The native cause remains unknown. Original and hybrid suite results remain
   118 and 52 passes because their source was unchanged, giving 754 total.
   The revised implementation freeze authorized a fresh v3 production run;
   no production optimizer update was committed or discarded before it.

6. **V3 test-extraction guard rejection and reviewed continuation.** The v3
   extraction guard rejected `0523_4`. Independent raw loads were exact and
   stable, but the two extraction passes differed in float16 beat windows and
   quality scores, among other derived arrays. Neither rejected pass was
   accepted. The
   [independent analysis](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0003/independent_analysis.json)
   verified 52 completed subject shards / 207 recordings and retained the
   failure evidence. A
   [bounded continuation review](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0003/continuation_review.json)
   authorized one execution of the remaining 48 subjects, reusing verified
   completed shards and reducing extraction concurrency to one worker. This
   changes operational concurrency only: sources, mathematical definitions,
   numerical tolerances and exact guards remain unchanged. The
   [continuation outcome](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0003/continuation_outcome.json)
   confirms all 100 shards / 401 recordings passed, all 52 previously committed
   shards remained unchanged, and all accepted NPZ bytes match the complete
   archived v2 cache. The cause of the nonrepeatable derived arrays remains
   unresolved.

7. **Seed 1001 monitoring-input rejection.** Seed 1000 completed and its
   11-epoch / 627-update artifact manifest was verified. Seed 1001 then stopped
   during first-epoch clean-training monitoring, at view 1, row 896, before the
   rejected inference batch reached the model. Its 57 optimizer updates were
   not committed to an epoch checkpoint and are discarded. The complete failed
   fit directory is retained under `production_incident_0004/seed1001_failed`;
   the
   [quarantine receipt](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0004/quarantine_receipt.json)
   verifies every preserved file. The initial diagnostic stopped on an
   assertion before reconstructing a batch. A separately authorized supplement
   reconstructed one CPU batch. Both that batch and the retained payload hash
   to the original canonical value, and their arrays match exactly; the
   transiently reported differing hash is unexplained. See the
   [analysis](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0004/analysis.json).
   It establishes no numerical difference in the retained arrays and does not
   resolve the runtime cause. A
   [specific continuation review](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0004/continuation_review.json)
   authorized one fresh seed-1001 fit from its original initialization, with
   verified seed 1000 reused and all guards unchanged. No source, scientific
   setting or tolerance changed. The restart progressed to the verified
   epoch-two checkpoint before the next failure described below.

8. **Seed 1001 epoch-three rejection and checkpoint recovery.** The reviewed
   restart committed two epochs / 114 updates, then rejected the clean-training
   monitoring input for epoch 3, view 4, row 1280. Another 57 updates were
   discarded. The
   [checkpoint review](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0005/checkpoint_review.json)
   verified the epoch-two model, optimizer, scheduler, RNG states and history;
   the
   [input analysis](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0005/input_analysis.json)
   and
   [continuation review](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0005/continuation_review.json)
   bound one subsequent recovery from that committed boundary. The failed
   directory was retained, and the
   [recovery-copy receipt](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0005/recovery_copy_receipt.json)
   binds the exact checkpoint files copied for recovery. This did not resume
   within the rejected epoch or change any scientific setting.

9. **Repeated epoch-three failure and execution block.** The recovered fit
   again rejected epoch-three monitoring, now at train view 4, row 896. It
   committed no additional update and discarded another 57. The
   [latest checkpoint review](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0006/checkpoint_review.json)
   confirms the epoch-two recovery files are byte-identical to the previously
   verified checkpoint, seed 1000 remains unchanged, and further production
   continuation is stopped. A bounded
   [runtime diagnostic](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0006/runtime_diagnostic.json)
   passed 1,024 checks: 256 each for fixed CPU hashing, CPU resampling, fixed
   GPU-copy round trips and GPU resampling. It used no model fitting or
   optimizer update. Two native faults observed on CPU 0 in the system journal
   provide a diagnostic clue, not an established cause. A subsequent workload
   diagnostic restricted to CPUs 1–4 failed at `_load_partition`'s exact
   prepared-record replay check, before its intended GPU forward/backward
   computation. The
   [workload log](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0006/workload_diagnostic.log)
   retains `Prepared tensor/pool replay differs`. No new fit or optimizer
   update occurred in that diagnostic. Passing the bounded input loops did
   not establish a stable workload execution path. The cause remains
   unresolved, and no further production continuation is underway.

The passing diagnostics do not resolve the underlying cause. These continuations
are explicitly reviewed executions, not automatic retries. No checksum
substitution, gate relaxation or silent restoration is permitted. The native
failed attempt contributed zero committed and zero discarded production
optimizer updates; synthetic test updates are not production training.
Production accounting at the block is 627 committed updates for completed
seed 1000, 114 committed updates for incomplete seed 1001, and 171 discarded
updates across seed 1001's three failures. Thus 912 updates were executed,
of which 741 remain in accepted epoch checkpoints. The planned 3,135 committed
updates and five completed models have not been delivered.

## Outputs and acceptance still to complete

The stopped run is retained under
[the fresh run directory](../../results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3/).
The following completion outputs remain unavailable as a set. Listed future
paths are intended destinations, not evidence of accepted files:

| Output | Intended location or evidence |
|---|---|
| Five final neural models, histories and per-view/per-seed predictions | Incomplete: only seed 1000 is final; seed 1001 has a recovery checkpoint |
| Final preprocessing/calibration/LightGBM bundle | Prepared inputs exist; completed `final` bundle unavailable |
| Standard submission | Unavailable; planned `final/sub_blend.csv` |
| High-BP alternative | Unavailable; planned `final/sub_blend_aami.csv` |
| Unrounded ensemble predictions and all eight postprocessing stages | Unavailable; planned `final/test_predictions.npz` and unrounded prediction CSV |
| Saved-pipeline replay | Not run; planned `20261016_prediction_replay` output |
| Independent complete-pipeline verification | Not run; requires the completed pipeline |
| Successful-experiment report and training curves | Unavailable; planned `reports/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3/`; a blocked-progress report is not acceptance |
| Final acceptance | Unavailable; planned `docs/methods/att_fusion/m6_mean_beat_final_v1.results.json` |

Acceptance requires exact saved-model reproduction of the train/test
predictions and all five neural views, exact LightGBM model replay, and a
separate saved-pipeline run that reproduces both submission files byte for
byte. Independent checks reconstruct preprocessing, the learning-rate and
momentum schedule prefix, seed/view averaging, blend/postprocessing arithmetic,
official IDs/order, two-decimal CSV rounding, finite outputs and SBP greater
than DBP. Both submissions must have exactly 401 unique recording IDs.

The
[preservation snapshot](../../results/track1/att_fusion/m6_mean_beat_final_v1/preservation_before.json)
covers 18,979 historical files and 63 installed distributions. The
[blocked-status check](../../results/track1/att_fusion/m6_mean_beat_final_v1/production_incident_0006/blocked_status.json)
confirms all remain unchanged at this execution stop; final acceptance must
repeat that check after any continuation. The living development README
is the explicitly permitted existing-document edit. This new execution record
does not alter the frozen protocol, historical experiment reports or original
submissions.

The [blocked progress report](../../reports/track1/att_fusion/m6_mean_beat_final_v1/20261016_blocked/README.md)
and [execution receipt](../../docs/methods/att_fusion/m6_mean_beat_final_v1.execution.json)
record the incomplete state. Neither is a successful-experiment acceptance.

There are no competition-test labels available here, so this stage cannot
report test MAE or establish which submission performs better on the test set.
Any retained training histories describe the training cohort and are not
validation or test performance. Earlier M6 scores remain development-selection
results for the original development models. Submission generation is local;
no upload or leaderboard feedback is part of this work.

## Conditions for resuming and reproduction commands

Production must remain stopped until a concrete remedy or a reproducibly
stable execution path is supported by retained evidence. Repeated passing
short input loops alone are insufficient after the workload diagnostic failed.
Before continuation, verify the frozen source/configuration and input hashes,
the completed seed-1000 artifacts, and the seed-1001 epoch-two model,
optimizer, scheduler, RNG and history checkpoint. Preserve every failed
attempt and its update accounting. Any source or environment remedy must be
identified and verified under a matching provenance record; it cannot be
silently applied to the existing fingerprint.

A specific technical review must bind the remedy or stable execution evidence
and the exact bounded continuation. Keep every extraction, prepared-record,
canonical-input and model-replay guard active, with unchanged exactness and
tolerances. Do not replace expected hashes, accept a rejected pass or continue
unguarded. Reuse completed seeds only after checksum verification; recovery
must begin at the verified epoch boundary or a documented fresh original-seed
fit. After all five fits finish, complete independent saved-model and
saved-pipeline replay, postprocessing, official-format checks and historical
preservation before issuing either submission. These are technical recovery
requirements; this record does not impose a separate user-approval requirement.

Run from the repository root using the shared environment. The study command
requires GPU access and a fresh output directory. The example below documents
the earlier reviewed production invocation; it is historical documentation,
not a command to restart the blocked run. Do not run it against an existing
output directory to overwrite results. Resume after an integrity failure
requires the evidence and review above, not an unconditional retry.

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python -X faulthandler -u \
  scripts/run_track1_att_fusion_mean_beat_final.py study \
  --run results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3 \
  --workers 4
```

The commands below require a completed run and are not executable completion
steps for the current blocked artifacts. If recovery eventually succeeds, use
fresh replay, verification and report output directories. No corresponding
completion receipt currently exists:

```bash
/home/hshi/anaconda3/envs/bp-monitor/bin/python \
  scripts/run_track1_att_fusion_mean_beat_final.py verify \
  --run results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3

/home/hshi/anaconda3/envs/bp-monitor/bin/python \
  scripts/run_track1_att_fusion_mean_beat_final.py predict \
  --run results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3 \
  --output results/track1/att_fusion/m6_mean_beat_final_v1/20261016_prediction_replay \
  --device cuda

/home/hshi/anaconda3/envs/bp-monitor/bin/python \
  scripts/verify_track1_att_fusion_mean_beat_final.py \
  --run results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3 \
  --prediction-replay results/track1/att_fusion/m6_mean_beat_final_v1/20261016_prediction_replay \
  --output results/track1/att_fusion/m6_mean_beat_final_v1/20261016_verification

/home/hshi/anaconda3/envs/bp-monitor/bin/python \
  scripts/report_track1_att_fusion_mean_beat_final.py \
  --run results/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3 \
  --verification results/track1/att_fusion/m6_mean_beat_final_v1/20261016_verification/verification.json \
  --output reports/track1/att_fusion/m6_mean_beat_final_v1/20261016_full_refit_v3
```
