# Phase 3 execution and input provenance

Updated 2026-10-22. This note records execution evidence and the user's approved
continuation policy. Historical sources, accepted artifacts, the frozen
scientific protocol and model recipes remain unchanged.

The first existing-model export retained three exact CPU checkpoint replays
before the historical cache loader rejected the live `Baseline.py` checksum.
The only source difference was one added space on a blank docstring line:

- Accepted SHA-256: `3cb24632e442e40628104cf981d69958192bb6d243d4e44da12eb8ca5c3e1c93`.
- Live SHA-256: `5125360312df4ff010bc096afc12542c79d9fdcf54f1f239c7e52ba05adb8c1e`.

The live files are preserved. The separate `20261022_input_view` directory
under `results/track1/report_neural_v1/` supplies the exact archived seed-42
`Baseline.py` and links to the other original inputs. `Data_Loader.py` was
already byte-identical. `input_view.json` records the copy and links; no
checksum was normalized or silently accepted.

The second export, `20261022_existing_v2`, retained 57 exact checkpoint replays
before `Saved beat input replay differs` rejected prepared numeric inputs.
Those comparisons contain no input-root path strings, so a path-change cause
was not established. One independent input-only diagnostic subsequently passed
the same native check. The instrumented third export,
`20261022_existing_v3`, then **passed all 81 checkpoint replays**, covering all
15 conditions and final-epoch supplements. It exported nine previously absent
clean-training prediction states and reused 72 pinned, independently accepted
states. Existing-model consolidation performed **zero fits and zero optimizer
updates**. Both failed attempts, their source snapshots and the diagnostic
evidence are preserved. The successful replay does not establish the cause of
the earlier rejection.

The first new CNN attempt, `20261022_baseline`, later failed on a MAT-file
decoder `TypeError` after **25 optimizer updates** in seed 43. That new fit
completed no epoch and saved no new checkpoint; its failed attempt is retained.
An independent replay of 32 input batches with four loader workers passed all
checks. The decoder failure's cause remains unknown; the diagnostic does not
prove that it has been resolved.

The next attempt, `20261022_baseline_v2`, failed during seed-42 checkpoint
replay, before any new fit, with `zlib.error: incorrect data check`. It performed
no fitting or optimizer updates and is retained. `20261022_baseline_v3` then
stopped in preflight before creating its run directory or starting a fit because
the raw-file hash check failed. A subsequent bounded diagnostic found that ordinary reads of
`0052.mat` and `0062.mat` each differed by one byte from direct disk reads. The
direct-read copies match the accepted SHA-256 values exactly and decode
successfully. The cause of the different read results is unestablished.
`20261022_recovered_inputs/input_view.json` records a separate input view with
those two verified copies and links to all other original files. The originals
are unchanged. `20261022_hash_diagnostic/result.json` retains the ordinary-read
mismatches and repeated hashes. The fresh `20261022_baseline_v4` run used the
recovered input view and completed both 15-epoch fits and all prediction exports.
No decoder retry was needed in that successful run.

The user explicitly reaffirmed the earlier Fusion-thread policy: numerical
warnings should not themselves stop experiments. For the fresh
`20261022_baseline_v4` execution:

- Recording IDs, frozen subject split, targets, shapes, finite values and file
  integrity remain ordinary required training checks. Exact comparisons of
  recomputed tensors are optional diagnostics, rather than stopping conditions.
- The observed MAT decoder `TypeError` and `zlib.error` permit at most **two
  same-file read retries after the initial read**, with each retry logged.
  No sample is dropped, substituted or moved between partitions.
- Seeds 43 and 44 retain the same 15-epoch recipe, archived model/loader sources,
  training-only normalization and checkpoint-selection rule. Historical seed
  42 remains reused. All checkpoint replay is scheduled after both new fits.

Final task accounting is **three fit starts**: the retained failed seed-43
start plus two completed fresh fits for seeds 43 and 44. The two startup/preflight
stops added no fits or optimizer updates. The failed fit contributes 25 updates and
no completed epoch or accepted checkpoint. This execution policy does not
retroactively change the completed v3 export or any frozen historical record.
