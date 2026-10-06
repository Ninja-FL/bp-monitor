# Frozen Track 1 experiment inputs

These small metadata files identify the exact inputs and split used by the
completed experiments. They contain relative paths, pseudonymous recording and
subject IDs, counts, and hashes; they contain no signals or BP targets.

| File | Purpose |
|---|---|
| [input_manifest.json](input_manifest.json) | SHA-256, size, subject, split, and recording inventory for all 900 training and 100 test MAT files |
| [external_files.json](external_files.json) | SHA-256 and size of the supplied `Baseline.py`, `Data_Loader.py`, and `Sample_Submission.csv` |
| [subject_holdout_80_20_seed42.json](subject_holdout_80_20_seed42.json) | Exact 720/180 subject assignments and 2,896/724 recording IDs, seed, cache identity, and inventory hash |
| [feature_artifact.json](feature_artifact.json) | Historical feature fingerprint, feature/record counts, artifact checksums, and extractor source hashes |
| [provenance.json](provenance.json) | Checksums for these metadata files, expected inventory, source download URL, and canonical split digest |

The raw input manifest and split are byte-for-byte copies of the completed
feature release and classical-study split. Their original local copies are
unchanged. The feature fingerprint is
`843b0c19b5680d8786932e240bdd7b126496ba76914e305256b54c967961032e`.
The input manifest was recorded by the completed extraction; its hashes identify
downloaded bytes rather than a hash guarantee supplied by Kaggle.

The [reusable-command validation record](tool_validation.json) records the new
helpers' source hashes, 118 passing tests, verification of all downloaded inputs,
byte-identical reproduction of both additional LightGBM submissions, and exact
reproduction of all 724 CNN validation predictions. It is separate from the
historical experiment/input identity in `provenance.json`.

From the repository root, verify a downloaded release:

```bash
python scripts/verify_track1_inputs.py
```

Use `--data-root PATH` for another download location. Verification needs only
Python 3.11 or newer and its standard library. It checks every file's bytes,
unexpected/missing MAT files, supplied-code checksums, recording coverage,
subject separation, split identity, and official sample-submission ID order.
`--output PATH` saves a new verification JSON; existing files are refused.

The feature fingerprint includes extraction source and numerical-library
versions. A new extraction can legitimately have a different fingerprint even
with the same dataset and feature definitions. Preserve this historical manifest
and create a separate study/split manifest for that cache, retaining the same
seed and subject assignments. See the [reproduction guide](../../docs/REPRODUCIBILITY.md).
