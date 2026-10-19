# Source and adaptation notice

This separate method reuses the immutable Ninja-FL/Hybrid-model-BP snapshot at
commit `f6b0c58c47bd7a958dab013472b2908128d65020`, via the project's unchanged
`bp_monitor_hybrid` loader and preprocessing routines. The snapshot and its
attribution remain in `src/bp_monitor_hybrid/upstream/`.

M2 adds exact frozen-partition joins, training-only saved preprocessing,
ECG/PPG splitting after shared view selection and noise, grouped modality
dropout, and independent data randomness. It preserves the upstream waveform
and tabular definitions. This is an adaptation under the project's M1
development protocol, not the original upstream cross-validation experiment.

The upstream snapshot has no license file; this notice does not grant rights
to that source or the separately supplied competition loader/data. The shared
project attribution file is unchanged to preserve historical fingerprints.
