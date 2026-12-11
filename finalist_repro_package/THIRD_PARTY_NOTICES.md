# Third-party source and attribution notices

This package includes pinned source files and project adaptations needed for raw
MAT input, signal preprocessing and the finalist models. File-level origins and
SHA-256 values are recorded in `SOURCE_PROVENANCE.json` and
`pipeline/raw_vendor/sources.json`. These notices do not assign a new blanket
license to third-party source, competition data, or the supplied model weights.

## Ninja-FL / Hybrid-model-BP

The original shared-feature extractor is copied without modification from
[`Ninja-FL/Hybrid-model-BP`](https://github.com/Ninja-FL/Hybrid-model-BP) commit
`f6b0c58c47bd7a958dab013472b2908128d65020` as
`pipeline/raw_vendor/original_extract.py`. The updated extractor is copied from
commit `7b19de2d7416fbb5b92e6c7b49d3d4821b264049`,
`best_submission_LB0.10650_20261016/01_extract.py`, as
`pipeline/raw_vendor/updated_extract.py`; this package uses only its ten extra
ECG-shape outputs. The neural waveform/derivative CNN, table encoder and related
model elements retain their upstream attribution in the source docstrings.

The following original snapshot notice is preserved verbatim:

Pinned reference source from Ninja-FL/Hybrid-model-BP, commit f6b0c58c47bd7a958dab013472b2908128d65020.

The files listed in manifest.json are unmodified. Adaptations live outside this directory. The upstream snapshot did not contain a license file. The organiser-supplied loader and data remain external inputs.

## Project attention/beat adaptation

The following project source notice is preserved verbatim. Its historical
repository paths identify provenance; runtime uses the files inside this package.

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

## Competition organizer loader and data

`pipeline/raw_vendor/Data_Loader.py` is an unmodified copy of the organizer-supplied
BHI 2026 Data Challenge Track 1 (MISSION1BP-GMU-KIME) loader. Its original module
header and source are retained. The supplied loader file does not contain a
license grant. The original notice above treats organizer code and data as
separate inputs; bundling the loader here does not change those rights.
Competition MAT files are not distributed in this package and must be supplied
by the user through the documented data path.

## Original repository-level notice

The following notice is retained in full from the source repository. Its
`bp_monitor/features/ppg.py` implementation is not included in this finalist
package; the finalist uses the separately attributed hybrid extractor above.

# Third-party notices

## bp-benchmark (Inventec)

`src/bp_monitor/features/ppg.py` adapts selected temporal and APG definitions
from [bp-benchmark](https://github.com/inventec-ai-center/bp-benchmark), pinned at
commit `813e1a6a938e2698d348129f2bcc01de44450df9` (retrieved 2026-10-05):
[`code/process/core/lib/features_extraction.py`](https://github.com/inventec-ai-center/bp-benchmark/blob/813e1a6a938e2698d348129f2bcc01de44450df9/code/process/core/lib/features_extraction.py).

The source mapping in the feature registry identifies each adapted definition.
The main mappings are `width_at_per` (25/50/75% widths), `extract_temp_feat`
(pulse timing, derivative timing, areas, shape moments), `apg_points` and
`extract_apg_feat` (second-derivative landmarks, ratios, and aging index), and
`mean_norm_cycles` (median pulse template).

This implementation is not an exact reproduction of the original benchmark.
It uses SciPy prominence-based pulse detection on both polarities, endpoint
baseline subtraction, interpolated width crossings, physical seconds for
integrals/derivatives, Savitzky–Golay derivatives, median/IQR beat aggregation,
and Welch frequencies in Hz instead of FFT bin indices. APG extrema retain
the upstream search order and initial 60% pulse window; missing or invalid
landmarks remain missing instead of being replaced by array index zero or a
boundary extremum. Positive a/e and negative b are required. APG a/b can be
available without c/d/e. The exported minimum first derivative is the global
falling-phase minimum; APG searches separately use the upstream first falling
local derivative valley. The optional notch/diastolic-peak detector and quality
features are project-specific. Histogram and slope-deviation features are not
included. No upstream ABP alignment, label-based filtering, or rejection of
negative-skew PPG is performed.

The upstream license follows in full:

MIT License

Copyright (c) 2022 Inventec Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
