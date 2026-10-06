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
