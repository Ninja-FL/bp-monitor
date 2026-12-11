# Report update notes: independent recording inference

These edits refer to the 31 October 2026 manuscript snapshot saved at 00:39 UTC. The [record-independent exporter](../../../../scripts/export_track1_record_independent_submissions.py) generates the underlying `results/track1/record_independent_20261031/metrics.json` locally. The [validation results and paired contrasts](validation_results.md) and [replacement LaTeX table](replacement_table.tex) provide the aggregate results. For final test inference, apply the subsequent [900-subject refit notes](../final900_record_independent_20261031/report_update_notes.md).

## Scope and change map

The revised pipeline reuses the three-seed LightGBM C09 and three-seed FusionNet mean-beat ensembles trained on the same 720 subjects. It processes each recording independently, fixes the blend at 50/50, and optionally stretches the raw blend using training medians 115/75 mmHg. It uses neither subject averaging nor post-hoc round correction. Recording round remains an existing per-record input feature. The equal weight is fixed for this revision; do not describe it as newly optimized or preregistered.

| Snapshot location | Required change |
|---|---|
| Abstract, line 65 | Replace 6.326 and 8.492 claims, archived-model wording, and the calibration-reversal conclusion with revised validation findings. |
| Introduction, line 70 | Replace contribution (iii) with “validation evaluation of a fixed equal-weight hybrid and exploratory upper-tail stretching”; remove the old test-based calibration claim. |
| Methods, lines 302–311 | Replace the blend/subject-average/round-correction procedure with the independent-recording definition below. Stretch the raw blend. |
| Experimental setup, lines 317–319 | Remove archived five-seed/transductive-helper and full-data-refit descriptions from the current pipeline. State training-only fitting and reuse of the 720-subject three-seed components. |
| Evaluation metrics, line 347 | Retain recording-weighted WMAE and 10,000 paired subject-bootstrap resamples. Retain the conditional-on-models/selection caveat. Any leaderboard conversion refers only to the separate historical baseline. |
| Results, lines 350 and 401–429 | Replace archived-hybrid language, metrics, CIs, and public-test claims. **The affected table is Table 4, `tab:hybrid_postprocessing`.** Use `replacement_table.tex`. |
| Discussion, lines 550–555 | Restrict the model comparison to validation; replace paired conclusions and remove the old test/validation reversal and multi-recording explanation. |
| Smartphone section/figure, lines 580–611 | Update the validation-panel hybrid and caption. Keep existing device measurements identified as measurements of the earlier prototype exports. |
| Conclusion, lines 674–678 | Replace archived/processed hybrid and test claims; retain the unchanged feature/architecture findings and suitably qualified prototype feasibility statement. |

**Preserve Table 3 (`tab:dnn_comparisons`), the classical ablation table, feature-gain table, and their supporting discussion.** Their raw three-seed results have not changed. The architecture/input figures and main hyperparameters also remain unchanged. Do not replace these ablations with the revised selected-model table.

## Exact displayed WMAE replacements

All values are mmHg; brackets are validation 95% CIs. Old values below come from Table 4 in the snapshot. These changes jointly reflect the revised model provenance and removal of cross-record processing; they do not isolate either change's effect.

| Row | Old WMAE [95% CI] | Revised WMAE [95% CI] |
|---|---|---|
| CNN–BiLSTM reproduction | 7.300 [6.557, 8.097] | 7.300 [6.557, 8.097] — unchanged |
| LightGBM C09 | 6.439 [5.780, 7.130] | 6.552 [5.904, 7.237] |
| FusionNet mean beat embeddings | 6.462 [5.811, 7.137] | 6.754 [6.117, 7.424] |
| Hybrid 50/50 | 6.326 [5.688, 6.997] | **6.475 [5.852, 7.132]** |
| Hybrid + stretch 1.3 | 6.427 [5.786, 7.078] | 6.611 [5.985, 7.256] |
| Hybrid + stretch 1.7 | 7.013 [6.288, 7.756] | 7.291 [6.583, 8.012] |

The old discussion's 6.452 describes the archived hybrid's LightGBM component, not current C09. Replace that comparison with the revised C09 value 6.552. Do not retain the earlier 60/40 raw hybrid value 6.468 in the phone plot; the fixed 50/50 raw hybrid is 6.475.

All **five revised test scores are unavailable**. Old public-test WMAEs 9.473, 9.852, 9.652, 8.928 and 8.492 belong to different inference pipelines and must not be transferred to the revised rows. The supplied baseline's 11.317 is a separately reported historical reference, not a score produced by this export. Keep the five revised test cells as dashes, as in the replacement table, until their own scores are available.

## Paired conclusions

Differences are first method minus second; negative favours the first. These intervals use the same 10,000 paired subject-bootstrap resamples, condition on fitted models and prior selection, and are pointwise rather than adjusted for multiple comparisons.

| Comparison | Delta WMAE [95% CI] | Interpretation |
|---|---|---|
| FusionNet − LightGBM | +0.201 [−0.210, +0.604] | LightGBM has lower observed WMAE; the difference is uncertain. |
| FusionNet − CNN–BiLSTM | −0.546 [−1.086, −0.032] | Existing baseline-comparison finding is unchanged. |
| Hybrid − LightGBM | −0.077 [−0.288, +0.132] | Small observed gain over C09 remains uncertain. |
| Hybrid − FusionNet | −0.279 [−0.481, −0.072] | Conditional interval supports a reduction versus Mean Beats. The old “both intervals include zero” statement is no longer correct. |
| Hybrid − CNN–BiLSTM | −0.825 [−1.286, −0.390] | Conditional interval supports a reduction versus the reproduced baseline. |
| Stretch 1.3 − raw hybrid | +0.136 [−0.114, +0.382] | Higher observed error, with uncertainty spanning zero. |
| Stretch 1.7 − raw hybrid | +0.816 [+0.306, +1.350] | Higher error supported by the conditional interval. |
| Stretch 1.7 − stretch 1.3 | +0.680 [+0.383, +0.989] | Increasing the stretch worsened validation performance. |

## Short replacement prose

The blocks below are LaTeX-ready replacements for the affected claims/paragraphs, not an additional report section. They retain short wording suitable for the seven-page report.

### Abstract key claim

```tex
A fixed 50/50 blend of training-only LightGBM and FusionNet with mean beat embeddings achieved the lowest observed validation WMAE, 6.475~mmHg (95\% CI 5.852--7.132), with each recording processed independently. Its improvement over LightGBM remained uncertain. Above-median stretching increased validation error; public-test scores for the revised pipelines are unavailable.
```

### Methods: replace ensembling and postprocessing

```tex
The hybrid combines the three-seed LightGBM and FusionNet mean-beat ensembles with fixed equal weights for each recording:
$\hat y_{\mathrm{blend}}=0.5\hat y_{\mathrm{LightGBM}}+0.5\hat y_{\mathrm{FusionNet}}$.
Inference uses the current recording and training-fitted parameters, without subject averaging or round correction. Exploratory upper-tail stretching is applied directly to this blend:
\begin{equation}
\hat y_k=\hat y_{\mathrm{blend}}+(k-1)\max(\hat y_{\mathrm{blend}}-m,0),
\end{equation}
where $k\in\{1.3,1.7\}$ and the 720-subject training-target medians are $m=115/75$~mmHg for SBP/DBP. The unstretched blend corresponds to $k=1$. These fixed stretch factors were motivated by earlier public-leaderboard analysis and remain exploratory.
```

### Experimental setup: replace the two setup paragraphs

```tex
We used 720 subjects (2,896 recordings) for training and 180 subjects (724 recordings) for validation. Feature and architectural comparisons average three seeds' predictions. All learned preprocessing and auxiliary age models were fitted within the training population; the LightGBM SBP-to-DBP chain used subject-level out-of-fold training predictions. Neural models used the checkpoint with the lowest validation WMAE after completing their training schedules; LightGBM retained all 500 boosting iterations. Raw validation WMAE selected the standalone components. The revised hybrid reuses these development-trained three-seed ensembles at fixed 50/50 weights. The same models and training medians produce the revised test predictions; their public-test scores are not yet available.
```

Retain the metrics definition and bootstrap paragraph, but use “95\% confidence intervals from 10,000 paired subject-bootstrap resamples” rather than wording that could imply 10,000 distinct subjects. Retain the statement that intervals do not account for validation-based selection. If the baseline test cell is retained, a short final sentence is sufficient: “The baseline public-test WMAE is a separately reported historical reference.”

### Results: replace hybrid and public-test paragraphs

```tex
\textbf{Hybrid and postprocessing.} The fixed 50/50 hybrid achieved the lowest observed validation WMAE, \textbf{6.475}~mmHg (Table~\ref{tab:hybrid_postprocessing}). Its paired difference from LightGBM was $-0.077$~mmHg (95\% CI $[-0.288,\,+0.132]$), leaving that improvement uncertain; the difference from FusionNet was $-0.279$~mmHg ($[-0.481,\,-0.072]$). Stretching increased WMAE to 6.611 ($k=1.3$) and 7.291~mmHg ($k=1.7$). Revised public-test scores are unavailable; the baseline test value is a separate historical reference.
```

### Discussion: replace model capacity, ensembling and calibration paragraphs

```tex
LightGBM had lower observed validation WMAE than FusionNet (6.552 versus 6.754~mmHg), although their paired interval included zero. LightGBM had lower SBP error and FusionNet lower DBP error. Equal-weight blending reduced both target errors, consistent with partial error cancellation, but its small WMAE advantage over LightGBM remained uncertain. These comparisons condition on fitted models and prior validation-based selection.

Upper-tail stretching can counter underestimation but also amplify overestimation. Relative to the raw hybrid, $k=1.3$ increased WMAE by 0.136~mmHg (95\% CI $[-0.114,\,+0.382]$), and $k=1.7$ by 0.816~mmHg ($[+0.306,\,+1.350]$). The unstretched blend therefore has the lowest observed validation error. Without scores for the revised test predictions, these results do not establish a validation--test calibration reversal.
```

### Conclusion: replace the affected hybrid/calibration paragraph

```tex
The fixed 50/50 hybrid processed each recording independently and achieved the lowest observed validation WMAE (6.475~mmHg), with an uncertain advantage over LightGBM. Exploratory upper-tail stretching increased validation error. Public-test scores for the revised pipelines remain unavailable, and independent evaluation is needed to assess generalisation and calibration.
```

In the preceding conclusion paragraph, replace “evaluated an archived upstream LightGBM--FusionNet hybrid” with “evaluated a fixed equal-weight hybrid of the training-only ensembles.” Preserve the feature and neural-ablation findings.

## Phone figure and benchmark provenance

Manually verify the current figure before replacing it. Update the validation-panel hybrid to **6.475 [5.852, 7.132]**. The raw component annotations remain **6.552 [5.904, 7.237]** and **6.754 [6.117, 7.424]**. The cached older preview showed a 6.468 hybrid; later source text instead described an archived 50/50 blend, so neither label should be carried forward without checking the actual image.

Do not invent or rescale new device costs. Existing resource numbers (LightGBM 0.17, FusionNet 5.7, Mean Beats 22.8 and Hybrid 22.9 ms/record) describe the earlier prototype exports and its eight-recording session. The earlier hybrid included session adjustment. The revised three-seed C09/per-record pipeline has not been benchmarked by these measurements; matching app labels does not establish identical models, seed counts or postprocessing. The old table is commented out in the snapshot, but its provenance still matters if restored.

Suggested short caption:

```tex
\caption{Offline iPhone prototype, amortised device inference times, and raw development-validation WMAE with 95\% subject-bootstrap intervals. Validation uses the revised training-only 50/50 hybrid. Device measurements describe the earlier prototype exports, whose hybrid includes session adjustment; they do not benchmark the revised per-record pipeline. App examples illustrate execution only.}
```

Suggested final sentence for the smartphone text, replacing any implication of matched deployment:

```tex
These measurements demonstrate inference feasibility for the prototype exports; the revised independent-recording pipeline requires its own device benchmark.
```
