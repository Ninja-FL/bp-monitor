# BHI Track 1 blood-pressure modelling

Reproducible comparison of a supplied CNN–BiLSTM baseline and hand-engineered
PPG/ECG features with Ridge, LightGBM, and RBF-SVR. Development uses a fixed
subject-separated split: 720 training subjects and 180 validation subjects.

In the original reference study, the selected all-feature LightGBM has development-validation weighted MAE
**6.8426 mmHg**; the supplied CNN–BiLSTM's selected epoch has **7.4399 mmHg**.
These scores use the same 724 validation recordings and support model selection;
they are not competition-test scores. Tuning budgets and representations differ.

The project also includes a pinned upstream hybrid reproduction, template-token
and individual-beat fusion studies, and Mean Beats/LightGBM hybrid comparisons.
Their development protocols, aggregate results and acceptance records are
versioned alongside the original methods; full run artifacts remain local.

The **31 October record-independent replacement submissions** reuse the complete
training-only LightGBM and Mean Beats pipelines fitted on 720 subjects (three
seeds each), with a fixed 50/50 blend. They exclude subject averaging and round
correction, and never fit the age helper on validation/test subjects. Validation
WMAE is **6.4749 mmHg** for the raw hybrid, **6.6114** for stretch 1.3, and
**7.2910** for stretch 1.7. New Kaggle scores are pending; historical scores do
not apply to these replacements. See the
[updated validation results](docs/results/track1/record_independent_20261031/validation_results.md),
[report update guide](docs/results/track1/record_independent_20261031/report_update_notes.md),
and [reproducible exporter](scripts/export_track1_record_independent_submissions.py).

The **final submission refit on all 900 labelled subjects** uses three newly
fitted, training-only LightGBM pipelines (seeds 0–2) and three existing full-data
Mean Beats fits (seeds 1000–1002, fixed 11 epochs with a 32-epoch learning-rate
schedule). The same fixed 50/50 blend and independent per-recording inference
produce five submission CSVs and a ZIP bundle locally with the
[submission exporter](scripts/export_track1_final900_submissions.py).
Stretch medians fitted on these 900 subjects are 115 mmHg for SBP and 74.5 mmHg for DBP.
The 720/180 development validation results above remain the validation evidence;
the final refits have no held-out validation score or Kaggle score yet. See the
[final-fitting report notes](docs/results/track1/final900_record_independent_20261031/report_update_notes.md)
and the scripts for [LightGBM fitting](scripts/fit_track1_final900_classical.py)
and [neural reuse](scripts/export_track1_final900_neural.py).

The earlier completed three-family study uses a common split and three training seeds.
Its selected 60% updated-LightGBM / 40% Mean-Beats hybrid has raw validation
WMAE **6.4675 mmHg**, or **6.3252 mmHg** after multi-recording subject averaging
and training-derived round correction. The raw improvement over LightGBM is
small and uncertain. The revised main comparison now gives all nine fusion
architectures the same 32-epoch, maximum-LR-0.002 training budget and per-seed
validation checkpoint selection. Three fresh upstream FusionNet runs achieve
**6.8711 mmHg**; the selected Mean Beats model and hybrid remain unchanged.
The supplied CNN–BiLSTM retains its official recipe as an explicit exception.

- [Completed reports and aggregate tables](docs/results/track1/README.md)
- [Download, verify, and reproduce](docs/REPRODUCIBILITY.md)
- [Hybrid and attention-fusion reproduction and artifacts](docs/HYBRID_AND_ATTENTION_REPRODUCTION.md)
- [Attention-fusion development guide and experiment records](dev_plans/att_fusion/README.md)
- [Latest updated-LightGBM/Mean-Beats comparison](dev_plans/att_fusion/12_updated_gbm_mean_beats_results.md)
- [Three-family report protocol, inventory and remaining experiments](dev_plans/report_comparison_v1/README.md)
- [Phase 2 completed: classical ablations and updated LightGBM](dev_plans/report_comparison_v1/04_phase2_results.md)
- [Phase 3 completed: DNN comparison and selected raw hybrid](dev_plans/report_comparison_v1/05_phase3_results.md)
- [Phase 4 completed: postprocessing, uncertainty and report artifacts](dev_plans/report_comparison_v1/06_phase4_results.md)
- [Matched fusion comparison: completed runs and updated results](dev_plans/report_comparison_v1/08_matched_fusion_results.md)
- [Current study report draft: common fusion training setup](dev_plans/report_comparison_v1/study_report_matched.md)
- [Historical Phase 4 study report draft](dev_plans/report_comparison_v1/study_report.md)
- [Command reference](scripts/README.md)
- [Repository organization](docs/REPOSITORY_STRUCTURE.md)
- [Project context and experiment register](PROJECT_OVERVIEW.md)
- [Frozen input inventory and development split](reproducibility/track1/README.md)
- [Methods survey](references/TRACK1_METHODS_SURVEY.md)
- [Third-party attribution](THIRD_PARTY_NOTICES.md)

Source, configurations, tests, reproducibility manifests, and aggregate reports
are versioned. Competition downloads, feature tables, fitted models, individual
predictions, and execution logs are generated or obtained locally. Existing local
artifacts retain their original paths and checksums.
