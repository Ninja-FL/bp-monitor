# BHI Track 1 blood-pressure modelling

Reproducible comparison of a supplied CNN–BiLSTM baseline and hand-engineered
PPG/ECG features with Ridge, LightGBM, and RBF-SVR. Development uses a fixed
subject-separated split: 720 training subjects and 180 validation subjects.

The selected all-feature LightGBM has development-validation weighted MAE
**6.8426 mmHg**; the supplied CNN–BiLSTM's selected epoch has **7.4399 mmHg**.
These scores use the same 724 validation recordings and support model selection;
they are not competition-test scores. Tuning budgets and representations differ.

The project also includes a pinned upstream hybrid reproduction, template-token
and individual-beat fusion studies, and Mean Beats/LightGBM hybrid comparisons.
Their development protocols, aggregate results and acceptance records are
versioned alongside the original methods; full run artifacts remain local.

- [Completed reports and aggregate tables](docs/results/track1/README.md)
- [Download, verify, and reproduce](docs/REPRODUCIBILITY.md)
- [Hybrid and attention-fusion reproduction and artifacts](docs/HYBRID_AND_ATTENTION_REPRODUCTION.md)
- [Attention-fusion development guide and experiment records](dev_plans/att_fusion/README.md)
- [Latest updated-LightGBM/Mean-Beats comparison](dev_plans/att_fusion/12_updated_gbm_mean_beats_results.md)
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
