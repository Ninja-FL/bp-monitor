"""Step 2: feature-level fusion with gradient-boosted trees (LightGBM).

Every modality contributes a block of numbers (see 01_extract.py):
  demographics | PPG pulse shape, strength and colour differences | ECG timing
  (pulse arrival time, heart-rate variability) | accelerometer posture and movement
The trees are free to combine them, which is the simplest form of multimodal fusion.

The script first shows what each modality adds (an ablation table), then trains
the full model and writes its predictions.

  python 02_train_gbm.py

Outputs: preds/gbm_oof.npy, preds/gbm_test.npy, submissions/sub_gbm.csv
"""
import warnings

import lightgbm as lgb
import numpy as np

import t1_common as tc

warnings.filterwarnings("ignore", message="X does not have valid feature names")
def cross_validate(tr, feats, repeats=3):
    """Subject-grouped 5-fold CV. Returns (mean score per recording, mean score after subject averaging, OOFs)."""
    raw, avg, oofs = [], [], []
    for r in range(repeats):
        oof = np.zeros((len(tr), 2))
        for a, b in tc.subject_folds(tr.pid, 5, seed=r):
            oof[b] = tc.gbm_fit_predict(tr.iloc[a], tr.iloc[b], feats, seed=r)
        raw.append(tc.score(tr, oof)["MAE"])
        avg.append(tc.score(tr, tc.subject_average(tr, oof)))
        oofs.append(oof)
    return float(np.mean(raw)), {k: float(np.mean([s[k] for s in avg])) for k in avg[0]}, oofs


def main():
    df = tc.load_data()
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    print(f"{tr.pid.nunique()} training subjects / {len(tr)} recordings; {te.pid.nunique()} test subjects / {len(te)} recordings\n")

    med = np.tile([tr.sbp.median(), tr.dbp.median()], (len(tr), 1))
    print(f"{'inputs':46s} {'per recording':>13s} {'subject-avg':>12s} {'SBP':>6s} {'DBP':>6s}")
    print(f"{'nothing (everyone gets the median)':46s} {tc.score(tr, med)['MAE']:13.3f}")
    table = [("demographics only", tc.DEMO),
             ("PPG + ECG + accelerometer, no demographics", tc.SIGNAL + ["round"]),
             ("demographics + PPG", tc.DEMO + tc.PPG),
             ("demographics + ECG", tc.DEMO + tc.ECG),
             ("demographics + accelerometer", tc.DEMO + tc.ACC),
             ("demographics + PPG + ECG", tc.DEMO + tc.PPG + tc.ECG),
             ("all four (full fusion)", tc.DEMO + tc.SIGNAL)]
    for name, feats in table:
        raw, s, oofs = cross_validate(tr, feats)
        print(f"{name:46s} {raw:13.3f} {s['MAE']:12.3f} {s['MAE_SBP']:6.2f} {s['MAE_DBP']:6.2f}", flush=True)
        tc.log_result(f"gbm: {name}", s, note="subject-averaged, 5-fold x3 subject-grouped CV")
    feats = tc.DEMO + tc.SIGNAL
    lo, hi = tc.bootstrap_mae(tr, tc.subject_average(tr, oofs[0]))
    print(f"\nfull fusion: MAE {s['MAE']:.3f} (leaderboard scale {s['LB_score']:.4f}); "
          f"95% range for a different draw of subjects: {lo:.2f} to {hi:.2f}")

    # which inputs the full model leans on most
    imp = lgb.LGBMRegressor(**tc.GBM_PARAMS, importance_type="gain").fit(tr[feats], tr["sbp"]).feature_importances_
    top = sorted(zip(imp / imp.sum(), feats), reverse=True)[:12]
    print("most used inputs for SBP:", ", ".join(f"{n} {v:.0%}" for v, n in top))

    pred = np.mean([tc.gbm_fit_predict(tr, te, feats, seed=i) for i in range(5)], axis=0)
    tc.PRED_DIR.mkdir(exist_ok=True)
    np.save(tc.PRED_DIR / "gbm_oof.npy", oofs[0])           # repeat 0 = same folds as 03_train_fusion.py
    np.save(tc.PRED_DIR / "gbm_test.npy", pred)
    print("wrote", tc.write_submission(te, tc.subject_average(te, pred), "sub_gbm"))


if __name__ == "__main__":
    main()
