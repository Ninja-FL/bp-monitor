"""Step 4: combine the tree model and the fusion network, and write the submissions.

  python 04_blend.py

Writes two files:
  submissions/sub_blend.csv       - the standard blend
  submissions/sub_blend_aami.csv  - same, with high predictions pushed further up, for the
                                    case that the test set holds many more high-BP subjects
                                    than the training set (see README, "AAMI question")
"""
import numpy as np

import t1_common as tc

K_AAMI = 1.3            # how strongly the second file pushes high predictions up
SUBJECT_AVERAGE = True  # False = predict every recording on its own (no use of a subject's other recordings)


def weighted_mae(tr, pred, w):
    err = tc.W_SBP * np.abs(tr.sbp.values - pred[:, 0]) + tc.W_DBP * np.abs(tr.dbp.values - pred[:, 1])
    return float((err * w).sum() / w.sum())


def main():
    df = tc.load_data()
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    names = [n for n in ("gbm", "fusion") if (tc.PRED_DIR / f"{n}_oof.npy").exists()]
    if not names:
        raise SystemExit("No predictions in preds/. Run 02_train_gbm.py (and 03_train_fusion.py) first.")
    w_avg = 1.0 if SUBJECT_AVERAGE else 0.0
    oof = {n: np.load(tc.PRED_DIR / f"{n}_oof.npy") for n in names}
    tst = {n: np.load(tc.PRED_DIR / f"{n}_test.npy") for n in names}
    for n in names:
        print(f"{n:8s} alone: MAE {tc.score(tr, tc.subject_average(tr, oof[n], w_avg))['MAE']:.3f}")

    # weight of the network in the blend, chosen on out-of-fold predictions
    best_w, best = 0.0, np.inf
    if len(names) == 2:
        for w in np.arange(0, 1.01, 0.1):
            m = tc.score(tr, tc.subject_average(tr, (1 - w) * oof["gbm"] + w * oof["fusion"], w_avg))["MAE"]
            print(f"  network weight {w:.1f}: MAE {m:.3f}")
            if m < best - 1e-9:
                best_w, best = w, m
        mix = lambda d: (1 - best_w) * d["gbm"] + best_w * d["fusion"]
    else:
        mix = lambda d: d[names[0]]
    blend_oof, blend_te = tc.subject_average(tr, mix(oof), w_avg), tc.subject_average(te, mix(tst), w_avg)
    if SUBJECT_AVERAGE:
        print(f"\nblend, one value per subject          : MAE {tc.score(tr, blend_oof)['MAE']:.3f}")
        # the first round of a session reads a little higher than the later ones: add that pattern back
        off = tc.round_offsets(tr)
        blend_oof, blend_te = tc.add_round_offsets(tr, blend_oof, off), tc.add_round_offsets(te, blend_te, off)
    s = tc.score(tr, blend_oof)
    lo, hi = tc.bootstrap_mae(tr, blend_oof)
    print(f"final blend (network weight {best_w:.1f}): MAE {s['MAE']:.3f}  SBP {s['MAE_SBP']:.2f}  DBP {s['MAE_DBP']:.2f}  "
          f"-> leaderboard scale {s['LB_score']:.4f}")
    print(f"95% range for a different draw of subjects: {lo:.2f} to {hi:.2f}")
    tc.log_result("blend gbm+fusion", s, note=f"network weight {best_w:.1f}, subject-averaged + round pattern")

    # ---- what if the test set is enriched with high-BP subjects (AAMI/ISO 81060-2)? ----
    centre = np.array([tr.sbp.median(), tr.dbp.median()])
    w_aami, ones = tc.aami_weights(tr), np.ones(len(tr))
    alt_oof = tc.stretch_high(blend_oof, centre, K_AAMI)
    print("\nexpected MAE of each file under two assumptions about the test set:")
    print(f"{'':22s} {'test like training':>19s} {'test AAMI-enriched':>19s}")
    for name, p in (("sub_blend.csv", blend_oof), ("sub_blend_aami.csv", alt_oof)):
        a, b = weighted_mae(tr, p, ones), weighted_mae(tr, p, w_aami)
        print(f"{name:22s} {a:10.2f} ({1 / (1 + a):.3f}) {b:10.2f} ({1 / (1 + b):.3f})")

    print("\nwrote", tc.write_submission(te, blend_te, "sub_blend"))
    print("wrote", tc.write_submission(te, tc.stretch_high(blend_te, centre, K_AAMI), "sub_blend_aami"))


if __name__ == "__main__":
    main()
