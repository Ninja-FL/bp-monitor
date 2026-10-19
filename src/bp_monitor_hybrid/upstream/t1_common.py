"""Shared helpers for BHI 2026 Data Challenge, Track 1 (snapshot BP from PPG + ECG + accelerometer).

  load_data()        - the table and beat templates made by 01_extract.py
  feature groups     - DEMO, PPG, ECG, ACC column lists (one per modality)
  competition_metric - 0.6*|SBP error| + 0.4*|DBP error|, averaged over recordings
  subject_folds      - cross-validation that never splits a subject
  subject_average    - pull each subject's predictions towards that subject's mean
  write_submission   - CSV that matches Sample_Submission.csv exactly

Column order warning: Data_Loader.py / Baseline.py use [DBP, SBP]; the submission
wants Predicted_SBP first. Everything here uses [SBP, DBP] and named columns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
SUB_DIR = ROOT / "submissions"
PRED_DIR = ROOT / "preds"
SAMPLE_SUB = ROOT / "Sample_Submission.csv"
W_SBP, W_DBP = 0.6, 0.4
WAVELENGTHS = ("IR", "R", "G", "B")
SHAPE = ("rise", "w25", "w50", "w75", "slope", "dia_area", "t_dn", "dn_h", "b_a", "c_a", "d_a", "late_h", "skew")

# ---- one list of columns per modality ------------------------------------- #
DEMO = ["age", "male", "height", "weight", "bmi", "med_his_yes", "med_today_yes", "med_type_num", "round"]
PPG = (["hr_ppg", "ppg_regular", "ppg_ibi_sd", "ppg_ibi_rmssd", "ppg_beat_q", "ppg_keep_frac"]
       + [f"{w}_{k}" for w in WAVELENGTHS for k in ("dc_log", "pi_log", "q", "site_spread", "up_t") + SHAPE]
       + [f"{p}_{a}_{b}" for p in ("dc", "pi", "dup", "xd") for a, b in (("R", "IR"), ("G", "IR"), ("B", "IR"), ("B", "G"))]
       + [f"{w}_{k}" for w in ("IR", "G") for k in ("lf_rel", "resp_rel", "amp_cv")]
       + [f"{w}_{k}" for w in WAVELENGTHS for k in ("site2_delay", "site3_delay", "site4_delay", "site_delay_range")])
ECG = (["ecg_ok", "ecg_guided", "ecg_shape_q", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "pat_beat_med", "pat_beat_sd"]
       + [f"{w}_pat_{k}" for w in WAVELENGTHS for k in ("foot", "up", "peak")]
       + [f"{p}_{a}_{b}" for p in ("dpat", "dfoot") for a, b in (("R", "IR"), ("G", "IR"), ("B", "IR"), ("B", "G"))])
ACC = ["acc_gx", "acc_gy", "acc_gz", "acc_g", "acc_move_med", "acc_move_p95", "acc_drift", "bcg_amp"]
SIGNAL = PPG + ECG + ACC


def load_data(templates: bool = False):
    """Table with one row per recording (+ optionally the beat templates, same row order)."""
    f = CACHE / "features.csv"
    if not f.exists():
        raise SystemExit("cache/features.csv not found - run  python 01_extract.py  first")
    df = pd.read_csv(f, dtype={"pid": str, "med_type": str})
    extra = pd.DataFrame({
        "male": df["sex"].astype(str).str.startswith("m").astype(int),
        "bmi": df["weight"] / (df["height"] / 100) ** 2,
        "med_his_yes": df["med_his"].astype(str).str.startswith("y").astype(int),
        "med_today_yes": df["med_today"].astype(str).str.startswith("y").astype(int),
        "med_type_num": pd.to_numeric(df["med_type"], errors="coerce"),
    }, index=df.index)
    missing = pd.DataFrame(np.nan, index=df.index, columns=[c for c in SIGNAL if c not in df])
    df = pd.concat([df, extra, missing], axis=1)
    if not templates:
        return df
    z = np.load(CACHE / "templates.npz")
    T = {k: z[k].astype(np.float32) for k in ("ppg", "ecg", "acc")}
    assert len(T["ppg"]) == len(df)
    return df, T


def add_subject_means(df: pd.DataFrame, cols) -> tuple[pd.DataFrame, list]:
    """Add each subject's average of the signal features over all of their recordings.

    Blood pressure barely changes between a subject's 4-5 recordings, so the
    average of four minutes of signal is a steadier description than one minute.
    Uses signals only (no labels), so it is computed the same way for test subjects.
    """
    means = df.groupby("pid")[list(cols)].transform("mean")
    means.columns = [f"sm_{c}" for c in cols]
    return pd.concat([df, means], axis=1), list(means.columns)


GBM_PARAMS = dict(objective="huber", alpha=10.0, n_estimators=500, learning_rate=0.03, num_leaves=8,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, verbose=-1)


def gbm_fit_predict(tr: pd.DataFrame, va: pd.DataFrame, feats, seed: int = 0) -> np.ndarray:
    """Train LightGBM on `tr`, predict `va`. Returns (n, 2) = [SBP, DBP]."""
    import lightgbm as lgb
    out = [lgb.LGBMRegressor(**GBM_PARAMS, random_state=seed).fit(tr[feats], tr[t]).predict(va[feats]) for t in ("sbp", "dbp")]
    return np.c_[out[0], out[1]]


def competition_metric(sbp, dbp, pred_sbp, pred_dbp) -> dict:
    es, ed = float(np.mean(np.abs(sbp - pred_sbp))), float(np.mean(np.abs(dbp - pred_dbp)))
    mae = W_SBP * es + W_DBP * ed
    return {"MAE_SBP": es, "MAE_DBP": ed, "MAE": mae, "LB_score": 1 / (1 + mae)}


def score(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """pred is (n, 2) = [SBP, DBP]."""
    return competition_metric(df["sbp"].values, df["dbp"].values, pred[:, 0], pred[:, 1])


def subject_folds(pids: pd.Series, n_splits: int = 5, seed: int = 0):
    """Yield (train_idx, valid_idx); all recordings of a subject stay on one side."""
    uniq = np.array(sorted(pids.unique()))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % n_splits))
    f = pids.map(fold_of).values
    for k in range(n_splits):
        yield np.where(f != k)[0], np.where(f == k)[0]


def subject_average(df: pd.DataFrame, pred: np.ndarray, w: float = 1.0) -> np.ndarray:
    """Move each prediction towards the mean prediction of the same subject.

    w=1 gives every recording of a subject the same value; w=0 changes nothing.
    """
    p = pd.DataFrame(pred, index=df.index)
    m = p.groupby(df["pid"].values).transform("mean").values
    return (1 - w) * pred + w * m


def round_offsets(tr: pd.DataFrame) -> pd.DataFrame:
    """Typical difference between each round's BP and the subject's own average.

    The first reading of a session tends to be the highest (people settle down), so
    round 1 sits about 1 mmHg above a subject's mean SBP and later rounds below it.
    """
    dev = tr[["sbp", "dbp"]] - tr.groupby("pid")[["sbp", "dbp"]].transform("mean")
    return dev.groupby(tr["round"]).median()


def add_round_offsets(df: pd.DataFrame, pred: np.ndarray, offsets: pd.DataFrame) -> np.ndarray:
    """Add the round pattern to subject-level predictions without moving each subject's mean."""
    add = offsets.reindex(df["round"].values).fillna(0.0).values
    add = add - pd.DataFrame(add).groupby(df["pid"].values).transform("mean").values
    return pred + add


def aami_weights(tr: pd.DataFrame) -> np.ndarray:
    """Weights that make the training subjects look like an AAMI/ISO 81060-2 validation set.

    The standard asks for at least 5% of readings with SBP <= 100, 5% >= 160 and 20% >= 140,
    and 5% with DBP <= 60, 5% >= 100 and 20% >= 85. The training set has far fewer high
    readings, so those subjects are weighted up. Used only to answer "what would the
    score be if the test set really is enriched like that?".
    """
    w = np.ones(len(tr))
    for col, edges in (("sbp", [100, 140, 160]), ("dbp", [60, 85, 100])):
        b = np.digitize(tr.groupby("pid")[col].transform("mean"), edges)
        have = np.bincount(b, minlength=4) / len(tr)
        want = np.maximum(have, [0.05, 0, 0.15, 0.05])
        want[1] = 1 - want[0] - want[2] - want[3]
        w = np.maximum(w, (want / have)[b])
    return w / w.mean()


def stretch_high(pred: np.ndarray, centre: np.ndarray, k: float) -> np.ndarray:
    """Push predictions that are above `centre` further up by the factor k (k=1 changes nothing)."""
    return np.where(pred > centre, centre + k * (pred - centre), pred)


def bootstrap_mae(df: pd.DataFrame, pred: np.ndarray, n: int = 500, seed: int = 0):
    """95% range of the score if a different set of subjects had been drawn."""
    err = W_SBP * np.abs(df["sbp"].values - pred[:, 0]) + W_DBP * np.abs(df["dbp"].values - pred[:, 1])
    g = pd.Series(err).groupby(df["pid"].values).agg(["sum", "count"]).values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = g[rng.integers(0, len(g), len(g))]
        out.append(s[:, 0].sum() / s[:, 1].sum())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def write_submission(test_df: pd.DataFrame, pred: np.ndarray, name: str) -> Path:
    sub = pd.DataFrame({"ID": test_df["ID"].values, "Predicted_SBP": pred[:, 0], "Predicted_DBP": pred[:, 1]})
    sample = pd.read_csv(SAMPLE_SUB)
    assert set(sub["ID"]) == set(sample["ID"]), "IDs do not match Sample_Submission.csv"
    out = sample[["ID"]].merge(sub, on="ID", how="left")          # same rows, same order as the sample
    assert len(out) == len(sample) and out["ID"].is_unique
    assert np.isfinite(out[["Predicted_SBP", "Predicted_DBP"]].values).all(), "missing predictions"
    assert (out["Predicted_SBP"] > out["Predicted_DBP"]).all(), "SBP should be above DBP - columns swapped?"
    SUB_DIR.mkdir(exist_ok=True)
    path = SUB_DIR / f"{name}.csv"
    out.round(2).to_csv(path, index=False)
    return path


def log_result(name: str, s: dict, note: str = "") -> None:
    path = ROOT / "experiments_log.csv"
    row = pd.DataFrame([{"when": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "model": name,
                         "MAE_SBP": round(s["MAE_SBP"], 3), "MAE_DBP": round(s["MAE_DBP"], 3),
                         "MAE": round(s["MAE"], 3), "LB_scale": round(s["LB_score"], 4), "note": note}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
