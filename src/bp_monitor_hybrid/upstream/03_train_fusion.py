"""Step 3: multimodal fusion network.

One small encoder per modality, then a fusion layer that lets the modalities
inform each other:

  PPG   16-channel pulse shape (4 wavelengths x 4 sites), lined up on the pulse upstroke
  ECG   ECG beat + the 4 wavelength PPGs lined up on the R-peak (carries the heart-to-wrist delay)
  ACC   3-axis accelerometer lined up on the R-peak, plus posture / movement numbers
  TAB   demographics and the whole-minute numbers from 01_extract.py (heart rate, timing, pulse shape ...)

Each encoder turns its input into one 64-number "token". A Transformer layer
attends across the four tokens (attention fusion); `--fusion concat` simply
joins them instead. During training a modality is sometimes blanked out, so the
network still works when, say, the ECG is too noisy to use.

  python 03_train_fusion.py                       # all four modalities, attention fusion
  python 03_train_fusion.py --modalities tab,ppg  # ablation: leave modalities out
  python 03_train_fusion.py --quick               # 3 epochs, to check it runs

Outputs: preds/fusion_oof.npy, preds/fusion_test.npy, submissions/sub_fusion_nn.csv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import t1_common as tc

BP_MEAN = np.array([115.96, 75.62], dtype=np.float32)   # [SBP, DBP] training-set means
BP_SCALE = 12.0
LOSS_W = torch.tensor([tc.W_SBP, tc.W_DBP])
D = 64                                                   # token size

# whole-minute numbers given to the TAB branch next to the demographics (the same ones LightGBM uses)
TAB_SIGNAL = [c for c in tc.SIGNAL if c not in ("ecg_ok", "ecg_guided")]
ACC_SCALARS = ["acc_gx", "acc_gy", "acc_gz", "acc_move_med", "acc_move_p95", "acc_drift", "bcg_amp"]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class WaveEncoder(nn.Module):
    """1D CNN: (channels, 120 samples) -> one token of size D."""

    def __init__(self, in_ch: int, n_extra: int = 0, width: int = 48, dropout: float = 0.2):
        super().__init__()

        def block(i, o, k, s):
            return nn.Sequential(nn.Conv1d(i, o, k, stride=s, padding=k // 2), nn.BatchNorm1d(o), nn.GELU())

        # input = waveform and its slope, so 2 x in_ch channels
        self.conv = nn.Sequential(block(2 * in_ch, width, 7, 1), block(width, width, 5, 2),
                                  block(width, 2 * width, 5, 1), block(2 * width, 2 * width, 3, 2))
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * width + n_extra, D), nn.GELU())

    def forward(self, x, extra=None):
        dx = torch.diff(x, dim=-1, prepend=x[..., :1]) * 4.0
        h = self.conv(torch.cat([x, dx], dim=1))
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        if extra is not None:
            h = torch.cat([h, extra], dim=1)
        return self.out(h)


class FusionNet(nn.Module):
    def __init__(self, n_tab: int, n_acc: int, modalities=("tab", "ppg", "ecg", "acc"), fusion: str = "attention",
                 dropout: float = 0.2, p_drop_modality: float = 0.15):
        super().__init__()
        self.modalities, self.fusion, self.p_drop = tuple(modalities), fusion, p_drop_modality
        self.enc = nn.ModuleDict()
        if "tab" in modalities:
            self.enc["tab"] = nn.Sequential(nn.Linear(n_tab, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, D), nn.GELU())
        if "ppg" in modalities:
            self.enc["ppg"] = WaveEncoder(16, dropout=dropout)
        if "ecg" in modalities:
            self.enc["ecg"] = WaveEncoder(5, dropout=dropout)
        if "acc" in modalities:
            self.enc["acc"] = WaveEncoder(3, n_extra=n_acc, width=24, dropout=dropout)
        n = len(self.modalities)
        self.type_emb = nn.Parameter(torch.zeros(n, D))           # tells the fusion layer which token is which
        self.missing = nn.Parameter(torch.zeros(n, D))            # stands in for a blanked-out modality
        nn.init.normal_(self.type_emb, std=0.02)
        if fusion == "attention":
            self.cls = nn.Parameter(torch.zeros(1, 1, D))
            layer = nn.TransformerEncoderLayer(D, nhead=4, dim_feedforward=128, dropout=dropout,
                                               batch_first=True, norm_first=True, activation="gelu")
            self.mixer = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            head_in = D + n * D                                   # attention summary + the tokens themselves
        else:
            head_in = n * D
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_in, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, 2))

    def forward(self, b):
        toks = []
        for i, m in enumerate(self.modalities):
            if m == "tab":
                t = self.enc[m](b["tab"])
            elif m == "acc":
                t = self.enc[m](b["acc"], b["acc_sc"])
            else:
                t = self.enc[m](b[m])
            present = torch.ones(len(t), 1, device=t.device)
            if m == "ecg" or m == "acc":                          # both need usable R-peaks
                present = b["ecg_ok"]
            if self.training and m != "tab" and self.p_drop > 0:  # modality dropout
                present = present * (torch.rand(len(t), 1, device=t.device) > self.p_drop).float()
            toks.append(present * t + (1 - present) * self.missing[i])
        tok = torch.stack(toks, dim=1)                            # (batch, modalities, D)
        if self.fusion == "attention":
            z = torch.cat([self.cls.expand(len(tok), -1, -1), tok + self.type_emb], dim=1)
            z = self.mixer(z)
            feat = torch.cat([z[:, 0], tok.flatten(1)], dim=1)
        else:
            feat = tok.flatten(1)
        return self.head(feat)                                    # standardised [SBP, DBP]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _norm_wave(x):
    """Remove each channel's level and size: only the shape stays."""
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (x.std(axis=-1, keepdims=True) + 1e-6)


def make_arrays(df: pd.DataFrame, T: dict, stats: dict | None = None):
    """Arrays for the network. `stats` (means/SDs for the table columns) comes from the training rows."""
    tab_cols = tc.DEMO + TAB_SIGNAL
    tab = df[tab_cols].astype(float)
    acc_sc = df[ACC_SCALARS].astype(float)
    if stats is None:
        stats = {"tab": (tab.mean(), tab.std() + 1e-6), "acc": (acc_sc.mean(), acc_sc.std() + 1e-6)}
    miss = tab[TAB_SIGNAL].isna().astype(float).values            # flag for "could not be measured"
    tabz = ((tab - stats["tab"][0]) / stats["tab"][1]).clip(-5, 5).fillna(0).values
    accz = ((acc_sc - stats["acc"][0]) / stats["acc"][1]).clip(-5, 5).fillna(0).values
    ecg = T["ecg"].copy()
    ecg[:, :, 1:] = _norm_wave(ecg[:, :, 1:])
    ecg[:, :, :1] = ecg[:, :, :1] / (np.abs(ecg[:, :, :1]).max(axis=-1, keepdims=True) + 1e-6)
    out = {
        "ppg": _norm_wave(T["ppg"]), "ecg": ecg, "acc": np.clip(T["acc"] / 5.0, -5, 5),
        "tab": np.concatenate([tabz, miss], axis=1), "acc_sc": accz,
        "ecg_ok": df[["ecg_ok"]].fillna(0).values.astype(float),
        "y": (df[["sbp", "dbp"]].values.astype(float) - BP_MEAN) / BP_SCALE,
    }
    return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in out.items()}, stats


def take(d: dict, idx, window=None, device="cpu"):
    """Mini-batch. window=None picks a random 15-s quarter or the full minute for each sample (augmentation)."""
    b = {}
    for k, v in d.items():
        v = v[idx]
        if v.dim() == 4:                                          # (n, windows, channels, time)
            if window is None:
                w = torch.randint(0, v.shape[1], (len(v),))
                v = v[torch.arange(len(v)), w]
            else:
                v = v[:, window]
        b[k] = v.to(device)
    return b


def fit_predict(tr: dict, te: dict, args, seed: int, device: str) -> np.ndarray:
    """Train on `tr`, return predictions for `te` as (n, 2) [SBP, DBP] in mmHg."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FusionNet(tr["tab"].shape[1], tr["acc_sc"].shape[1], args.modalities, args.fusion).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    n, bs = len(tr["y"]), 64
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * int(np.ceil(n / bs)), pct_start=0.15)
    w = LOSS_W.to(device)
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            b = take(tr, idx, None, device)
            for k in ("ppg", "ecg", "acc"):
                b[k] = b[k] + 0.03 * torch.randn_like(b[k])
            loss = ((model(b) - b["y"]).abs() * w).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for window in range(tr["ppg"].shape[1]):                  # average over the full minute and its 4 quarters
            p = torch.cat([model(take(te, torch.arange(i, min(i + 512, len(te["y"]))), window, device)).cpu()
                           for i in range(0, len(te["y"]), 512)])
            preds.append(p.numpy())
    return np.mean(preds, axis=0) * BP_SCALE + BP_MEAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modalities", default="tab,ppg,ecg,acc")
    ap.add_argument("--fusion", choices=["attention", "concat"], default="attention")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seeds", type=int, default=3, help="networks averaged per fold and for the final prediction")
    ap.add_argument("--name", default="fusion")
    ap.add_argument("--cv-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.modalities = tuple(args.modalities.split(","))
    if args.quick:
        args.epochs, args.seeds = 3, 1
    device = pick_device()
    print(f"modalities={args.modalities}  fusion={args.fusion}  epochs={args.epochs}  seeds={args.seeds}  device={device}")

    df, T = tc.load_data(templates=True)
    is_tr, is_te = (df.split == "train").values, (df.split == "test").values
    tr_df, te_df = df[is_tr].reset_index(drop=True), df[is_te].reset_index(drop=True)
    Ttr, Tte = {k: v[is_tr] for k, v in T.items()}, {k: v[is_te] for k, v in T.items()}

    oof = np.zeros((len(tr_df), 2))
    t0 = time.time()
    for k, (a, b) in enumerate(tc.subject_folds(tr_df.pid, 5, seed=0)):
        tr, stats = make_arrays(tr_df.iloc[a], {m: v[a] for m, v in Ttr.items()})
        va, _ = make_arrays(tr_df.iloc[b], {m: v[b] for m, v in Ttr.items()}, stats)
        oof[b] = np.mean([fit_predict(tr, va, args, seed=10 * k + s, device=device) for s in range(args.seeds)], axis=0)
        print(f"  fold {k}: MAE {tc.score(tr_df.iloc[b], oof[b])['MAE']:.3f}   ({time.time() - t0:.0f}s)", flush=True)
    s_raw, s_avg = tc.score(tr_df, oof), tc.score(tr_df, tc.subject_average(tr_df, oof))
    print(f"CV per recording : MAE {s_raw['MAE']:.3f}")
    print(f"CV subject-avg   : MAE {s_avg['MAE']:.3f}  (SBP {s_avg['MAE_SBP']:.2f}, DBP {s_avg['MAE_DBP']:.2f}; "
          f"leaderboard scale {s_avg['LB_score']:.4f})")
    if args.quick:
        return
    tc.PRED_DIR.mkdir(exist_ok=True)
    np.save(tc.PRED_DIR / f"{args.name}_oof.npy", oof)
    tc.log_result(f"nn_{args.name}", s_avg, note=f"{'+'.join(args.modalities)}, {args.fusion} fusion, subject-averaged, 5-fold CV")
    if args.cv_only:
        return

    tr, stats = make_arrays(tr_df, Ttr)
    te, _ = make_arrays(te_df, Tte, stats)
    pred = np.mean([fit_predict(tr, te, args, seed=1000 + s, device=device) for s in range(max(args.seeds, 5))], axis=0)
    np.save(tc.PRED_DIR / f"{args.name}_test.npy", pred)
    print("wrote", tc.write_submission(te_df, tc.subject_average(te_df, pred), f"sub_{args.name}_nn"))


if __name__ == "__main__":
    main()
