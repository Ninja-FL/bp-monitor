"""Step 1: turn every 1-minute recording into compact, model-ready inputs.

For each recording (one "round" of one subject) this script produces

  * heartbeat-averaged waveforms ("templates"), 1.2 s long at 100 Hz:
      - ppg : 16 PPG channels, lined up on the PPG pulse upstroke        (pulse shape)
      - ecg : ECG + the 4 wavelength-averaged PPGs, lined up on the ECG R-peak
              (heart-to-wrist delay, i.e. pulse arrival time)
      - acc : 3 accelerometer axes, lined up on the R-peak               (tiny heartbeat recoil)
    each for the whole minute and for its four 15-second quarters, and
  * a table of numbers: heart rate and its variability, pulse arrival times per
    wavelength, pulse-shape measures, ECG beat shape (QRS width and height, QT
    interval, T wave), signal strength per wavelength, motion and posture,
    signal-quality scores, and the demographics.

All files are read with the organisers' Data_Loader.py (load_subject_segments), so
IDs, targets and demographics are exactly theirs. Data_Loader.py needs torch and
pytorch_lightning installed. Results are stored in cache/ so the training scripts
start in seconds.

  python 01_extract.py            # all subjects, uses every CPU core, resumable
  python 01_extract.py --limit 20 # quick test on 20 subjects per folder
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from Data_Loader import ACC_CHANNELS, PPG_CHANNELS, load_subject_segments   # the organisers' loader

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
PARTS = CACHE / "parts"                     # one small file per subject, so an interrupted run can resume
FS, ACC_FS, TFS = 500, 100, 100          # signal, accelerometer and template sampling rates (Hz)
WAVELENGTHS = ("IR", "R", "G", "B")
CHANNELS = PPG_CHANNELS + ["ECG"] + ACC_CHANNELS   # 16 PPG (IR, R, G, B x 4 sites), ECG, 3 accelerometer axes
PRE_P, POST_P = 0.3, 0.9                   # PPG template window around the pulse upstroke (s)
PRE_R, POST_R = 0.2, 1.0                   # ECG-aligned window around the R-peak (s)
TLEN = int((PRE_P + POST_P) * TFS)         # 120 samples
N_WIN = 5                                  # whole minute + four quarters


def _bandpass(x, lo, hi, fs, order=2):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=-1)


# --------------------------------------------------------------------------- #
# Beat detection
# --------------------------------------------------------------------------- #
def detect_r_peaks(ecg):
    """R-peak sample positions plus two quality scores (shape consistency, rhythm regularity)."""
    e = _bandpass(ecg, 5, 35, FS)
    env = np.sqrt(np.convolve(e ** 2, np.ones(50) / 50, mode="same"))
    win_max = env[: len(env) // 1000 * 1000].reshape(-1, 1000).max(axis=1)   # 2-second blocks
    thr = 0.35 * np.median(win_max)
    pk, _ = find_peaks(env, distance=int(0.3 * FS), height=thr)
    pk = pk[(pk > 100) & (pk < len(e) - 100)]
    if len(pk) < 10:
        return pk, 0.0, 0.0, e
    seg = np.stack([e[p - 60:p + 60] for p in pk])
    tmpl = np.median(seg, axis=0)
    sign = 1.0 if abs(tmpl.max()) >= abs(tmpl.min()) else -1.0
    pk = np.array([p - 40 + int(np.argmax(sign * e[p - 40:p + 40])) for p in pk])
    pk = np.unique(pk[(pk > 100) & (pk < len(e) - 100)])
    seg = np.stack([e[p - 60:p + 60] for p in pk])
    tmpl = np.median(seg, axis=0)
    cors = np.array([np.corrcoef(s, tmpl)[0, 1] for s in seg])
    rr = np.diff(pk) / FS
    regular = float(np.mean(np.abs(rr - np.median(rr)) < 0.2 * np.median(rr))) if len(rr) else 0.0
    return pk, float(np.nanmedian(cors)), regular, e * sign


def guided_r_peaks(e, ppg_up):
    """Fallback for noisy ECG: look for the R-peak in the 50-450 ms before each PPG upstroke.

    Tries both ECG polarities and keeps the one whose heart-to-pulse delay is most consistent.
    Returns (R-peak positions, share of beats with a consistent delay, signed ECG).
    """
    best = (np.array([], dtype=int), 0.0, e)
    a, b = int(0.45 * FS), int(0.05 * FS)
    ups = ppg_up[(ppg_up - a > 0) & (ppg_up < len(e))]
    if len(ups) < 10:
        return best
    for sign in (1.0, -1.0):
        cand = np.array([u - a + int(np.argmax(sign * e[u - a:u - b])) for u in ups])
        delay = ups - cand
        okb = np.abs(delay - np.median(delay)) < 0.03 * FS
        if okb.mean() > best[1]:
            best = (cand[okb], float(okb.mean()), e * sign)
    return best


def detect_ppg_beats(ref):
    """Positions of the steepest upstroke of each pulse in a clean reference PPG."""
    r = _bandpass(ref, 0.5, 5, FS)
    ac = np.correlate(r[::5], r[::5], "full")[len(r[::5]) - 1:]            # at 100 Hz
    ac /= ac[0] + 1e-12
    lo, hi = int(0.33 * 100), int(1.6 * 100)
    lag = lo + int(np.argmax(ac[lo:hi]))
    period = lag / 100.0
    d = np.gradient(r)
    pk, _ = find_peaks(d, distance=max(int(0.6 * period * FS), int(0.25 * FS)), height=0.3 * np.percentile(d, 98))
    return pk, period, float(ac[lag])


def _stack(sig, centres, pre, post, fs):
    """Cut windows [c-pre, c+post] out of sig (channels x time). Returns beats x channels x samples."""
    a, b = int(pre * fs), int(post * fs)
    ok = centres[(centres - a >= 0) & (centres + b <= sig.shape[-1])]
    if len(ok) == 0:
        return np.zeros((0, sig.shape[0], a + b))
    idx = ok[:, None] + np.arange(-a, b)[None, :]
    return sig[:, idx].transpose(1, 0, 2), ok


def _template(beats, keep):
    """Average the kept beats; fall back to all beats if too few survive."""
    if beats.shape[0] == 0:
        return np.zeros(beats.shape[1:])
    use = beats[keep] if keep.sum() >= 3 else beats
    return use.mean(axis=0)


def _resample(t, n=TLEN):
    """Reduce a template from 500 Hz to 100 Hz by averaging neighbouring samples."""
    step = t.shape[-1] // n
    return t[..., : n * step].reshape(*t.shape[:-1], n, step).mean(axis=-1)


# --------------------------------------------------------------------------- #
# Numbers describing one averaged pulse
# --------------------------------------------------------------------------- #
SHAPE_KEYS = ("rise", "w25", "w50", "w75", "slope", "dia_area", "t_dn", "dn_h", "b_a", "c_a", "d_a", "late_h", "skew")


def pulse_shape(t, period, **kw):
    """_pulse_shape, but an unusable pulse gives empty values instead of stopping the run."""
    try:
        return _pulse_shape(t, period, **kw)
    except (ValueError, IndexError):
        return {k: np.nan for k in SHAPE_KEYS}, np.nan, np.nan, np.nan


def _pulse_shape(t, period, fs=FS, pre=PRE_P, half=0.1):
    """Shape measures of one averaged pulse (t is 1-D, upstroke within `half` seconds of `pre`).

    `period` is the time between heartbeats; measurements stop there so the next pulse is not counted.
    """
    out = {}
    i0, h = int(pre * fs), int(half * fs)
    d1 = np.gradient(t) * fs
    up = i0 - h + int(np.argmax(d1[i0 - h: i0 + h]))
    f0 = max(0, up - int(0.25 * fs))
    foot = f0 + int(np.argmin(t[f0: up + 1]))
    peak = up + int(np.argmax(t[up: up + int(0.4 * fs)]))
    amp = t[peak] - t[foot]
    if amp <= 0 or peak <= foot:
        return {k: np.nan for k in SHAPE_KEYS}, np.nan, np.nan, np.nan
    x = (t - t[foot]) / amp
    end = foot + int(min(period, 0.85) * fs)
    seg = x[foot: end]
    out["rise"] = (peak - foot) / fs
    for lv in (25, 50, 75):
        start = np.argmax(seg > lv / 100)                               # first crossing on the way up
        below = np.where(seg[peak - foot:] < lv / 100)[0]               # first crossing on the way down
        out[f"w{lv}"] = (peak - foot + below[0] - start) / fs if len(below) else (len(seg) - start) / fs
    out["slope"] = d1[up] / amp                                      # steepness of the upstroke (1/s)
    tot = np.clip(seg, 0, None).sum()
    out["dia_area"] = np.clip(x[peak: end], 0, None).sum() / (tot + 1e-9)
    d2 = np.gradient(np.gradient(x)) * fs * fs
    # dicrotic notch region: strongest upward curvature 0.1-0.45 s after the peak
    lo, hi = peak + int(0.08 * fs), min(peak + int(0.45 * fs), end - int(0.05 * fs), len(x) - 1)
    if hi > lo + 5:
        dn = lo + int(np.argmax(d2[lo:hi]))
        out["t_dn"], out["dn_h"] = (dn - foot) / fs, x[dn]
    else:
        out["t_dn"], out["dn_h"] = np.nan, np.nan
    # second-derivative waves around the upstroke (classic "ageing index" ingredients)
    a0 = max(0, foot - int(0.05 * fs))
    a_i = a0 + int(np.argmax(d2[a0: up + 1]))
    b_i = up + int(np.argmin(d2[up: up + int(0.15 * fs)]))
    a, b = d2[a_i], d2[b_i]
    c_i = b_i + int(np.argmax(d2[b_i: b_i + int(0.12 * fs)]))
    d_seg = d2[c_i: c_i + int(0.15 * fs)]
    out["b_a"] = b / (a + 1e-9)
    out["c_a"] = d2[c_i] / (a + 1e-9)
    out["d_a"] = (d_seg.min() if len(d_seg) else np.nan) / (a + 1e-9)
    out["late_h"] = x[min(peak + int(0.2 * fs), len(x) - 1)]          # height 0.2 s after the peak
    sm = seg - seg.mean()
    out["skew"] = float((sm ** 3).mean() / (seg.std() ** 3 + 1e-9))
    # tangent-intersect foot time (robust arrival time), in samples relative to window start
    foot_tan = up - (t[up] - t[foot]) / (d1[up] / fs + 1e-12)
    return out, foot_tan, up, peak


def xcorr_delay(a, b, max_lag=25):
    """How much later (ms, positive) pulse b rises than pulse a, to a fraction of a sample."""
    a, b = a - a.mean(), b - b.mean()
    core = a[max_lag:-max_lag]
    c = np.array([np.dot(core, b[max_lag + l: len(b) - max_lag + l]) for l in range(-max_lag, max_lag + 1)])
    i = int(np.argmax(c))
    frac = 0.0
    if 0 < i < len(c) - 1:
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        frac = 0.5 * (c[i - 1] - c[i + 1]) / den if abs(den) > 1e-12 else 0.0
    return (i - max_lag + frac) / FS * 1000


def band_power(x, fs, bands):
    """Power of x in each (lo, hi) frequency band, after removing a straight-line trend."""
    n = len(x)
    t = np.arange(n)
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    fr = np.fft.rfftfreq(n, 1 / fs)
    return [float(spec[(fr >= lo) & (fr < hi)].sum()) for lo, hi in bands]


ECG_SHAPE_KEYS = ("ecg_r_amp_log", "ecg_rs_amp_log", "ecg_q_rel", "ecg_s_rel", "ecg_qrs_ms", "ecg_qt_ms",
                  "ecg_qtc", "ecg_t_rel", "ecg_t_peak_ms", "ecg_st_rel")


def ecg_shape(t, scale, rr):
    """Shape of the averaged ECG beat (500 Hz, R-peak at PRE_R s, pointing up).

    scale converts template units back to raw ECG counts; rr is the beat interval (s).
    Heart-muscle thickening from long-term high BP shows as taller QRS complexes,
    a wider QRS, a longer QT interval and changes in the ST level and T wave.
    """
    out = dict.fromkeys(ECG_SHAPE_KEYS, np.nan)
    ms = lambda n: int(n / 1000 * FS)                     # milliseconds -> samples
    r = int(PRE_R * FS)
    x = t - np.median(t[r - ms(100): r - ms(60)])         # baseline just before the QRS
    ramp = x[r]
    if not np.isfinite(ramp) or ramp <= 0:
        return out
    dx = np.gradient(x)
    thr = 0.12 * np.abs(dx[r - ms(60): r + ms(60)]).max()
    qi = r - ms(60) + int(np.argmin(x[r - ms(60): r + 1]))   # Q-wave low point
    si = r + int(np.argmin(x[r: r + ms(60)]))                # S-wave low point
    on = qi                                                  # QRS start: back to the flat baseline
    while on > r - ms(120) and (abs(dx[on]) > thr or abs(x[on]) > 0.05 * ramp):
        on -= 1
    off = si                                                 # QRS end (J point): slope flattens
    while off < r + ms(120) and abs(dx[off]) > thr:
        off += 1
    t_lo, t_hi = off + ms(50), min(r + ms(int(min(0.55, 0.75 * rr) * 1000)), len(x) - 2)
    if t_hi <= t_lo + ms(40):
        return out
    tp = t_lo + int(np.argmax(np.abs(x[t_lo:t_hi])))         # T-wave peak (either polarity)
    sgn = np.sign(x[tp]) or 1.0
    after = dx[tp: t_hi + ms(150)] * -sgn                     # steepest return towards baseline
    i = tp + int(np.argmax(after)) if len(after) else tp
    t_end = i + (0 - x[i]) / dx[i] if abs(dx[i]) > 1e-12 else np.nan   # tangent meets the baseline
    out.update({
        "ecg_r_amp_log": float(np.log(ramp * scale + 1e-9)),
        "ecg_rs_amp_log": float(np.log((ramp + max(0.0, -x[si])) * scale + 1e-9)),
        "ecg_q_rel": float(max(0.0, -x[qi]) / ramp),
        "ecg_s_rel": float(max(0.0, -x[si]) / ramp),
        "ecg_qrs_ms": (off - on) / FS * 1000,
        "ecg_t_rel": float(x[tp] / ramp),
        "ecg_t_peak_ms": (tp - r) / FS * 1000,
        "ecg_st_rel": float(x[min(off + ms(60), len(x) - 1)] / ramp),
    })
    qt = (t_end - on) / FS if np.isfinite(t_end) else np.nan
    if 0.25 <= qt <= 0.6:                                     # keep physiologically plausible QT only
        out["ecg_qt_ms"], out["ecg_qtc"] = qt * 1000, qt / np.sqrt(rr) * 1000   # Bazett-corrected QT
    return out


# --------------------------------------------------------------------------- #
# One recording
# --------------------------------------------------------------------------- #
def process_round(sig):
    """sig: {channel name: 1-D array} for one recording, as returned by Data_Loader (signal_map)."""
    f = {}
    P = np.stack([sig[ch] for ch in PPG_CHANNELS]).astype(np.float64)  # 16 x 30000, raw light intensity
    dc = np.median(P, axis=1)
    # More blood -> less light, so flip the sign: pulses point up. Dividing by the
    # steady level makes strength comparable across wavelengths and people.
    ac = _bandpass(-P, 0.5, 10, FS) / dc[:, None]
    ecg_raw = sig["ECG"].astype(np.float64)
    # the accelerometer runs at 100 Hz; Data_Loader pads it with zeros to the PPG length, so keep the real 60 s
    acc = np.stack([sig[a][: ACC_FS * 60] for a in ACC_CHANNELS]).astype(np.float64)

    # ---- accelerometer: posture (gravity direction) and movement ----
    g = acc.mean(axis=1)
    gn = np.linalg.norm(g) + 1e-9
    f["acc_gx"], f["acc_gy"], f["acc_gz"], f["acc_g"] = g[0] / gn, g[1] / gn, g[2] / gn, gn
    mag = np.linalg.norm(acc - g[:, None], axis=0)
    f["acc_move_med"], f["acc_move_p95"] = float(np.median(mag)), float(np.percentile(mag, 95))
    f["acc_drift"] = float(np.linalg.norm(acc[:, :500].mean(axis=1) - acc[:, -500:].mean(axis=1)))
    acc_bp = _bandpass(acc, 1, 20, ACC_FS)

    # ---- PPG beats from a reference built from all channels ----
    z = ac / (ac.std(axis=1, keepdims=True) + 1e-12)
    ref = np.median(z, axis=0)
    pb, period, ppg_reg = detect_ppg_beats(ref)
    f["hr_ppg"], f["ppg_regular"] = 60.0 / period, ppg_reg

    # ---- ECG beats ----
    rp, ecg_q, ecg_reg, ecg_f = detect_r_peaks(ecg_raw)
    rr = np.diff(rp) / FS if len(rp) > 1 else np.array([])
    hr_ecg = 60.0 / np.median(rr) if len(rr) > 3 else np.nan
    f["hr_ecg"], f["ecg_shape_q"], f["ecg_regular"] = hr_ecg, ecg_q, ecg_reg
    f["hr_gap"] = abs(hr_ecg - f["hr_ppg"]) if np.isfinite(hr_ecg) else np.nan
    ecg_ok = bool(np.isfinite(hr_ecg) and ecg_q > 0.8 and ecg_reg > 0.7 and f["hr_gap"] < 8)
    f["ecg_guided"], f["ecg_guided_frac"] = 0, np.nan
    if not ecg_ok:
        # ECG too noisy to stand alone: use the PPG beats to tell us where to look
        rp_g, frac, ecg_g = guided_r_peaks(ecg_f, pb)
        f["ecg_guided_frac"] = frac
        if frac > 0.7 and len(rp_g) >= 15:
            rp, ecg_f, ecg_ok, f["ecg_guided"] = rp_g, ecg_g, True, 1
            rr = np.diff(rp) / FS
    f["ecg_ok"] = int(ecg_ok)
    e0 = _bandpass(ecg_raw, 5, 35, FS)
    ecg_sign = -1.0 if len(rp) and np.median(e0[rp]) < 0 else 1.0     # so the R-peak points up in the template
    good = rr[np.abs(rr - np.median(rr)) < 0.2 * np.median(rr)] if len(rr) > 3 else np.array([])
    if ecg_ok and len(good) > 10:
        dif = np.diff(good)
        f["hrv_sdnn"], f["hrv_rmssd"] = float(good.std() * 1000), float(np.sqrt((dif ** 2).mean()) * 1000)
        f["hrv_pnn50"] = float((np.abs(dif) > 0.05).mean())
    else:
        f["hrv_sdnn"] = f["hrv_rmssd"] = f["hrv_pnn50"] = np.nan
    ibi = np.diff(pb) / FS
    ibi = ibi[np.abs(ibi - np.median(ibi)) < 0.2 * np.median(ibi)] if len(ibi) > 3 else ibi
    f["ppg_ibi_sd"] = float(ibi.std() * 1000) if len(ibi) > 3 else np.nan
    f["ppg_ibi_rmssd"] = float(np.sqrt((np.diff(ibi) ** 2).mean()) * 1000) if len(ibi) > 4 else np.nan

    # ---- signal strength per channel ----
    amp = np.percentile(ac, 97.5, axis=1) - np.percentile(ac, 2.5, axis=1)

    # ---- templates: whole minute (window 0) and four quarters (1-4) ----
    T_ppg = np.zeros((N_WIN, 16, TLEN), np.float32)
    T_ecg = np.zeros((N_WIN, 5, TLEN), np.float32)
    T_acc = np.zeros((N_WIN, 3, TLEN), np.float32)
    wl = np.stack([ac[i * 4:(i + 1) * 4].mean(axis=0) for i in range(4)])     # 4 wavelength-averaged PPGs
    ecg_m = _bandpass(ecg_raw, 0.7, 40, FS) * ecg_sign              # R-peak always points up
    ecg_scale = np.percentile(np.abs(ecg_m), 99.5) + 1e-9            # raw ECG counts per template unit
    ecg_m = ecg_m / ecg_scale
    sigR = np.vstack([ecg_m[None], wl])

    res = _stack(ac, pb, PRE_P, POST_P, FS)
    full_ppg_500 = None
    if isinstance(res, tuple):
        beats, ctr = res
        refb = _stack(ref[None], ctr, PRE_P, POST_P, FS)[0][:, 0]
        med = np.median(refb, axis=0)
        cor = np.array([np.corrcoef(b, med)[0, 1] for b in refb])
        keep = cor > 0.8
        f["ppg_beats"], f["ppg_beat_q"], f["ppg_keep_frac"] = len(ctr), float(np.nanmedian(cor)), float(keep.mean())
        full_ppg_500 = _template(beats, keep)
        T_ppg[0] = _resample(full_ppg_500) * 1000
        for q in range(4):
            inq = (ctr >= q * 15 * FS) & (ctr < (q + 1) * 15 * FS)
            T_ppg[q + 1] = _resample(_template(beats[inq], keep[inq])) * 1000 if inq.sum() >= 3 else T_ppg[0]
        # consistency of each channel's beats with its own average
        chq = [np.nanmedian([np.corrcoef(b, full_ppg_500[c])[0, 1] for b in beats[keep][:40, c]]) if keep.sum() >= 3 else np.nan
               for c in range(16)]
    else:
        f["ppg_beats"], f["ppg_beat_q"], f["ppg_keep_frac"] = 0, np.nan, np.nan
        chq = [np.nan] * 16

    full_r_500 = None
    if ecg_ok:
        res = _stack(sigR, rp, PRE_R, POST_R, FS)
        if isinstance(res, tuple):
            beats, ctr = res
            med = np.median(beats[:, 1], axis=0)                              # IR-average PPG
            cor = np.array([np.corrcoef(b, med)[0, 1] for b in beats[:, 1]])
            keep = cor > 0.7
            full_r_500 = _template(beats, keep)
            sc = np.array([1.0, 1000, 1000, 1000, 1000])[:, None]
            T_ecg[0] = _resample(full_r_500) * sc
            a100 = _stack(acc_bp, (ctr / FS * ACC_FS).astype(int), PRE_R, POST_R, ACC_FS)
            if isinstance(a100, tuple):
                T_acc[0] = a100[0].mean(axis=0)
            for q in range(4):
                inq = (ctr >= q * 15 * FS) & (ctr < (q + 1) * 15 * FS)
                T_ecg[q + 1] = _resample(_template(beats[inq], keep[inq])) * sc if inq.sum() >= 3 else T_ecg[0]
                c100 = (ctr[inq] / FS * ACC_FS).astype(int)
                a = _stack(acc_bp, c100, PRE_R, POST_R, ACC_FS)
                T_acc[q + 1] = a[0].mean(axis=0) if isinstance(a, tuple) and len(a[0]) >= 3 else T_acc[0]
            f["bcg_amp"] = float(np.abs(T_acc[0]).max())
            # beat shape only from a clean ECG (found on its own, consistent beats)
            if not f["ecg_guided"] and f["ecg_shape_q"] > 0.9:
                try:
                    f.update(ecg_shape(full_r_500[0], ecg_scale, float(np.median(np.diff(rp))) / FS))
                except (ValueError, IndexError):
                    pass

    # ---- slow rhythms: breathing and ~0.1 Hz blood-pressure waves show up as slow PPG swings ----
    for w, name in ((0, "IR"), (2, "G")):
        slow = (-(P[w * 4:(w + 1) * 4] - dc[w * 4:(w + 1) * 4, None]) / dc[w * 4:(w + 1) * 4, None]).mean(axis=0)[::10]   # 50 Hz
        lf, resp, card = band_power(slow, FS / 10, [(0.04, 0.15), (0.15, 0.45), (0.7, 3.0)])
        f[f"{name}_lf_rel"] = float(np.log((lf + 1e-20) / (card + 1e-20)))
        f[f"{name}_resp_rel"] = float(np.log((resp + 1e-20) / (card + 1e-20)))
    # ---- beat-to-beat changes in pulse size and in heart-to-pulse delay ----
    a, b2 = int(0.15 * FS), int(0.35 * FS)
    okb = pb[(pb - a >= 0) & (pb + b2 < ac.shape[1])]
    for w, name in ((0, "IR"), (2, "G")):
        if len(okb) > 8:
            seg = wl[w][okb[:, None] + np.arange(-a, b2)[None, :]]
            amp_b = seg.max(axis=1) - seg.min(axis=1)
            f[f"{name}_amp_cv"] = float(np.std(amp_b) / (np.mean(amp_b) + 1e-12))
    if ecg_ok and len(rp) > 8 and len(pb) > 8:
        j = np.searchsorted(pb, rp + int(0.05 * FS))
        valid = j < len(pb)
        dly = (pb[j[valid]] - rp[valid]) / FS * 1000
        dly = dly[(dly > 50) & (dly < 500)]
        if len(dly) > 8:
            f["pat_beat_med"], f["pat_beat_sd"] = float(np.median(dly)), float(np.std(dly[np.abs(dly - np.median(dly)) < 60]))
    # ---- timing between the 4 sensor sites of one colour, and between colours ----
    if full_ppg_500 is not None:
        lo_i, hi_i = int((PRE_P - 0.15) * FS), int((PRE_P + 0.2) * FS)
        dt = np.gradient(full_ppg_500 / (np.ptp(full_ppg_500, axis=1, keepdims=True) + 1e-12), axis=1)[:, lo_i:hi_i]
        for w, name in enumerate(WAVELENGTHS):
            d = [xcorr_delay(dt[w * 4], dt[w * 4 + s]) for s in (1, 2, 3)]
            for s_i, v in zip((2, 3, 4), d):
                f[f"{name}_site{s_i}_delay"] = v
            f[f"{name}_site_delay_range"] = float(np.ptp([0.0] + d))
        wmean = np.stack([dt[w * 4:(w + 1) * 4].mean(axis=0) for w in range(4)])
        for (a_, ia), (b_, ib) in ((("R", 1), ("IR", 0)), (("G", 2), ("IR", 0)), (("B", 3), ("IR", 0)), (("B", 3), ("G", 2))):
            f[f"xd_{a_}_{b_}"] = xcorr_delay(wmean[ib], wmean[ia])

    # ---- per-wavelength numbers ----
    for w, name in enumerate(WAVELENGTHS):
        sl = slice(w * 4, (w + 1) * 4)
        f[f"{name}_dc_log"] = float(np.log(np.median(dc[sl])))
        f[f"{name}_pi_log"] = float(np.log(np.median(amp[sl]) + 1e-9))        # pulse strength relative to steady light
        f[f"{name}_q"] = float(np.nanmedian(chq[sl]))
        f[f"{name}_site_spread"] = float(np.std(np.log(amp[sl] + 1e-9)))
        if full_ppg_500 is not None:
            # average the 4 sites after scaling each to unit height, so one strong site does not dominate
            t4 = full_ppg_500[sl]
            t4 = t4 / (np.ptp(t4, axis=1, keepdims=True) + 1e-12)
            sh, _, up, _ = pulse_shape(t4.mean(axis=0), period)
            for k, v in sh.items():
                f[f"{name}_{k}"] = v
            f[f"{name}_up_t"] = (up - PRE_P * FS) / FS * 1000 if np.isfinite(up) else np.nan   # ms vs the reference upstroke
        if full_r_500 is not None:
            _, foot_tan, up, peak = pulse_shape(full_r_500[1 + w], period, pre=PRE_R + 0.27, half=0.19)
            base = PRE_R * FS
            f[f"{name}_pat_foot"] = (foot_tan - base) / FS * 1000 if np.isfinite(foot_tan) else np.nan
            f[f"{name}_pat_up"] = (up - base) / FS * 1000 if np.isfinite(up) else np.nan
            f[f"{name}_pat_peak"] = (peak - base) / FS * 1000 if np.isfinite(peak) else np.nan
    for a, b in (("R", "IR"), ("G", "IR"), ("B", "IR"), ("B", "G")):
        f[f"dc_{a}_{b}"] = f[f"{a}_dc_log"] - f[f"{b}_dc_log"]
        f[f"pi_{a}_{b}"] = f[f"{a}_pi_log"] - f[f"{b}_pi_log"]
        if f"{a}_pat_up" in f:
            f[f"dpat_{a}_{b}"] = f[f"{a}_pat_up"] - f[f"{b}_pat_up"]            # depth-related delay between colours
            f[f"dfoot_{a}_{b}"] = f[f"{a}_pat_foot"] - f[f"{b}_pat_foot"]
        if f"{a}_up_t" in f:
            f[f"dup_{a}_{b}"] = f[f"{a}_up_t"] - f[f"{b}_up_t"]
    return f, T_ppg, T_ecg, T_acc


def process_subject(args):
    path, split, parts = args
    sid = os.path.splitext(os.path.basename(path))[0]
    out = Path(parts) / f"{split}_{sid}.npz"
    if out.exists():
        return str(out)
    segs = load_subject_segments(path, channels=CHANNELS, with_target=(split == "train"))
    rows, tp, te, ta = [], [], [], []
    for i, seg in enumerate(segs, start=1):
        row = {"ID": seg["file_id"], "pid": sid, "split": split, "round": i, "n_rounds": len(segs),
               "sbp": seg["sbp"], "dbp": seg["dbp"],                  # NaN for the test set
               "age": seg["age"], "height": seg["height"], "weight": seg["weight"], "sex": seg["sex"].lower(),
               "med_his": seg["medicationHis"].lower(), "med_today": seg["medicationToday"].lower(),
               "med_type": seg["medicationType"].lower()}
        try:
            f, a, b, c = process_round(seg["signal_map"])
            row.update(f, failed=0)
        except Exception as e:  # keep going: one unreadable recording must not stop the run
            a, b, c = (np.zeros((N_WIN, n, TLEN), np.float32) for n in (16, 5, 3))
            row.update(failed=1, error=repr(e)[:200])
        rows.append(row)
        tp.append(a); te.append(b); ta.append(c)
    out.parent.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    tmp = str(out) + ".tmp.npz"
    np.savez(tmp, rows=np.array([json.dumps(r, default=float) for r in rows]),
             ppg=np.stack(tp).astype(np.float32), ecg=np.stack(te).astype(np.float32), acc=np.stack(ta).astype(np.float32))
    os.replace(tmp, out)
    return str(out)


def merge():
    """Combine the per-subject pieces into one table and three arrays."""
    rows, P, E, A = [], [], [], []
    for fp in sorted(glob.glob(str(PARTS / "*.npz"))):
        z = np.load(fp, allow_pickle=False)
        rows += [json.loads(str(r)) for r in z["rows"]]
        P.append(z["ppg"]); E.append(z["ecg"]); A.append(z["acc"])
    df = pd.DataFrame(rows)
    df["pid"] = df["ID"].str.split("_").str[1]                        # keep leading zeros
    df.to_csv(CACHE / "features.csv", index=False)
    np.savez_compressed(CACHE / "templates.npz", ppg=np.concatenate(P).astype(np.float16),
                        ecg=np.concatenate(E).astype(np.float16), acc=np.concatenate(A).astype(np.float16))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N subjects of each folder (for testing)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (rerun to continue)")
    ap.add_argument("--parts", default="", help="folder for the per-subject pieces (default: cache/parts)")
    args = ap.parse_args()
    global PARTS
    if args.parts:
        PARTS = Path(args.parts)
    jobs = []
    for split in ("train", "test"):
        files = sorted(glob.glob(str(ROOT / split / "*.mat")))
        jobs += [(p, split, str(PARTS)) for p in (files[: args.limit] if args.limit else files)]
    todo = [j for j in jobs if not (PARTS / f"{j[1]}_{os.path.splitext(os.path.basename(j[0]))[0]}.npz").exists()]
    print(f"{len(jobs)} subject files, {len(todo)} still to process", flush=True)
    t0 = time.time()
    if todo:
        with Pool(args.workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(process_subject, todo), start=1):
                if k % 50 == 0:
                    print(f"  {k}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
                if args.seconds and time.time() - t0 > args.seconds:
                    pool.terminate()
                    print("time limit reached - run again to continue")
                    return
    df = merge()
    print(f"done: {len(df)} recordings from {df.pid.nunique()} subjects -> {CACHE}/features.csv, templates.npz")


if __name__ == "__main__":
    main()
