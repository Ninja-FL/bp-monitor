"""Plot aligned example signals without exposing a participant ID or BP labels.

Uses only a training record. Filtering/normalisation here are for illustration,
not a proposed production preprocessing pipeline or a calibrated timing measure.
"""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/bp-monitor-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/bhi-2026-data-challenge-competition-track1/train"
OUT = ROOT / "reports/track1_signal_example.png"


def display_signal(raw, low, high, fs=500):
    x = np.asarray(raw, dtype=float).ravel()
    x = sosfiltfilt(butter(3, [low, high], btype="bandpass", fs=fs, output="sos"), x)
    return (x - x.mean()) / max(x.std(), 1e-12)


def main():
    source = sorted(DATA.glob("*.mat"))[0]
    mat = loadmat(source, squeeze_me=True, struct_as_record=False, variable_names=["data"])
    record = mat["data"].round1
    fs, start, end = 500, 10, 15
    window = slice(start * fs, end * fs)
    t = np.arange(start * fs, end * fs) / fs
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1, 2, 2, 1.2]})
    fig.patch.set_facecolor("#fbfcfe")
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#d4dbe5")
        ax.grid(axis="x", alpha=0.15)
        ax.set_xlim(start, end)

    axes[0].plot(t, display_signal(record.ECG, 0.5, 35)[window], color="#263b60", lw=1.15)
    axes[0].set_title("A  ECG: electrical timing of the heartbeat", loc="left", weight="bold")
    axes[0].set_ylabel("Scaled\namplitude")

    wavelengths = [("IR", "Infrared", "#7c3d96"), ("R", "Red", "#c74c48"),
                   ("G", "Green", "#25815c"), ("B", "Blue", "#356cad")]
    for i, (key, name, color) in enumerate(wavelengths):
        offset = (3-i) * 4
        x = display_signal(getattr(record, f"PPG_{key}_1"), 0.5, 8)[window]
        axes[1].plot(t, x + offset, color=color, lw=1.1)
    axes[1].set_yticks([12, 8, 4, 0], [w[1] for w in wavelengths])
    axes[1].set_title("B  Four wavelengths at detector position 1", loc="left", weight="bold")

    for i, color in enumerate(["#14513b", "#287e5b", "#58a67b", "#89bc89"], 1):
        x = display_signal(getattr(record, f"PPG_G_{i}"), 0.5, 8)[window]
        axes[2].plot(t, x + (4-i)*4, color=color, lw=1.1)
    axes[2].set_yticks([12, 8, 4, 0], ["Green 1", "Green 2", "Green 3", "Green 4"])
    axes[2].set_title("C  One wavelength across four detector positions", loc="left", weight="bold")

    acc_fs = 100
    acc_t = np.arange(start*acc_fs, end*acc_fs) / acc_fs
    for key, color in zip(["Acc_x", "Acc_y", "Acc_z"], ["#b15a3d", "#7b6ba7", "#3c859c"]):
        x = np.asarray(getattr(record, key), dtype=float).ravel()
        y = x[start*acc_fs:end*acc_fs]
        axes[3].plot(acc_t, y - np.median(x), color=color, label=key, lw=0.85, alpha=0.9)
    axes[3].set_title("D  Acceleration: movement and contact-quality context", loc="left", weight="bold")
    axes[3].set_ylabel("Raw counts\nminus median")
    axes[3].set_xlabel("Time within the same one-minute recording (seconds)")
    axes[3].legend(loc="upper right", frameon=False, ncol=3, fontsize=9)

    fig.suptitle("Track 1: signals from one actual training recording", x=0.1, y=0.99,
                 ha="left", fontsize=17, weight="bold", color="#1d314f")
    fig.text(0.1, 0.016,
             "Illustration only: ECG 0.5-35 Hz and PPG 0.5-8 Hz zero-phase bandpass; each channel standardised.\n"
             "PPG traces are vertically offset. Amplitudes are not blood pressure; no participant ID or BP label is displayed.",
             fontsize=9, color="#526278", va="bottom")
    fig.tight_layout(rect=[0.025, 0.068, 0.99, 0.965], h_pad=1.8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
