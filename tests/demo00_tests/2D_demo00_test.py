"""2D demo 00: mu %ERD of the 04 EO recording.

Rest (baseline) = 0:30-1:00 (first 30 s of the 0:30-1:30 rest).
Trials per condition are listed in TASKS (real right hand, imagined movement).
Pipeline per window: read -> bandpass + notch -> small Laplacian -> Welch -> mean PSD 8-13 Hz.
%ERD = (P_task - P_rest) / P_rest * 100 for every trial; for each condition,
only the trial with the largest C3 change (most negative %ERD) is shown.

Run as a script:
    python tests/demo00_tests/2D_demo00_test.py
or with pytest:
    pytest tests/demo00_tests/2D_demo00_test.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos, welch

ROOT = Path(__file__).resolve().parents[2]
EDF_PATH = ROOT / "bme17test00 04.001.01  EO.edf"

REST = (30.0, 60.0)  # 0:30-1:00, first 30 s of the 0:30-1:30 rest

# Trials (start, stop) in seconds for each condition
TASKS = {
    "Real right hand": [
        (150.0, 180.0),  # 2:30-3:00
        (330.0, 334.0),  # 5:30-5:34
        (360.0, 364.0),  # 6:00-6:04
        (390.0, 394.0),  # 6:30-6:34
        (420.0, 424.0),  # 7:00-7:04
        (450.0, 480.0),  # 7:30-8:00
    ],
    "Imagined movement": [
        (210.0, 215.0),  # 3:30-3:35
        (240.0, 244.0),  # 4:00-4:04
        (270.0, 274.0),  # 4:30-4:34
        (300.0, 304.0),  # 5:00-5:04
    ],
}

# Small Laplacian: each electrode minus the mean of its nearest 10-20 neighbours.
# Edge electrodes, and C3/C4 (T3/T4 left out), have 3 neighbours.
LAPLACIAN_NEIGHBOURS = {
    "Fp1": ["Fp2", "F7", "F3"],
    "Fp2": ["Fp1", "F4", "F8"],
    "F7": ["Fp1", "F3", "T3"],
    "F3": ["Fp1", "F7", "Fz", "C3"],
    "Fz": ["F3", "F4", "Cz"],
    "F4": ["Fp2", "Fz", "F8", "C4"],
    "F8": ["Fp2", "F4", "T4"],
    "T3": ["F7", "C3", "T5"],
    "C3": ["F3", "Cz", "P3"],  # T3 left out: noisy temporal channel
    "Cz": ["Fz", "C3", "C4", "Pz"],
    "C4": ["F4", "Cz", "P4"],  # T4 left out: noisy temporal channel
    "T4": ["F8", "C4", "T6"],
    "T5": ["T3", "P3", "O1"],
    "P3": ["C3", "T5", "Pz", "O1"],
    "Pz": ["Cz", "P3", "P4"],
    "P4": ["C4", "Pz", "T6", "O2"],
    "T6": ["T4", "P4", "O2"],
    "O1": ["T5", "P3", "O2"],
    "O2": ["T6", "P4", "O1"],
}

BANDPASS = (1.0, 40.0)  # Hz
BP_ORDER = 4
NOTCH_FREQ = 50.0  # Hz
NOTCH_Q = 30.0

MU_BAND = (8.0, 13.0)  # Hz, mu rhythm over the motor cortex
WELCH_NPERSEG = 128   # 500 ms at 256 Hz
WELCH_NOVERLAP = 64   # 250 ms at 256 Hz


def read_segment(tmin, tmax, path=EDF_PATH):
    """Read the EDF file and crop it to [tmin, tmax) seconds."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="error")
    raw.crop(tmin=tmin, tmax=tmax, include_tmax=False).load_data(verbose="error")
    return raw


def clean_eeg(data, fs):
    """4th-order Butterworth bandpass + 50 Hz notch, both zero-phase with sosfiltfilt.

    data: array (channels, samples)
    """
    sos_bp = butter(BP_ORDER, BANDPASS, btype="bandpass", fs=fs, output="sos")
    b, a = iirnotch(NOTCH_FREQ, NOTCH_Q, fs=fs)
    sos_notch = tf2sos(b, a)

    out = sosfiltfilt(sos_bp, data, axis=-1)
    out = sosfiltfilt(sos_notch, out, axis=-1)
    return out


def plot_stacked(ax, t, data_uv, ch_names, title, offset_uv=100):
    """Plot every channel stacked vertically on the given axis."""
    for i, sig in enumerate(data_uv):
        ax.plot(t, sig - i * offset_uv, lw=0.5)
    ax.set_yticks(-np.arange(len(ch_names)) * offset_uv, ch_names)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("Time (s)")
    ax.set_title(f"{title} (spacing {offset_uv} µV)")


def plot_raw_vs_clean(raw, clean, t0, offset_uv=100):
    """Raw EEG (left) and cleaned EEG (right), same scale. t0 = segment start (s)."""
    t = raw.times + t0
    raw_uv = raw.get_data() * 1e6  # V -> uV
    clean_uv = clean * 1e6

    fig, (ax_raw, ax_clean) = plt.subplots(1, 2, figsize=(18, 8), sharey=True)
    plot_stacked(ax_raw, t, raw_uv, raw.ch_names, "Raw EEG", offset_uv)
    plot_stacked(
        ax_clean, t, clean_uv, raw.ch_names,
        f"Cleaned EEG: bandpass {BANDPASS[0]:g}-{BANDPASS[1]:g} Hz + notch {NOTCH_FREQ:g} Hz",
        offset_uv,
    )
    fig.tight_layout()
    return fig


def compute_psd(data, fs):
    """Welch PSD per channel: 500 ms window, 250 ms overlap.

    Returns freqs (Hz) and psd (channels, freqs) in V^2/Hz.
    """
    return welch(data, fs=fs, nperseg=WELCH_NPERSEG, noverlap=WELCH_NOVERLAP, axis=-1)


def mu_power(freqs, psd):
    """Mean PSD in the mu band (8-13 Hz), one value per channel (V^2/Hz)."""
    mask = (freqs >= MU_BAND[0]) & (freqs <= MU_BAND[1])
    return psd[:, mask].mean(axis=1)


def plot_mu_spectrum(freqs, psd, ch_names):
    """PSD of every channel, 8-13 Hz only."""
    mask = (freqs >= MU_BAND[0]) & (freqs <= MU_BAND[1])
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, p in zip(ch_names, psd):
        ax.plot(freqs[mask], p[mask] * 1e12, label=name)  # V^2/Hz -> uV^2/Hz
    ax.set_xlim(*MU_BAND)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title(f"Mu spectrum {MU_BAND[0]:g}-{MU_BAND[1]:g} Hz (cleaned EEG)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def scalp_info(ch_names, fs):
    """Indices of the 19 scalp channels (A2-A1 dropped) and an MNE info with 10-20 positions."""
    keep = [i for i, ch in enumerate(ch_names) if "A2-A1" not in ch]
    names = [ch_names[i].replace("EEG ", "").replace("-LE", "") for i in keep]

    info = mne.create_info(names, sfreq=fs, ch_types="eeg")
    info.set_montage("colin27_1020")
    return keep, info


def laplacian(data, ch_names):
    """Small Laplacian on the 19 scalp channels (A2-A1 dropped).

    data: (channels, samples) with EDF names like 'EEG C3-LE'.
    Returns (lap_data (19, samples), short names like 'C3').
    """
    short = [ch.replace("EEG ", "").replace("-LE", "") for ch in ch_names]
    idx = {name: i for i, name in enumerate(short)}
    names = list(LAPLACIAN_NEIGHBOURS)
    lap = np.array([
        data[idx[ch]] - data[[idx[n] for n in LAPLACIAN_NEIGHBOURS[ch]]].mean(axis=0)
        for ch in names
    ])
    return lap, names


def mu_power_of_segment(tmin, tmax):
    """Read [tmin, tmax) -> clean -> Laplacian -> Welch.

    Returns (ch_names, fs, mean mu PSD per channel).
    """
    raw = read_segment(tmin, tmax)
    fs = raw.info["sfreq"]
    clean = clean_eeg(raw.get_data(), fs)
    lap, names = laplacian(clean, raw.ch_names)
    freqs, psd = compute_psd(lap, fs)
    return names, fs, mu_power(freqs, psd)


def percent_erd(p_task, p_rest):
    """%ERD = (P_task - P_rest) / P_rest * 100. Negative = ERD, positive = ERS."""
    return (p_task - p_rest) / p_rest * 100


def plot_erd_topomaps(erds, ch_names, fs):
    """One mu %ERD topomap per entry, side by side, same color scale centered at 0.

    erds: {map title: %ERD array (channels,)}
    """
    keep, info = scalp_info(ch_names, fs)
    lim = max(np.abs(erd[keep]).max() for erd in erds.values())

    # Highlight C3: mask=True only at C3, drawn as a big marker with its %ERD value
    c3 = info.ch_names.index("C3")
    mask = np.array([name == "C3" for name in info.ch_names])
    mask_params = dict(marker="o", markerfacecolor="yellow", markeredgecolor="black",
                       linewidth=0, markersize=12)

    fig, axes = plt.subplots(1, len(erds), figsize=(6 * len(erds), 5))
    for ax, (title, erd) in zip(np.atleast_1d(axes), erds.items()):
        values = erd[keep]
        im, _ = mne.viz.plot_topomap(
            values, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-lim, lim),
            mask=mask, mask_params=mask_params,
        )
        # position of the drawn C3 marker (topomap uses projected 2D coordinates)
        c3_marker = next(ln for ln in ax.lines if ln.get_markerfacecolor() == "yellow")
        x, y = c3_marker.get_xdata()[0], c3_marker.get_ydata()[0]
        ax.annotate(f"C3\n{values[c3]:.1f}%", (x, y), xytext=(0, 10),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
        ax.set_title(title)
    fig.colorbar(im, ax=axes, label="%ERD")
    fig.suptitle(
        f"Mu {MU_BAND[0]:g}-{MU_BAND[1]:g} Hz %ERD, Laplacian, "
        f"vs rest {REST[0]:g}-{REST[1]:g} s"
    )
    return fig


def plot_mu_topomap(power, ch_names, fs):
    """Topomap of mu power on the 19 scalp electrodes (A2-A1 dropped)."""
    keep, info = scalp_info(ch_names, fs)

    fig, ax = plt.subplots(figsize=(6, 5))
    im, _ = mne.viz.plot_topomap(power[keep] * 1e12, info, axes=ax, show=False)
    fig.colorbar(im, ax=ax, label="Mean PSD (µV²/Hz)")
    ax.set_title(f"Mu power {MU_BAND[0]:g}-{MU_BAND[1]:g} Hz")
    return fig


def test_read_segment():
    windows = [REST] + [w for trials in TASKS.values() for w in trials]
    for tmin, tmax in windows:
        raw = read_segment(tmin, tmax)
        assert raw.info["sfreq"] == 256.0
        assert raw.n_times == int((tmax - tmin) * raw.info["sfreq"])


if __name__ == "__main__":
    ch_names, fs, p_rest = mu_power_of_segment(*REST)

    c3 = ch_names.index("C3")

    def mmss(sec):
        return f"{int(sec // 60)}:{int(sec % 60):02d}"

    erds = {}
    for label, trials in TASKS.items():
        # %ERD of every trial, then keep the trial where C3 changes the most
        trial_erds = [percent_erd(mu_power_of_segment(tmin, tmax)[2], p_rest)
                      for tmin, tmax in trials]
        print(f"{label}: C3 %ERD per trial")
        for (tmin, tmax), erd in zip(trials, trial_erds):
            print(f"  {mmss(tmin)}-{mmss(tmax)}  {erd[c3]:6.1f}")

        best = int(np.argmin([erd[c3] for erd in trial_erds]))
        tmin, tmax = trials[best]
        erds[f"{label}, {mmss(tmin)}-{mmss(tmax)}"] = trial_erds[best]

    print()
    print(f"Mu %ERD (Laplacian) vs rest {REST[0]:g}-{REST[1]:g} s, trial with largest C3 change")
    print(f"{'channel':>8}" + "".join(f"{title:>34}" for title in erds))
    for i, name in enumerate(ch_names):
        print(f"{name:>8}" + "".join(f"{erd[i]:34.1f}" for erd in erds.values()))

    plot_erd_topomaps(erds, ch_names, fs)
    plt.show()
