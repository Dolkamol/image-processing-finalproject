"""Q-EEG demo 00: r² maps of right hand vs rest at 10, 11, 12 and 13 Hz.

r² = how reliably the power at one electrode separates "right hand" from "rest"
(0 = no difference, 1 = perfectly separated). A focused hotspot over C3 means
the right hand is controlled by the left motor cortex.

Timeline:
    1. From the EDF annotations, if the file has them (see ANNOTATION_LABELS).
    2. Otherwise FALLBACK_REST / FALLBACK_TASKS (protocol times), with a warning.

Pipeline:
    read whole file -> bandpass 1-40 Hz + 50 Hz notch -> small Laplacian
    -> cut rest and task windows into 2 s epochs -> Hann FFT per epoch -> log power
    -> signed r² between log power and label (rest = 0, task = 1)
    -> one topomap per frequency in MAP_FREQS, C3 marked

The EEG file is not named in the code: the project root must contain exactly
one .edf file, and it is found automatically.

Run as a script:
    python tests/demo00_tests/Q-eeg_demo00_test.py
or with pytest:
    pytest tests/demo00_tests/Q-eeg_demo00_test.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

ROOT = Path(__file__).resolve().parents[2]

# ---- Timeline -------------------------------------------------------------
# Annotation text -> role (case-insensitive substring match).
# Edit these to the labels your recording software writes.
ANNOTATION_LABELS = {
    "rest": ["rest", "baseline"],
    "task": ["right hand", "right_hand", "move right", "real right"],
}
DEFAULT_DURATION = 30.0  # s, length given to point markers (duration 0)
MIN_DURATION = 2.0       # s, shorter windows are skipped (less than one epoch)

# Protocol times, used only when the file has no rest + task annotations.
FALLBACK_REST = [(30.0, 90.0)]     # 0:30-1:30
FALLBACK_TASKS = [(450.0, 480.0)]  # 7:30-8:00, real right hand

# ---- Signal processing ----------------------------------------------------
BANDPASS = (1.0, 40.0)  # Hz
BP_ORDER = 4
NOTCH_FREQ = 50.0  # Hz
NOTCH_Q = 30.0

EPOCH_SECONDS = 2.0               # 2 s epochs -> 0.5 Hz FFT resolution
MAP_FREQS = [10.0, 11.0, 12.0, 13.0]  # Hz, one r² map each
FREQ_HALF_WIDTH = 0.5             # Hz, each map uses the bins at f ± this

# Small Laplacian: each electrode minus the mean of its nearest 10-20 neighbours.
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


# ---- File and timeline ----------------------------------------------------
def find_edf(folder=ROOT):
    """Return the single .edf file in the project root (error if none or several)."""
    files = sorted(folder.glob("*.edf"))
    if len(files) != 1:
        found = ", ".join(f.name for f in files) or "none"
        raise FileNotFoundError(f"Expected exactly one .edf file in {folder}, found: {found}")
    return files[0]


def role_of(description):
    """'rest', 'task' or None for one annotation text."""
    text = description.lower()
    for role, keys in ANNOTATION_LABELS.items():
        if any(k in text for k in keys):
            return role
    return None


def windows_from_annotations(annotations, t_end):
    """(rest windows, task windows) as (start, stop) seconds from MNE annotations."""
    found = {"rest": [], "task": []}
    for onset, duration, desc in zip(annotations.onset, annotations.duration,
                                     annotations.description):
        role = role_of(desc)
        if role is None:
            continue
        stop = min(onset + (duration if duration > 0 else DEFAULT_DURATION), t_end)
        if stop - onset >= MIN_DURATION:
            found[role].append((float(onset), float(stop)))
    return found["rest"], found["task"]


def get_timeline(raw):
    """(rest windows, task windows, source text). Annotations first, else fallback."""
    rests, tasks = windows_from_annotations(raw.annotations, raw.times[-1])
    if rests and tasks:
        return rests, tasks, f"EDF annotations ({len(raw.annotations)} found)"
    print(f"WARNING: no usable rest + task annotations ({len(raw.annotations)} in file). "
          "Using FALLBACK_REST / FALLBACK_TASKS.")
    return FALLBACK_REST, FALLBACK_TASKS, "fallback protocol times (no annotations)"


# ---- Signal processing ----------------------------------------------------
def clean_eeg(data, fs):
    """4th-order Butterworth bandpass + 50 Hz notch, zero-phase. data: (channels, samples)."""
    sos_bp = butter(BP_ORDER, BANDPASS, btype="bandpass", fs=fs, output="sos")
    b, a = iirnotch(NOTCH_FREQ, NOTCH_Q, fs=fs)
    return sosfiltfilt(tf2sos(b, a), sosfiltfilt(sos_bp, data, axis=-1), axis=-1)


def laplacian(data, ch_names):
    """Small Laplacian on the 19 scalp channels. Returns (data (19, samples), short names)."""
    short = [ch.replace("EEG ", "").replace("-LE", "") for ch in ch_names]
    idx = {name: i for i, name in enumerate(short)}
    names = list(LAPLACIAN_NEIGHBOURS)
    lap = np.array([
        data[idx[ch]] - data[[idx[n] for n in LAPLACIAN_NEIGHBOURS[ch]]].mean(axis=0)
        for ch in names
    ])
    return lap, names


def prepare(raw):
    """Filter the whole recording once (no edge effects per window), then Laplacian."""
    fs = raw.info["sfreq"]
    lap, names = laplacian(clean_eeg(raw.get_data(), fs), raw.ch_names)
    return lap, names, fs


def fft_power(data, fs):
    """One-sided PSD (V²/Hz) from one Hann-windowed FFT. data: (channels, samples).

    Scaled so that sum(psd) * df equals the signal variance (Parseval).
    """
    n = data.shape[-1]
    win = np.hanning(n)
    spec = np.fft.rfft((data - data.mean(axis=-1, keepdims=True)) * win, axis=-1)
    psd = np.abs(spec) ** 2 / (fs * np.sum(win ** 2))
    psd[:, 1:] *= 2  # fold negative frequencies into the one-sided spectrum
    if n % 2 == 0:
        psd[:, -1] /= 2  # Nyquist bin has no negative-frequency twin
    return np.fft.rfftfreq(n, d=1 / fs), psd


def epoch_psds(lap, fs, windows):
    """Cut every window into EPOCH_SECONDS epochs and FFT each.

    Returns freqs and psd (epochs, channels, freqs).
    """
    n = int(EPOCH_SECONDS * fs)
    psds = []
    for start, stop in windows:
        a, b = int(round(start * fs)), int(round(stop * fs))
        for s in range(a, b - n + 1, n):
            freqs, psd = fft_power(lap[:, s:s + n], fs)
            psds.append(psd)
    return freqs, np.array(psds)


def signed_r2(x_rest, x_task):
    """Signed r² between feature and label (rest = 0, task = 1), along axis 0.

    r = point-biserial correlation, r² = share of the feature's variance explained
    by the condition. Sign = sign(r): negative = lower in the task (ERD).
    """
    x = np.concatenate([x_rest, x_task])
    y = np.r_[np.zeros(len(x_rest)), np.ones(len(x_task))]
    y = (y - y.mean()).reshape((-1,) + (1,) * (x.ndim - 1))
    xc = x - x.mean(axis=0)
    r = (y * xc).sum(axis=0) / np.sqrt((y ** 2).sum() * (xc ** 2).sum(axis=0))
    return np.sign(r) * r ** 2


def erd_r2(lap, fs, rests, tasks):
    """ERD r² (positive = power drops in the task) per channel.

    Returns freqs, spectrum (channels, freqs), maps {freq: (channels,)}, n_rest, n_task.
    """
    freqs, psd_rest = epoch_psds(lap, fs, rests)
    _, psd_task = epoch_psds(lap, fs, tasks)

    def log_power(psd, f):
        mask = np.abs(freqs - f) <= FREQ_HALF_WIDTH
        return np.log(psd[..., mask].mean(axis=-1))

    spectrum = -signed_r2(np.log(psd_rest), np.log(psd_task))
    maps = {f: -signed_r2(log_power(psd_rest, f), log_power(psd_task, f)) for f in MAP_FREQS}
    return freqs, spectrum, maps, len(psd_rest), len(psd_task)


# ---- Plots ----------------------------------------------------------------
def mmss(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def plot_timeline(raw, rests, tasks, source):
    """Recording time axis with rest (green) and task (red) windows."""
    fig, ax = plt.subplots(figsize=(12, 2.2))
    for w in rests:
        ax.axvspan(*w, ymin=0.55, ymax=0.95, color="tab:green", alpha=0.6)
    for w in tasks:
        ax.axvspan(*w, ymin=0.05, ymax=0.45, color="tab:red", alpha=0.6)
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        ax.axvline(onset, color="k", lw=0.5)
        ax.text(onset, 1.02, desc, rotation=45, fontsize=7, transform=ax.get_xaxis_transform())
    ticks = np.arange(0, raw.times[-1] + 1, 60)
    ax.set(xlim=(0, raw.times[-1]), ylim=(0, 1), xlabel="Time (m:ss)")
    ax.set_xticks(ticks, [mmss(t) for t in ticks])
    ax.set_yticks([0.25, 0.75], ["Task", "Rest"])
    ax.set_title(f"Timeline from {source}", fontsize=10)
    fig.tight_layout()
    return fig


def plot_r2_maps(maps, names, fs, n_rest, n_task):
    """One r² topomap per frequency (shared 0-max scale, ERS shown as 0), C3 marked."""
    info = mne.create_info(names, sfreq=fs, ch_types="eeg")
    info.set_montage("colin27_1020")
    c3 = names.index("C3")
    clipped = {f: np.clip(m, 0, None) for f, m in maps.items()}
    vmax = max(m.max() for m in clipped.values())

    fig, axes = plt.subplots(1, len(maps), figsize=(4 * len(maps), 4.5))
    for ax, (f, values) in zip(np.atleast_1d(axes), clipped.items()):
        im, _ = mne.viz.plot_topomap(
            values, info, axes=ax, show=False, cmap="jet", vlim=(0, vmax), contours=6,
            mask=np.arange(len(names)) == c3,
            mask_params=dict(marker="+", markeredgecolor="k", markersize=10),
        )
        ax.set_title(f"{f:g} Hz\nC3 r² = {values[c3]:.2f}, max = {names[values.argmax()]}",
                     fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.75, label="r²")
    fig.suptitle(f"Right hand vs rest ({n_task} task / {n_rest} rest epochs of "
                 f"{EPOCH_SECONDS:g} s, small Laplacian)")
    return fig


def plot_r2_spectrum(freqs, spectrum, names):
    """ERD r² of C3 and C4 across frequency, mapped frequencies shaded."""
    fig, ax = plt.subplots(figsize=(9, 4))
    shown = (freqs >= BANDPASS[0]) & (freqs <= BANDPASS[1])
    for ch in ("C3", "C4"):
        ax.plot(freqs[shown], spectrum[names.index(ch), shown], label=ch)
    ax.axvspan(min(MAP_FREQS) - FREQ_HALF_WIDTH, max(MAP_FREQS) + FREQ_HALF_WIDTH,
               color="grey", alpha=0.15, label="Mapped frequencies")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="Frequency (Hz)", ylabel="ERD r²  (positive = power drops in task)",
           title="r² spectrum, right hand vs rest")
    ax.legend()
    fig.tight_layout()
    return fig


# ---- Tests ----------------------------------------------------------------
def test_fft_power_parseval():
    """Total power of white noise equals its variance."""
    x = np.random.default_rng(0).standard_normal((1, 256 * 30))
    freqs, psd = fft_power(x, 256.0)
    assert np.allclose(psd.sum() * (freqs[1] - freqs[0]), x.var(), rtol=0.05)


def test_signed_r2():
    """Perfect separation -> |r²| = 1 with the right sign; identical groups -> 0."""
    high, low = np.ones((3, 1)), np.zeros((3, 1))
    assert np.allclose(signed_r2(high, low), -1.0)  # lower in task = negative (ERD)
    assert np.allclose(signed_r2(low, high), 1.0)
    noise = np.array([[0.0], [1.0], [0.0], [1.0]])
    assert np.allclose(signed_r2(noise, noise), 0.0)


def test_windows_from_annotations():
    """Labels map to roles, point markers get DEFAULT_DURATION, short/unknown ones drop."""
    ann = mne.Annotations(
        onset=[30, 120, 450, 500, 560],
        duration=[30, 0, 30, 1, 0],
        description=["Rest eyes open", "Right Hand", "real right hand", "rest", "blink"],
    )
    rests, tasks = windows_from_annotations(ann, t_end=567.0)
    assert rests == [(30.0, 60.0)]                    # the 1 s "rest" is dropped
    assert tasks == [(120.0, 150.0), (450.0, 480.0)]  # point marker -> 30 s


def test_r2_on_recording():
    raw = mne.io.read_raw_edf(find_edf(), preload=True, verbose="error")
    rests, tasks, _ = get_timeline(raw)
    lap, names, fs = prepare(raw)
    _, _, maps, n_rest, n_task = erd_r2(lap, fs, rests, tasks)
    assert len(names) == 19 and n_rest > 1 and n_task > 1
    assert all(np.isfinite(m).all() and (np.abs(m) <= 1).all() for m in maps.values())


# ---- Script ---------------------------------------------------------------
if __name__ == "__main__":
    raw = mne.io.read_raw_edf(find_edf(), preload=True, verbose="error")
    print(f"EEG file: {find_edf().name} ({raw.times[-1]:.0f} s, {raw.info['sfreq']:g} Hz)")
    rests, tasks, source = get_timeline(raw)
    print(f"Timeline: {source}")
    print("  rest:", ", ".join(f"{mmss(a)}-{mmss(b)}" for a, b in rests))
    print("  task:", ", ".join(f"{mmss(a)}-{mmss(b)}" for a, b in tasks))

    lap, names, fs = prepare(raw)
    freqs, spectrum, maps, n_rest, n_task = erd_r2(lap, fs, rests, tasks)

    print(f"\nERD r² ({n_task} task vs {n_rest} rest epochs), top 5 channels:")
    for f, m in maps.items():
        top = np.argsort(m)[::-1][:5]
        print(f"  {f:4g} Hz: " + ", ".join(f"{names[i]} {m[i]:.2f}" for i in top)
              + f"   | C3 {m[names.index('C3')]:.2f}")

    plot_timeline(raw, rests, tasks, source)
    plot_r2_maps(maps, names, fs, n_rest, n_task)
    plot_r2_spectrum(freqs, spectrum, names)
    plt.show()
