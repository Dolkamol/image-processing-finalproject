import csv
from pathlib import Path

import config_demo05 as config
import mne
import numpy as np
from mne.datasets import eegbci

from config_demo05 import BAND, CHANNELS, EPOCH, OUT, RUNS, SUBJECTS

PATH = OUT / "values.csv"
CONFIG = Path(config.__file__)


def erd(subject, runs):
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True, verbose=False)
                                for f in eegbci.load_data(subject, runs)])
    eegbci.standardize(raw)
    raw.pick(CHANNELS).reorder_channels(CHANNELS).set_eeg_reference("average", verbose=False)
    events, ids = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(raw, events, ids, *EPOCH, baseline=None, preload=True, verbose=False)
    power = epochs.compute_psd(fmin=BAND[0], fmax=BAND[1], verbose=False).get_data().mean(axis=2)
    code = epochs.events[:, 2]
    rest = power[code == ids["T0"]].mean(axis=0)
    return {hand: (power[code == ids[t]].mean(axis=0) - rest) / rest * 100
            for hand, t in (("left", "T1"), ("right", "T2"))}


def make_values():
    OUT.mkdir(exist_ok=True)
    with open(PATH, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["subject", "condition", "hand", "channel", "erd_percent"])
        for subject in SUBJECTS:
            for condition, runs in RUNS.items():
                for hand, values in erd(subject, runs).items():
                    out.writerows([subject, condition, hand, ch, round(v, 2)] for ch, v in zip(CHANNELS, values))


def read_rows():
    if not PATH.exists():
        return []
    with open(PATH, newline="") as f:
        return list(csv.DictReader(f))


def load_values():
    rows = read_rows()
    if not rows or PATH.stat().st_mtime < CONFIG.stat().st_mtime:
        make_values()
        rows = read_rows()
    maps = {}
    for r in rows:
        maps.setdefault((int(r["subject"]), r["condition"], r["hand"]), {})[r["channel"]] = float(r["erd_percent"])
    return {key: np.array([one[ch] for ch in CHANNELS]) for key, one in sorted(maps.items())}
