import csv

import mne
import numpy as np

from config import BAND, CHANNELS, EPOCH, OUT, RUNS, SUBJECTS
from signal_processing.eeg_input import read_raw

PATH = OUT / "values.csv"


def erd(subject, runs):
    raw = read_raw(subject, runs)
    events, ids = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(raw, events, ids, *EPOCH, baseline=None, preload=True, verbose=False)
    power = epochs.compute_psd(fmin=BAND[0], fmax=BAND[1], verbose=False).get_data().mean(axis=2)
    code = epochs.events[:, 2]
    rest = power[code == ids["T0"]].mean(axis=0)
    return {hand: (power[code == ids[t]].mean(axis=0) - rest) / rest * 100
            for hand, t in (("left", "T1"), ("right", "T2"))}


def load_values():
    rows = []
    if PATH.exists():
        with open(PATH, newline="") as f:
            rows = list(csv.DictReader(f))
    if {int(r["subject"]) for r in rows} != set(SUBJECTS):
        rows = [dict(subject=s, condition=c, hand=h, channel=ch, erd_percent=round(v, 2))
                for s in SUBJECTS for c, runs in RUNS.items()
                for h, vals in erd(s, runs).items() for ch, v in zip(CHANNELS, vals)]
        OUT.mkdir(exist_ok=True)
        with open(PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    values = {}
    for r in rows:
        values.setdefault((int(r["subject"]), r["condition"], r["hand"]), {})[r["channel"]] = float(r["erd_percent"])
    return {key: np.array([v[ch] for ch in CHANNELS]) for key, v in sorted(values.items())}
