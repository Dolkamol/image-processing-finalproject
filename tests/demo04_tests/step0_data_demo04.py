"""Step 0 - Data: the same ERD% values as demo03, for subjects 1-40.

Input : PhysioNet EEG, runs 3/7/11 (real) and 4/8/12 (imagery), 19 electrodes.
Output: ERD% for 19 electrodes per (subject, condition, hand).
Uses works/eeg/load_erd.py unchanged. The values are cached in output/values_demo04.csv; the first run
computes 40 subjects (EEG files are downloaded if they are not on this computer yet).

Run: python tests/demo04_tests/step0_data_demo04.py
"""
import csv

import numpy as np

from settings_demo04 import OUT, SUBJECTS
from config import CHANNELS, RUNS

VALUES = OUT / "values_demo04.csv"


def load_values():
    """{(subject, condition, hand): 19 ERD% values in CHANNELS order}."""
    rows = []
    if VALUES.exists():
        with open(VALUES, newline="") as f:
            rows = list(csv.DictReader(f))
    if {int(r["subject"]) for r in rows} != set(SUBJECTS):
        from eeg.load_erd import erd
        OUT.mkdir(exist_ok=True)
        rows = [dict(subject=s, condition=c, hand=h, channel=ch, erd_percent=round(v, 2))
                for s in SUBJECTS for c, runs in RUNS.items()
                for h, vals in erd(s, runs).items() for ch, v in zip(CHANNELS, vals)]
        with open(VALUES, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    values = {}
    for r in rows:
        values.setdefault((int(r["subject"]), r["condition"], r["hand"]), {})[r["channel"]] = float(r["erd_percent"])
    return {k: np.array([v[ch] for ch in CHANNELS]) for k, v in sorted(values.items())}


if __name__ == "__main__":
    values = load_values()
    print(f"{len(values)} maps loaded, subjects {SUBJECTS.start}-{SUBJECTS.stop - 1}: {VALUES}")
