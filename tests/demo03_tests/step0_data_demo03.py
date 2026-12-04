"""Step 0 - Data: EEG -> ERD% per electrode -> scalp map.

Input : PhysioNet EEG, runs 3/7/11 (real) and 4/8/12 (imagery), 19 electrodes.
Output: ERD% for 19 electrodes per (subject, condition, hand), and a 128 x 128 map of it.
        ERD% = (task - rest) / rest x 100; negative = beta drop.
Uses works/eeg/load_erd.py and works/imaging/make_maps.py unchanged (Person A's part).
The values are cached in output/values_demo03.csv.

Run: python tests/demo03_tests/step0_data_demo03.py [subject condition hand]
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import OUT, SUBJECTS, example_key
from config import CHANNELS, RUNS
from imaging.make_maps import make_map

VALUES = OUT / "values_demo03.csv"


def load_values():
    """{(subject, condition, hand): 19 ERD% values in CHANNELS order}. Downloads and computes on first use."""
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


def erd_map(values, key):
    """128 x 128 ERD% map of one (subject, condition, hand)."""
    return make_map(values[key])


if __name__ == "__main__":
    from draw_demo03 import draw_map, show

    values = load_values()
    subject, condition, _ = example_key()
    print(f"{len(values)} maps loaded, subjects {SUBJECTS.start}-{SUBJECTS.stop - 1}")
    c3, c4 = CHANNELS.index("C3"), CHANNELS.index("C4")
    maps = {h: erd_map(values, (subject, condition, h)) for h in ("left", "right")}
    vmax = max(np.nanmax(np.abs(m)) for m in maps.values())
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, hand in zip(axes, ("left", "right")):
        v = values[(subject, condition, hand)]
        print(f"S{subject} {condition} {hand:5}: C3 {v[c3]:+6.1f}%   C4 {v[c4]:+6.1f}%")
        draw_map(ax, maps[hand], f"{condition} {hand} hand\nC3 {v[c3]:+.1f}%, C4 {v[c4]:+.1f}%", vmax=vmax)
    show(fig, "step0_data", f"Step 0 - ERD% maps of subject {subject}, {condition} (blue = beta drop)")
