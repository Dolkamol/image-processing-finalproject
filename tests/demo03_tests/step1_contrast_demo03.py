"""Step 1 - L/R contrast (rule 1).

Input : the person's ERD% for this hand and for the other hand (same condition).
Output: this hand minus the person's mean of the two hands.
Why   : many people drop at C3 for BOTH hands. Removing the person's mean leaves only where the drop is
        bigger for this hand than for the other one.

Run: python tests/demo03_tests/step1_contrast_demo03.py [subject condition hand]
"""
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import example_key
from step0_data_demo03 import load_values
from config import CHANNELS
from imaging.make_maps import HEAD, make_map


def person_mean(values, subject, condition):
    return (values[(subject, condition, "left")] + values[(subject, condition, "right")]) / 2


def contrast(values, key):
    """19 values: this hand's ERD% minus the person's left/right mean."""
    subject, condition, _ = key
    return values[key] - person_mean(values, subject, condition)


def contrast_map(values, key):
    return make_map(contrast(values, key))


if __name__ == "__main__":
    from draw_demo03 import draw_map, show

    values = load_values()
    key = example_key()
    subject, condition, hand = key
    other = "right" if hand == "left" else "left"
    c3, c4 = CHANNELS.index("C3"), CHANNELS.index("C4")
    rows = {f"{hand} (this hand)": values[key], f"{other} (other hand)": values[(subject, condition, other)],
            "person mean": person_mean(values, subject, condition), "contrast = this - mean": contrast(values, key)}
    for name, v in rows.items():
        print(f"{name:24} C3 {v[c3]:+6.1f}%   C4 {v[c4]:+6.1f}%")

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.1]))
    vmax = max(np.abs(make_map(v)[HEAD]).max() for v in list(rows.values())[:3])
    for ax, (name, v) in zip(axes[:3], list(rows.items())[:3]):
        draw_map(ax, make_map(v), name, vmax=vmax)
    draw_map(axes[3], contrast_map(values, key), "contrast = this hand - mean\nblue = drops MORE for this hand")
    ax = axes[4]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [v[c3] for v in rows.values()], 0.4, color="orange", label="C3 (-> right hand)")
    ax.bar(x + 0.2, [v[c4] for v in rows.values()], 0.4, color="violet", label="C4 (-> left hand)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, ["this", "other", "mean", "contrast"])
    ax.set_ylabel("ERD% (lower = bigger drop)")
    ax.set_title("C3 vs C4", fontsize=9)
    ax.legend(fontsize=7)
    show(fig, "step1_contrast", f"Step 1 - L/R contrast: subject {subject}, {condition} {hand} hand")
