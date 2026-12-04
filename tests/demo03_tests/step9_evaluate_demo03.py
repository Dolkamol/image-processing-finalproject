"""Step 9 - Evaluate: run the new method on every map and compare with the old one.

OLD: the plain ERD% map, threshold over the whole head, and a strength check (mean raw ERD% in the
     hotspot must be MIN_DROP or lower, otherwise "no hotspot").
NEW: steps 1-8 (L/R contrast, central strip, no strength check).
"No hotspot" counts as wrong.

Run: python tests/demo03_tests/step9_evaluate_demo03.py
"""
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import MIN_DROP, SUBJECTS
from step0_data_demo03 import erd_map, load_values
from step2_blur_demo03 import blur
from step4_threshold_demo03 import threshold
from step5_morphology_demo03 import close_open
from step6_region_demo03 import largest_region
from step7_measure_demo03 import centroid, distances
from step8_predict_demo03 import predict, run_new
from imaging.make_maps import HEAD

COLUMNS = {"left": (None, "left"), "right": (None, "right"),
           "real L": ("real", "left"), "real R": ("real", "right"),
           "imag L": ("imagery", "left"), "imag R": ("imagery", "right"),
           "real": ("real", None), "imagery": ("imagery", None), "overall": (None, None)}


def run_old(values, key):
    raw = erd_map(values, key)
    region = largest_region(close_open(threshold(blur(raw), area=HEAD)[0]))
    if not region.any() or raw[region].mean() > MIN_DROP:
        return "none"
    return predict(distances(centroid(region)))


def score(preds, condition, hand):
    keys = [k for k in preds if condition in (None, k[1]) and hand in (None, k[2])]
    return sum(preds[k] == k[2] for k in keys), len(keys)


if __name__ == "__main__":
    from draw_demo03 import show

    values = load_values()
    methods = {"OLD (plain map, whole head, strength check)": {k: run_old(values, k) for k in values},
               "NEW (contrast, strip, no check)": {k: run_new(values, k)["pred"] for k in values}}

    print(f"Subjects {SUBJECTS.start}-{SUBJECTS.stop - 1}: correct / total")
    width = max(map(len, methods)) + 2
    print("method".ljust(width) + "".join(c.rjust(12) for c in COLUMNS))
    table = []
    for name, preds in methods.items():
        cells = [score(preds, *where) for where in COLUMNS.values()]
        table.append([ok / n for ok, n in cells])
        print(name.ljust(width) + "".join(f"{ok:>3}/{n:<3}{ok / n:>5.0%}" for ok, n in cells))
    print("change (points)".ljust(width) + "".join(f"{(b - a) * 100:>+12.0f}" for a, b in zip(*table)))
    for name, preds in methods.items():
        none = sum(p == "none" for p in preds.values())
        print(f"{name}: {none} map(s) with no hotspot")

    table = np.array(table)
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.imshow(table, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(table):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=11, color="white" if v > 0.6 else "black")
    ax.set_xticks(range(len(COLUMNS)), list(COLUMNS))
    ax.set_yticks(range(len(methods)), list(methods))
    show(fig, "step9_evaluate", f"Step 9 - correct hand, old vs new, subjects {SUBJECTS.start}-{SUBJECTS.stop - 1}")
