"""Step 5 - Evaluate: demo03's method from the PNGs, compared with demo03 from the numbers.

Every map is saved as a PNG (step 1), read back (step 2), and steps 3-4 run on it.
Reported for subjects 1-11 (as demo03) and 1-40. "No hotspot" counts as wrong.
Also printed: how often the PNG gives the same answer as the numbers, and how much the threshold masks overlap.

Run: python tests/demo04_tests/step5_evaluate_demo04.py      (writes 160 PNGs, about 10 seconds)
"""
import matplotlib.pyplot as plt
import numpy as np

from settings_demo04 import SMALL, SUBJECTS
from step0_data_demo04 import load_values
from step8_predict_demo03 import run_new
from step9_evaluate_demo03 import COLUMNS, score
from step1_make_png_demo04 import make_png
from step4_detect_demo04 import run_png


if __name__ == "__main__":
    from draw_demo04 import show

    values = load_values()
    for key in values:
        make_png(values, key)
    runs = {"NUMBERS (demo03)": {k: run_new(values, k) for k in values},
            "PNG (demo04)": {k: run_png(k) for k in values}}
    base = runs["NUMBERS (demo03)"]
    width = max(map(len, runs)) + 2

    tables = {}
    for subjects in (SMALL, SUBJECTS):
        label = f"subjects {subjects.start}-{subjects.stop - 1}"
        keys = [k for k in values if k[0] in subjects]
        print(f"\n{label}: correct / total")
        print("method".ljust(width) + "".join(c.rjust(12) for c in COLUMNS)
              + "   same as numbers   mask overlap (mean, min)   no hotspot")
        table = []
        for name, results in runs.items():
            preds = {k: results[k]["pred"] for k in keys}
            cells = [score(preds, *where) for where in COLUMNS.values()]
            table.append([ok / n for ok, n in cells])
            same = sum(preds[k] == base[k]["pred"] for k in keys)
            overlap = [(results[k]["thresholded"] & base[k]["thresholded"]).sum()
                       / (results[k]["thresholded"] | base[k]["thresholded"]).sum() for k in keys]
            none = sum(p == "none" for p in preds.values())
            print(name.ljust(width) + "".join(f"{ok:>3}/{n:<3}{ok / n:>5.0%}" for ok, n in cells)
                  + f"   {same:>7}/{len(keys):<9} {np.mean(overlap):>10.0%}, {min(overlap):.0%} {none:>18}")
        tables[label] = np.array(table)

    fig, axes = plt.subplots(2, 1, figsize=(12, 4.5))
    for ax, (label, table) in zip(axes, tables.items()):
        ax.imshow(table, cmap="Greens", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(table):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10, color="white" if v > 0.6 else "black")
        ax.set_xticks(range(len(COLUMNS)), list(COLUMNS))
        ax.set_yticks(range(len(runs)), list(runs))
        ax.set_title(label, fontsize=10)
    show(fig, "step5_evaluate", "Step 5 - correct hand: numbers vs PNG")
