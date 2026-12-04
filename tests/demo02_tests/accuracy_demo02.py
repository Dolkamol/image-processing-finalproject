"""Accuracy of each version, adding one rule at a time, on all subjects in SUBJECTS.

python tests/demo02_tests/accuracy_demo02.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common_demo02 import METHODS, SUBJECTS, baseline, contrast, finish, load_values, run_method

values = load_values()
GROUPS = {"real L": ("real", "left"), "real R": ("real", "right"), "imag L": ("imagery", "left"),
          "imag R": ("imagery", "right")}
COLUMNS = [*GROUPS, "real", "imagery", "overall"]

preds = {name: {k: run_method(values, k, **opts)["pred"] for k in values} for name, opts in METHODS.items()}
preds["baseline: C3 vs C4 ERD%, no image"] = {k: baseline(values[k]) for k in values}
preds["baseline + L/R contrast, no image"] = {k: baseline(contrast(values, k)) for k in values}


def score(p, column):
    keys = [k for k in p if (column == "overall" or k[1] == column or (k[1], k[2]) == GROUPS.get(column))]
    return sum(p[k] == k[2] for k in keys), len(keys)


print(f"Subjects {SUBJECTS.start}-{SUBJECTS.stop - 1}, correct / total ('no hotspot' counts as wrong)")
width = max(map(len, preds)) + 2
print("method".ljust(width) + "".join(c.rjust(11) for c in COLUMNS))
table = []
for name, p in preds.items():
    cells = [score(p, c) for c in COLUMNS]
    table.append([ok / n for ok, n in cells])
    print(name.ljust(width) + "".join(f"{ok:>3}/{n:<3}{ok / n:>4.0%}" for ok, n in cells))
    none = sum(v == "none" for v in p.values())
    if none:
        print(" " * width + f"({none} maps: no hotspot)")

table = np.array(table)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.imshow(table, cmap="Greens", vmin=0, vmax=1, aspect="auto")
for (i, j), v in np.ndenumerate(table):
    ax.text(j, i, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.6 else "black")
ax.set_xticks(range(len(COLUMNS)), COLUMNS)
ax.set_yticks(range(len(preds)), list(preds))
ax.set_title(f"Correct hand, subjects {SUBJECTS.start}-{SUBJECTS.stop - 1}: adding one rule at a time")
finish(fig, "accuracy_demo02.png")
