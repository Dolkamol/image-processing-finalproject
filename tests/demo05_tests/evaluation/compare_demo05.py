import matplotlib.pyplot as plt
import numpy as np

from imaging.make_maps_demo05 import AXIS, ELECTRODES

GROUPS = {"real L": ("real", "left"), "real R": ("real", "right"),
          "imag L": ("imagery", "left"), "imag R": ("imagery", "right")}
COLUMNS = [*GROUPS, "real", "imagery", "overall"]
ANSWERS = ["left", "right", "unclear", "none"]


def _pick(rows, column):
    if column in GROUPS:
        return [r for r in rows if (r["condition"], r["hand"]) == GROUPS[column]]
    return rows if column == "overall" else [r for r in rows if r["condition"] == column]


def accuracy(rows, column):
    chosen = _pick(rows, column)
    return sum(r["pred"] == r["hand"] for r in chosen), len(chosen)


def by_method(rows):
    return {m: [r for r in rows if r["method"] == m] for m in dict.fromkeys(r["method"] for r in rows)}


def print_tables(rows):
    methods = by_method(rows)
    width = max(map(len, methods)) + 2
    print("\nCORRECT / TOTAL and % (unclear and no-hotspot count as wrong)")
    print("method".ljust(width) + "".join(c.rjust(12) for c in COLUMNS))
    for name, mine in methods.items():
        cells = [accuracy(mine, c) for c in COLUMNS]
        print(name.ljust(width) + "".join(f"{ok:>3}/{n:<3}{ok / n:>5.0%}" for ok, n in cells))

    print("\nCONFUSION: true hand -> predicted left / right / unclear / none")
    print("method".ljust(width) + "true left".rjust(18) + "true right".rjust(18))
    for name, mine in methods.items():
        cells = ["/".join(str(sum(r["pred"] == a for r in mine if r["hand"] == hand)) for a in ANSWERS)
                 for hand in ("left", "right")]
        print(name.ljust(width) + "".join(c.rjust(18) for c in cells))


def plot_accuracy(rows, path):
    methods = by_method(rows)
    table = np.array([[ok / n for ok, n in (accuracy(mine, c) for c in COLUMNS)] for mine in methods.values()])
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(methods) + 1.5))
    ax.imshow(table, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(table):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.6 else "black")
    ax.set_xticks(range(len(COLUMNS)), COLUMNS)
    ax.set_yticks(range(len(methods)), list(methods))
    ax.set_title("Correct prediction of the hand (% of maps)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_maps(rows, path):
    subjects = sorted({r["subject"] for r in rows})
    vmax = max(np.nanmax(np.abs(r["img"])) for r in rows)
    fig, axes = plt.subplots(len(GROUPS), len(subjects), figsize=(2.2 * len(subjects), 9), squeeze=False)
    for ax_row, (label, (condition, hand)) in zip(axes, GROUPS.items()):
        for ax, subject in zip(ax_row, subjects):
            r = next(r for r in rows if (r["subject"], r["condition"], r["hand"]) == (subject, condition, hand))
            ax.imshow(r["img"], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=(-1, 1, -1, 1))
            if r["region"].any():
                ax.contour(AXIS, AXIS, r["region"], levels=[0.5], colors="yellow", linewidths=1.5)
            for name, xy in ELECTRODES.items():
                ax.plot(*xy, "o", ms=4, color={"C3": "orange", "Cz": "white", "C4": "violet"}[name], mec="black")
            if r["point"] is not None:
                ax.plot(*r["point"], "*", ms=12, color="lime", mec="black")
            mark = "OK" if r["pred"] == hand else "X"
            ax.set_title(f"S{subject} {label}: {r['pred']} {mark}", fontsize=8, color="black" if mark == "OK" else "red")
            ax.axis("off")
    fig.suptitle(f"{rows[0]['method']}\nyellow = hotspot, star = centroid, orange = C3, violet = C4 "
                 f"(nose up, colour = ERD% vs head mean, blue = drop)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
