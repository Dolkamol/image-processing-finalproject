import matplotlib.pyplot as plt
import numpy as np

from config import HEAD_RADIUS, STRIP
from evaluate.compare import COLUMNS, score
from image_formation.interpolation import AXIS, ELECTRODES

GROUPS = [("real", "left"), ("real", "right"), ("imagery", "left"), ("imagery", "right")]
MARKS = {"C3": "orange", "Cz": "white", "C4": "violet"}
LEGEND = ("blue = drops more for this hand, yellow = hotspot, star = centroid, "
          "green dashes = central strip, orange = C3 (right hand), violet = C4 (left hand), nose up")


def draw(ax, r, title, colorbar=False):
    vmax = np.nanmax(np.abs(r["img"]))
    im = ax.imshow(r["img"], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=(-1, 1, -1, 1))
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="% ERD").ax.tick_params(labelsize=7)
    ax.add_patch(plt.Circle((0, 0), HEAD_RADIUS, fill=False, color="black", lw=1))
    for y in (ELECTRODES["C3"][1] - STRIP, ELECTRODES["C3"][1] + STRIP):
        ax.axhline(y, color="green", ls="--", lw=1)
    if r["region"].any():
        ax.contour(AXIS, AXIS, r["region"], levels=[0.5], colors="yellow", linewidths=1.5)
    for name, xy in ELECTRODES.items():
        ax.plot(*xy, "o", ms=5, color=MARKS[name], mec="black")
    if r["point"] is not None:
        ax.plot(*r["point"], "*", ms=12, color="lime", mec="black")
    ok = r["pred"] == r["hand"]
    ax.set_title(f"{title}\npredicted {r['pred']} {'OK' if ok else 'WRONG'}", fontsize=8,
                 color="black" if ok else "red")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.axis("off")


def _find(rows, subject, condition, hand):
    return next(r for r in rows if (r["subject"], r["condition"], r["hand"]) == (subject, condition, hand))


def plot_person(rows, subject, path):
    mine = [r for r in rows if r["subject"] == subject]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    for ax, (condition, hand) in zip(axes, GROUPS):
        draw(ax, _find(mine, subject, condition, hand), f"{condition}, true {hand} hand", colorbar=True)
    ok, n = score(mine, None, None)
    fig.suptitle(f"Subject {subject}: {ok}/{n} correct\n{LEGEND}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_all(rows, path):
    subjects = sorted({r["subject"] for r in rows})
    fig, axes = plt.subplots(len(GROUPS), len(subjects), figsize=(2.1 * len(subjects), 9.5), squeeze=False)
    for ax_row, (condition, hand) in zip(axes, GROUPS):
        ok, n = score(rows, condition, hand)
        ax_row[0].text(-1.15, 0, f"{condition} {hand}\n{ok}/{n}", ha="right", va="center", fontsize=10)
        for ax, subject in zip(ax_row, subjects):
            draw(ax, _find(rows, subject, condition, hand), f"S{subject}")
    ok, n = score(rows, None, None)
    fig.suptitle(f"All subjects: {ok}/{n} ({ok / n:.0%}) correct. Colour scale per map.\n{LEGEND}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_accuracy(rows, path):
    cells = [score(rows, *w) for w in COLUMNS.values()]
    fig, ax = plt.subplots(figsize=(11, 1.8))
    ax.imshow([[ok / n for ok, n in cells]], cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for j, (ok, n) in enumerate(cells):
        ax.text(j, 0, f"{ok / n:.0%}\n{ok}/{n}", ha="center", va="center", color="white" if ok / n > 0.6 else "black")
    ax.set_xticks(range(len(COLUMNS)), list(COLUMNS))
    ax.set_yticks([])
    ax.set_title("Correct prediction of the hand")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
