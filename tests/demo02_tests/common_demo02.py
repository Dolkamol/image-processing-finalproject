"""Shared code for demo02: the three logic changes for imagery left hand.

1. L/R contrast: subtract the person's own mean of the left and right maps (same condition).
2. Central strip: look for the hotspot only along the C3-Cz-C4 line (motor cortex).
3. No strength check: do not throw away a hotspot because the raw ERD% drop is small.

Uses the image-making and detection code in works/ unchanged.
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WORKS = Path(__file__).resolve().parents[2] / "works"
sys.path.insert(0, str(WORKS))

from config import CHANNELS, MIN_DROP, RUNS, TOP_PERCENT  # noqa: E402
from detection.morphology import close_open  # noqa: E402
from detection.preprocess import preprocess  # noqa: E402
from detection.region import largest_region  # noqa: E402
from imaging.make_maps import ELECTRODES, GY, HEAD, XY, make_map  # noqa: E402
from measurement.measure import centroid, distances  # noqa: E402
from prediction.rules import baseline, nearest  # noqa: E402

SUBJECTS = range(1, 12)
STRIP = 0.30            # half-width of the central strip, in head units (C3-Cz is about 0.45)
OUT = Path(__file__).resolve().parent / "output"
VALUES = OUT / "values_demo02.csv"
STRIP_AREA = HEAD & (np.abs(GY - ELECTRODES["C3"][1]) <= STRIP)

# The four versions compared: each adds one change to the one before.
METHODS = {
    "A. old (plain, whole head, strength check)": dict(use_contrast=False, area="head", check=True),
    "B. + rule 1: L/R contrast": dict(use_contrast=True, area="head", check=True),
    "C. + rule 2: central strip": dict(use_contrast=True, area="strip", check=True),
    "D. + rule 3: no strength check (new)": dict(use_contrast=True, area="strip", check=False),
}


def load_values():
    """ERD% per (subject, condition, hand), 19 channels. Cached in output/values_demo02.csv."""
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
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    values = {}
    for r in rows:
        values.setdefault((int(r["subject"]), r["condition"], r["hand"]), {})[r["channel"]] = float(r["erd_percent"])
    return {k: np.array([v[ch] for ch in CHANNELS]) for k, v in sorted(values.items())}


def person_mean(values, key):
    subject, condition, _ = key
    return (values[(subject, condition, "left")] + values[(subject, condition, "right")]) / 2


def contrast(values, key):
    """Rule 1: this hand minus the person's own left/right mean."""
    return values[key] - person_mean(values, key)


def detect(erd_map, area=HEAD, strength_map=None):
    """Same steps as works/ (no Laplacian), with a choice of search area and strength check.

    strength_map=None means no strength check (rule 3)."""
    img = preprocess(erd_map, False)
    level = np.nanpercentile(img[area], TOP_PERCENT)
    thresholded = area & (np.nan_to_num(img, nan=np.inf) <= level)
    morphed = close_open(thresholded)
    region = largest_region(morphed)
    point = centroid(region) if region.any() else None
    drop = strength_map[region].mean() if strength_map is not None and region.any() else None
    strong = strength_map is None or (drop is not None and drop <= MIN_DROP)
    pred = nearest(distances(point)) if point is not None and strong else "none"
    return dict(img=img, thresholded=thresholded, morphed=morphed, region=region,
                point=point, drop=drop, strong=strong, pred=pred)


def run_method(values, key, use_contrast, area, check):
    raw_map = make_map(values[key])
    used = make_map(contrast(values, key)) if use_contrast else raw_map
    return detect(used, STRIP_AREA if area == "strip" else HEAD, raw_map if check else None)


# ---------- drawing ----------

def head_only(m):
    return np.where(HEAD, m, np.nan)


def draw(ax, m, title, vmax=None, region=None, point=None, strip=False, cmap="RdBu_r", vmin=None):
    """Scalp map, nose up, blue = drop. Yellow = hotspot, star = centroid, orange = C3, violet = C4."""
    m = head_only(m)
    vmax = vmax or np.nanmax(np.abs(m))
    im = ax.imshow(m, cmap=cmap, vmin=-vmax if vmin is None else vmin, vmax=vmax, origin="lower",
                   extent=(-1, 1, -1, 1))
    ax.add_patch(plt.Circle((0, 0), 0.9, fill=False, color="black", lw=1))
    ax.plot(*XY.T, ".", color="gray", ms=3)
    for name, colour in (("C3", "orange"), ("Cz", "white"), ("C4", "violet")):
        ax.plot(*ELECTRODES[name], "o", ms=6, color=colour, mec="black")
        ax.annotate(name, ELECTRODES[name], xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
    if strip:
        for y in (ELECTRODES["C3"][1] - STRIP, ELECTRODES["C3"][1] + STRIP):
            ax.axhline(y, color="green", ls="--", lw=1.2)
    if region is not None and region.any():
        ax.contour(np.linspace(-1, 1, m.shape[0]), np.linspace(-1, 1, m.shape[0]), region,
                   levels=[0.5], colors="yellow", linewidths=1.8)
    if point is not None:
        ax.plot(*point, "*", ms=14, color="lime", mec="black")
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    return im


def draw_mask(ax, mask, title, strip=False, region=None, point=None):
    """Binary mask: black = kept pixels."""
    draw(ax, mask.astype(float) * 0.8, title, vmin=0, vmax=1, cmap="Greys", strip=strip, region=region, point=point)


def result_text(r, hand):
    if r["pred"] == "none":
        why = f" (mean ERD% {r['drop']:+.0f} > {MIN_DROP})" if r["drop"] is not None else ""
        return f"no hotspot{why} -> WRONG"
    return f"predicted {r['pred']} -> {'OK' if r['pred'] == hand else 'WRONG'}"


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / name, dpi=130)
    print(f"saved {OUT / name}")
    plt.show()
