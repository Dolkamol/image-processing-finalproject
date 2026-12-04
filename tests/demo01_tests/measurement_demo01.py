import sys
from pathlib import Path

import cv2
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "hotspot-detection_demo01"))

from morphology_demo01 import morphology
from region_demo01 import largest_region
from threshold_demo01 import DATA_DIR, MAPS, load_map, threshold

DARK = 80               # RGB below this = electrode mark or text
ROW_TOLERANCE = 0.06    # C3, Cz and C4 share a row; fraction of the head-mask radius
COLORS = {"C3": "orange", "Cz": "white", "C4": "violet"}


def find_outline(region):
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("empty region: no outline")
    return max(contours, key=cv2.contourArea)


def find_centroid(outline):
    m = cv2.moments(outline)        # centre of the area inside the outline
    if m["m00"] == 0:
        raise ValueError("outline has no area")
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def find_electrodes(rgb, head):
    """Read C3, Cz and C4 (x, y) from the marks: C3 is the cross, Cz and C4 the dots to its right."""
    marks = head & (rgb.max(axis=2) < DARK)
    _, _, stats, centers = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    stats, centers = stats[1:], centers[1:]     # row 0 is the background
    if len(stats) == 0:
        raise ValueError("no electrode marks found")
    c3 = centers[stats[:, cv2.CC_STAT_AREA].argmax()]
    tolerance = ROW_TOLERANCE * np.sqrt(head.sum() / np.pi)
    row = [c for c in centers if abs(c[1] - c3[1]) <= tolerance and c[0] > c3[0]]
    if len(row) != 2:
        raise ValueError(f"expected Cz and C4 right of C3, found {len(row)} marks")
    cz, c4 = sorted(row, key=lambda c: c[0])
    return {"C3": c3, "Cz": cz, "C4": c4}


def distances(centroid, electrodes):
    step = np.linalg.norm(electrodes["Cz"] - electrodes["C3"])      # C3 to Cz = 1 step
    return {name: np.linalg.norm(centroid - xy) / step for name, xy in electrodes.items()}


def draw(ax, rgb, outline, centroid, electrodes):
    ax.imshow(rgb)
    closed = np.vstack([outline[:, 0], outline[:1, 0]])
    ax.plot(*closed.T, color="yellow", lw=2, label="Outline")
    ax.plot(*centroid, "*", color="lime", mec="black", ms=14, ls="none", label="Centroid", zorder=4)
    for name, xy in electrodes.items():
        ax.plot(*xy, "o", color=COLORS[name], mec="black", ms=8, ls="none", label=name, zorder=3)
        if name != "C3":        # C3 is already written on the map
            ax.annotate(name, xy, (0, 7), textcoords="offset points", ha="center",
                        path_effects=[pe.withStroke(linewidth=2, foreground="white")])


if __name__ == "__main__":
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, name in zip(axes.flat, MAPS):
        rgb, values, head = load_map(DATA_DIR / f"{name}.png")
        _, mask = threshold(values, head)
        region, _ = largest_region(morphology(mask, head))

        outline = find_outline(region)
        centroid = find_centroid(outline)
        electrodes = find_electrodes(rgb, head)
        dist = distances(centroid, electrodes)
        nearest = min(dist, key=dist.get)

        inside = cv2.pointPolygonTest(outline, tuple(map(float, centroid)), False) >= 0
        print(f"{name}: centroid = ({centroid[0]:.1f}, {centroid[1]:.1f}), "
              f"{'inside' if inside else 'OUTSIDE'} the outline, nearest = {nearest}")
        for electrode, (x, y) in electrodes.items():
            print(f"  {electrode} = ({x:.1f}, {y:.1f}), distance = {dist[electrode]:.2f} steps")

        draw(ax, rgb, outline, centroid, electrodes)
        ax.set_title(f"{name}: nearest {nearest}\n"
                     + ", ".join(f"{e} {d:.2f}" for e, d in dist.items()) + " (C3–Cz = 1)", fontsize=10)
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, facecolor="lightgray")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    plt.show()
