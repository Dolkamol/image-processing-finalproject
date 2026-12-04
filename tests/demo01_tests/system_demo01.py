"""Run the whole process on one picture: read -> threshold -> morphology -> largest region -> measurement.

python tests/demo01_tests/system_demo01.py              (asks for the file name)
python tests/demo01_tests/system_demo01.py final.png    (file in tests/pic; .png may be left out)
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from measurement_demo01 import DARK, distances, draw, find_centroid, find_electrodes, find_outline
# importing measurement puts hotspot-detection on the path
from morphology_demo01 import morphology
from region_demo01 import largest_region
from threshold_demo01 import load_map, threshold

PIC_DIR = Path(__file__).resolve().parents[1] / "pic"
MIN_OFFSET = 0.2        # a lone mark closer to the midline (fraction of the mask radius) is not C3 or C4


def find_picture(name):
    path = PIC_DIR / name
    if not path.suffix:
        path = path.with_suffix(".png")
    if not path.is_file():
        available = ", ".join(sorted(p.name for p in PIC_DIR.glob("*.png")))
        raise FileNotFoundError(f"{path.name} is not in {PIC_DIR}. Available: {available}")
    return path


def locate_electrodes(rgb, head):
    """Read the marks; if the map has only one cross, estimate the rest from the head. Returns (electrodes, estimated)."""
    marks = head & (rgb.max(axis=2) < DARK)
    count, _, _, centers = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    if count != 2:      # background + one mark
        return find_electrodes(rgb, head), False

    x, y = centers[1]
    middle = np.nonzero(head)[1].mean()
    if abs(x - middle) < MIN_OFFSET * np.sqrt(head.sum() / np.pi):
        raise ValueError("the only electrode mark is on the midline, so it is not C3 or C4")
    left, right = sorted([x, 2 * middle - x])       # the head is symmetric: C4 mirrors C3
    return {"C3": np.array([left, y]), "Cz": np.array([middle, y]), "C4": np.array([right, y])}, True


def run(path):
    rgb, values, head = load_map(path)

    level, mask = threshold(values, head)
    cleaned = morphology(mask, head)
    region, sizes = largest_region(cleaned)
    if not sizes:
        raise ValueError("no hotspot left after morphology")

    outline = find_outline(region)
    centroid = find_centroid(outline)
    electrodes, estimated = locate_electrodes(rgb, head)
    dist = distances(centroid, electrodes)
    nearest = min(dist, key=dist.get)
    inside = cv2.pointPolygonTest(outline, tuple(map(float, centroid)), False) >= 0

    print(f"\n{path.name}")
    print(f"Threshold : T = {level:.2f}, area = {mask.sum() / head.sum():.1%}")
    print(f"Morphology: area = {cleaned.sum() / head.sum():.1%}, regions = {sizes}")
    print(f"Hotspot   : area = {region.sum() / head.sum():.1%}")
    print(f"Centroid  : ({centroid[0]:.1f}, {centroid[1]:.1f}), {'inside' if inside else 'OUTSIDE'} the outline")
    if estimated:
        print("Electrodes: only one mark on the map; the other two are ESTIMATED from head symmetry")
    for name, (x, y) in electrodes.items():
        print(f"  {name} = ({x:.1f}, {y:.1f}), distance = {dist[name]:.2f} steps (C3-Cz = 1)")
    print(f"Nearest   : {nearest}")

    fig, axes = plt.subplots(1, 5, figsize=(17, 4.8))
    panels = {"Original": rgb, f"Threshold: T = {level:.2f}": mask,
              "Close-open": cleaned, "Largest region": region}
    for ax, (title, picture) in zip(axes, panels.items()):
        ax.imshow(picture, cmap="gray", vmin=0, vmax=1)     # cmap is ignored for the RGB map
        ax.set_title(title, fontsize=10)
    draw(axes[-1], rgb, outline, centroid, electrodes)
    axes[-1].set_title(f"Nearest {nearest}\n" + ", ".join(f"{e} {d:.2f}" for e, d in dist.items()), fontsize=10)
    for ax in axes:
        ax.axis("off")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, facecolor="lightgray")
    fig.suptitle(path.name + (" (electrodes partly estimated)" if estimated else ""))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else input("File name in tests/pic: ")
    try:
        run(find_picture(name.strip()))
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
    plt.show()
