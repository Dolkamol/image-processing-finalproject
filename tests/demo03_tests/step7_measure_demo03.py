"""Step 7 - Measure: centroid of the hotspot and its distance to C3, Cz, C4.

Input : hotspot region (step 6).
Output: centroid (x, y in head units) and distances in electrode steps (C3 to Cz = 1).

Run: python tests/demo03_tests/step7_measure_demo03.py [subject condition hand]
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import example_key
from imaging.make_maps import ELECTRODES, to_head

STEP = np.linalg.norm(ELECTRODES["C3"] - ELECTRODES["Cz"])


def centroid(region):
    """Centre of mass of the region in head units, or None if the region is empty."""
    if not region.any():
        return None
    m = cv2.moments(region.astype(np.uint8), binaryImage=True)
    return to_head([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def distances(point):
    return {name: np.linalg.norm(point - xy) / STEP for name, xy in ELECTRODES.items()}


if __name__ == "__main__":
    from draw_demo03 import MARKS, draw_map, show
    from step0_data_demo03 import load_values
    from step1_contrast_demo03 import contrast_map
    from step2_blur_demo03 import blur
    from step4_threshold_demo03 import threshold
    from step5_morphology_demo03 import close_open
    from step6_region_demo03 import largest_region

    key = example_key()
    m = contrast_map(load_values(), key)
    region = largest_region(close_open(threshold(blur(m))[0]))
    point = centroid(region)
    d = distances(point)
    print(f"centroid x {point[0]:+.2f}, y {point[1]:+.2f} (head units)")
    for name, v in d.items():
        print(f"  distance to {name}: {v:.2f} steps")
    fig, ax = plt.subplots(figsize=(6, 5.5))
    draw_map(ax, m, "hotspot (yellow) and centroid (star)\ndashed = distance to C3 (orange) and C4 (violet)",
             region=region, point=point, strip=True)
    for name in ("C3", "C4"):
        ax.plot(*zip(point, ELECTRODES[name]), "--", color=MARKS[name], lw=2)
    ax.text(-0.98, -0.98, "\n".join(f"to {n}: {v:.2f} steps" for n, v in d.items()), fontsize=9, va="bottom",
            bbox=dict(boxstyle="round", fc="white", alpha=0.9))
    show(fig, "step7_measure", f"Step 7 - centroid and distances: subject {key[0]}, {key[1]} {key[2]} hand")
