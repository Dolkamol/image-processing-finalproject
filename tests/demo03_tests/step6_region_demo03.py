"""Step 6 - Largest connected region = the hotspot.

Input : cleaned mask (step 5).
Output: one region (yes/no mask); empty if the mask is empty.
Why   : the mask may still hold several pieces; the largest is taken as the hotspot.

Run: python tests/demo03_tests/step6_region_demo03.py [subject condition hand]
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import example_key


def pieces(mask):
    """Label image (0 = background) and the area of each piece 1..n."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels, stats[1:, cv2.CC_STAT_AREA]


def largest_region(mask):
    labels, areas = pieces(mask)
    if len(areas) == 0:
        return np.zeros(mask.shape, bool)
    return labels == 1 + areas.argmax()


if __name__ == "__main__":
    from draw_demo03 import draw_mask, show, _decorate
    from step0_data_demo03 import load_values
    from step1_contrast_demo03 import contrast_map
    from step2_blur_demo03 import blur
    from step4_threshold_demo03 import threshold
    from step5_morphology_demo03 import close_open

    key = example_key()
    mask = close_open(threshold(blur(contrast_map(load_values(), key)))[0])
    labels, areas = pieces(mask)
    region = largest_region(mask)
    print(f"{len(areas)} piece(s), areas {[int(a) for a in areas]} px -> largest = {areas.max() if len(areas) else 0} px")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    shown = np.where(labels > 0, labels, np.nan)
    axes[0].imshow(shown, cmap="tab10", origin="lower", extent=(-1, 1, -1, 1), vmin=1, vmax=10)
    _decorate(axes[0], f"input: cleaned mask (step 5)\n{len(areas)} piece(s), one colour each", strip=True)
    draw_mask(axes[1], region, f"output: largest piece = hotspot\n{region.sum()} px", strip=True)
    show(fig, "step6_region", f"Step 6 - largest region: subject {key[0]}, {key[1]} {key[2]} hand")
