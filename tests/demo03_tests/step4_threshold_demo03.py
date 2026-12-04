"""Step 4 - Threshold: keep the strongest TOP_PERCENT of the strip.

Input : blurred map (step 2) and the strip (step 3).
Output: yes/no mask, plus the level used.
Why   : a percentile always keeps the same share of the strip, so weak imagery maps and strong real maps
        both give a mask (a fixed level like -15% gave no mask on most imagery maps).

Run: python tests/demo03_tests/step4_threshold_demo03.py [subject condition hand]
"""
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import TOP_PERCENT, example_key
from step3_strip_demo03 import STRIP_AREA


def threshold(img, area=STRIP_AREA):
    level = np.nanpercentile(img[area], TOP_PERCENT)
    return area & (np.nan_to_num(img, nan=np.inf) <= level), level


if __name__ == "__main__":
    from draw_demo03 import draw_map, draw_mask, show
    from step0_data_demo03 import load_values
    from step1_contrast_demo03 import contrast_map
    from step2_blur_demo03 import blur

    key = example_key()
    img = blur(contrast_map(load_values(), key))
    mask, level = threshold(img)
    print(f"level = {level:+.2f}% (the {TOP_PERCENT}th percentile in the strip); kept {mask.sum()} pixels "
          f"of {STRIP_AREA.sum()} ({mask.sum() / STRIP_AREA.sum():.0%})")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    draw_map(axes[0], np.where(STRIP_AREA, img, np.nan), "input: blurred map inside the strip", strip=True,
             vmax=np.nanmax(np.abs(img)))
    axes[1].hist(img[STRIP_AREA], bins=40, color="lightgray", edgecolor="gray")
    axes[1].axvline(level, color="red", lw=2, label=f"level {level:+.2f}%")
    axes[1].set_xlabel("value (%)")
    axes[1].set_ylabel("pixels")
    axes[1].set_title(f"values in the strip: keep the lowest {TOP_PERCENT}%", fontsize=9)
    axes[1].legend(fontsize=8)
    draw_mask(axes[2], mask, f"output: {mask.sum()} pixels kept", strip=True)
    show(fig, "step4_threshold", f"Step 4 - threshold: subject {key[0]}, {key[1]} {key[2]} hand")
