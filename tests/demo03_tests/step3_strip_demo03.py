"""Step 3 - Central strip (rule 2): where the hotspot may be.

Input : the head.
Output: STRIP_AREA, the part of the head within STRIP of the C3-Cz-C4 line (motor cortex).
Why   : the strongest left/right difference is often at the forehead or back of the head, which may be eye
        movement or vision towards the target, not the hand. Steps 4-6 only look inside the strip.

Run: python tests/demo03_tests/step3_strip_demo03.py [subject condition hand]
"""
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import STRIP, example_key
from imaging.make_maps import ELECTRODES, GY, HEAD

STRIP_AREA = HEAD & (np.abs(GY - ELECTRODES["C3"][1]) <= STRIP)


if __name__ == "__main__":
    from draw_demo03 import draw_map, draw_mask, show
    from step0_data_demo03 import load_values
    from step1_contrast_demo03 import contrast_map
    from step2_blur_demo03 import blur

    key = example_key()
    img = blur(contrast_map(load_values(), key))
    print(f"strip = |y - y(C3)| <= {STRIP}: {STRIP_AREA.sum()} of {HEAD.sum()} head pixels "
          f"({STRIP_AREA.sum() / HEAD.sum():.0%})")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    draw_map(axes[0], img, "input: blurred map (step 2)\nwhole head", strip=True)
    draw_mask(axes[1], STRIP_AREA, f"strip: {STRIP_AREA.sum() / HEAD.sum():.0%} of the head", strip=True)
    draw_map(axes[2], np.where(STRIP_AREA, img, np.nan), "output: what steps 4-6 can see", strip=True,
             vmax=np.nanmax(np.abs(img)))
    show(fig, "step3_strip", f"Step 3 - central strip: subject {key[0]}, {key[1]} {key[2]} hand")
