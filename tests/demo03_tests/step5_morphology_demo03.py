"""Step 5 - Morphology: close, then open.

Input : threshold mask (step 4).
Output: cleaned mask.
Why   : closing fills small holes and joins nearby pieces; opening removes specks and thin bridges.
        Elliptical kernel, KERNEL_FRACTION of the head diameter.

Run: python tests/demo03_tests/step5_morphology_demo03.py [subject condition hand]
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import KERNEL_FRACTION, example_key
from imaging.make_maps import HEAD

DIAMETER = 2 * np.sqrt(HEAD.sum() / np.pi)
SIZE = max(3, 2 * round((KERNEL_FRACTION * DIAMETER - 1) / 2) + 1)    # odd number of pixels
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SIZE, SIZE))


def _apply(mask, op):
    out = np.pad(mask.astype(np.uint8), SIZE)       # padding so the image edge does not act as a wall
    return HEAD & (cv2.morphologyEx(out, op, KERNEL)[SIZE:-SIZE, SIZE:-SIZE] > 0)


def close_open(mask):
    return _apply(_apply(mask, cv2.MORPH_CLOSE), cv2.MORPH_OPEN)


if __name__ == "__main__":
    from draw_demo03 import draw_mask, show
    from step0_data_demo03 import load_values
    from step1_contrast_demo03 import contrast_map
    from step2_blur_demo03 import blur
    from step4_threshold_demo03 import threshold

    key = example_key()
    mask, _ = threshold(blur(contrast_map(load_values(), key)))
    closed = _apply(mask, cv2.MORPH_CLOSE)
    opened = _apply(closed, cv2.MORPH_OPEN)
    count = lambda m: cv2.connectedComponents(m.astype(np.uint8))[0] - 1
    for name, m in (("input", mask), ("after close", closed), ("after open", opened)):
        print(f"{name:12} {m.sum():5} pixels, {count(m)} piece(s)")
    print(f"kernel: ellipse {SIZE} x {SIZE} px")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    draw_mask(axes[0], mask, f"input: threshold mask (step 4)\n{mask.sum()} px, {count(mask)} piece(s)", strip=True)
    draw_mask(axes[1], closed, f"close (fill holes, join)\n{closed.sum()} px, {count(closed)} piece(s)", strip=True)
    draw_mask(axes[2], opened, f"output: then open (remove specks)\n{opened.sum()} px, {count(opened)} piece(s)",
              strip=True)
    show(fig, "step5_morphology", f"Step 5 - close then open ({SIZE} x {SIZE} ellipse): "
                                  f"subject {key[0]}, {key[1]} {key[2]} hand")
