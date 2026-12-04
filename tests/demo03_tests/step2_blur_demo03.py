"""Step 2 - Subtract the head mean, then Gaussian blur.

Input : contrast map (step 1).
Output: smoothed map, values outside the head set to NaN.
Why   : the head mean makes "blue" mean "lower than the rest of this head"; the blur removes pixel noise
        so the threshold finds one solid area instead of specks.

Run: python tests/demo03_tests/step2_blur_demo03.py [subject condition hand]
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import BLUR, example_key
from imaging.make_maps import HEAD


def blur(m):
    img = (m - m[HEAD].mean()).astype(np.float32)
    img = cv2.GaussianBlur(img, (BLUR, BLUR), 0)
    return np.where(HEAD, img, np.nan)


if __name__ == "__main__":
    from draw_demo03 import draw_map, show
    from step0_data_demo03 import load_values
    from step1_contrast_demo03 import contrast_map

    key = example_key()
    before = contrast_map(load_values(), key)
    after = blur(before)
    print(f"head mean subtracted: {before[HEAD].mean():+.2f}%   range before {np.nanmin(before[HEAD]):+.1f}.."
          f"{np.nanmax(before[HEAD]):+.1f}%, after {np.nanmin(after):+.1f}..{np.nanmax(after):+.1f}%")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    draw_map(axes[0], before, "input: contrast map (step 1)")
    draw_map(axes[1], after, f"output: minus head mean, Gaussian blur {BLUR}x{BLUR}")
    show(fig, "step2_blur", f"Step 2 - head mean and blur: subject {key[0]}, {key[1]} {key[2]} hand")
