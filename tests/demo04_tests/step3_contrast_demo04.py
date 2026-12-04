"""Step 3 - L/R contrast from the two PNGs of the same person (demo03 rule 1, on images).

Input : the decoded maps (step 2) of this hand and the other hand, same subject and condition.
Output: this hand's map minus the mean of the two maps, pixel by pixel.
Why it is the same as demo03: demo03 subtracts the 19 electrode values and then makes the map. Making the map
        is linear (a weighted sum of the electrode values), so subtracting the maps gives the same result,
        apart from the PNG rounding of step 2.

Run: python tests/demo04_tests/step3_contrast_demo04.py [subject condition hand]
"""
from settings_demo04 import example_key
from step2_read_png_demo04 import decoded_map


def png_contrast(key):
    subject, condition, _ = key
    mean = (decoded_map((subject, condition, "left")) + decoded_map((subject, condition, "right"))) / 2
    return decoded_map(key) - mean


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    from draw_demo04 import draw_map, show
    from step0_data_demo04 import load_values
    from step1_contrast_demo03 import contrast_map
    from step1_make_png_demo04 import make_png
    from imaging.make_maps import HEAD

    values = load_values()
    key = example_key()
    subject, condition, hand = key
    other = "right" if hand == "left" else "left"
    for h in ("left", "right"):
        make_png(values, (subject, condition, h))
    this, that = decoded_map(key), decoded_map((subject, condition, other))
    ours, theirs = png_contrast(key), contrast_map(values, key)
    print(f"contrast from PNGs vs demo03 contrast from numbers: max difference "
          f"{np.abs(ours - theirs)[HEAD].max():.2f}%, mean {np.abs(ours - theirs)[HEAD].mean():.2f}%")
    fig, axes = plt.subplots(1, 5, figsize=(24, 5))
    vmax = max(np.abs(m[HEAD]).max() for m in (this, that))
    draw_map(axes[0], this, f"PNG: {hand} hand (this)", vmax=vmax)
    draw_map(axes[1], that, f"PNG: {other} hand (other)", vmax=vmax)
    draw_map(axes[2], (this + that) / 2, "mean of the two", vmax=vmax)
    cmax = np.abs(theirs[HEAD]).max()
    draw_map(axes[3], ours, "output: this - mean, from the PNGs\nblue = drops MORE for this hand", vmax=cmax)
    draw_map(axes[4], theirs, "demo03: the same from the numbers\n(for comparison)", vmax=cmax)
    show(fig, "step3_contrast", f"Step 3 - L/R contrast from PNGs: subject {subject}, {condition} {hand} hand")
