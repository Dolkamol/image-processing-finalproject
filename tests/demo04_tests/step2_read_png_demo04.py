"""Step 2 - Read the PNG: turn each colour back into ERD% with the colour scale.

Input : a PNG (step 1).
Output: 128 x 128 ERD% map decoded from the colours (works/imaging/png_io.read_png).
How   : the colour scale has 256 colours from -PNG_RANGE (dark blue) to +PNG_RANGE (dark red). Each pixel takes
        the value of the nearest of these colours. Dark blue therefore stays the LOWEST value, unlike a
        single channel or R - B, where white or medium blue can come out "bluer" than dark blue.
Cost  : 256 steps over 2 x PNG_RANGE %, so each value is rounded to a step of 2 x PNG_RANGE / 256 %;
        values beyond +-PNG_RANGE are cut off at the end of the scale.

Run: python tests/demo04_tests/step2_read_png_demo04.py [subject condition hand]
"""
from settings_demo04 import PNG_RANGE, example_key
from imaging.png_io import read_png
from step1_make_png_demo04 import png_path


def decoded_map(key):
    """ERD% map of one (subject, condition, hand), read from its PNG."""
    return read_png(png_path(key))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    from draw_demo04 import draw_map, show
    from step0_data_demo04 import load_values
    from step1_make_png_demo04 import make_png
    from imaging.make_maps import HEAD, make_map

    values = load_values()
    key = example_key()
    make_png(values, key)
    erd, back = make_map(values[key]), decoded_map(key)
    error = np.where(HEAD, back - erd, np.nan)
    clipped = (np.abs(erd) > PNG_RANGE) & HEAD
    print(f"step of the scale: {2 * PNG_RANGE / 256:.2f}%; error max {np.nanmax(np.abs(error)):.2f}%, "
          f"mean {np.nanmean(np.abs(error)):.2f}%; {clipped.sum()} pixel(s) beyond +-{PNG_RANGE}%")
    fig, axes = plt.subplots(1, 4, figsize=(21, 5), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.2]))
    vmax = np.abs(erd[HEAD]).max()
    draw_map(axes[0], erd, "true ERD% map (numbers, for comparison)", vmax=vmax)
    draw_map(axes[1], back, "output: decoded from the PNG", vmax=vmax)
    draw_map(axes[2], error, "error = decoded - true")
    ax = axes[3]
    ax.scatter(erd[HEAD], back[HEAD], s=3, color="steelblue")
    ax.plot([erd[HEAD].min(), erd[HEAD].max()], [erd[HEAD].min(), erd[HEAD].max()], "k--", lw=1, label="no error")
    ax.set_xlabel("true value (%)")
    ax.set_ylabel("decoded from the PNG (%)")
    ax.set_title("each pixel: decoded vs true\nlowest stays lowest (same order)", fontsize=9)
    ax.legend(fontsize=8)
    show(fig, "step2_read_png", f"Step 2 - PNG -> ERD%: subject {key[0]}, {key[1]} {key[2]} hand")
