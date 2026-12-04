"""Step 1 - Make the PNGs: the input of demo04.

Input : ERD% values (step 0).
Output: output/png/S01_imagery_left.png, one PNG per (subject, condition, hand): the plain ERD% map in
        Person A's format (works/imaging/png_io.save_png): RdBu_r, fixed scale -PNG_RANGE..+PNG_RANGE %,
        nose up, no axes or colour bar.
Why a fixed scale: the same colour then means the same ERD% in every PNG, so the colours can be turned
        back into numbers (step 2) and two PNGs can be subtracted (step 3).
From here on only the PNGs are used; the numbers are not passed on.

Run: python tests/demo04_tests/step1_make_png_demo04.py [subject condition hand]
"""
from settings_demo04 import PNG_DIR, PNG_RANGE, example_key
from imaging.make_maps import make_map
from imaging.png_io import save_png


def png_path(key):
    return PNG_DIR / f"S{key[0]:02d}_{key[1]}_{key[2]}.png"


def make_png(values, key):
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    path = png_path(key)
    save_png(path, make_map(values[key]))
    return path


if __name__ == "__main__":
    import cv2
    import matplotlib.pyplot as plt
    import numpy as np

    from draw_demo04 import draw_map, draw_rgb, show
    from step0_data_demo04 import load_values
    from imaging.make_maps import HEAD

    values = load_values()
    key = example_key()
    erd = make_map(values[key])
    path = make_png(values, key)
    rgb = np.flipud(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
    print(f"saved {path}")
    print(f"map range {erd[HEAD].min():+.1f}..{erd[HEAD].max():+.1f}%, PNG scale -{PNG_RANGE}..+{PNG_RANGE}%; "
          f"{len(np.unique(erd[HEAD]))} different values -> {len(np.unique(rgb[HEAD].reshape(-1, 3), axis=0))} "
          f"different colours")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    draw_map(axes[0], erd, "input: ERD% map (numbers)", vmax=PNG_RANGE)
    draw_rgb(axes[1], rgb, f"output: {path.name}\ncolours only, scale +-{PNG_RANGE}%")
    show(fig, "step1_make_png", f"Step 1 - ERD% map -> PNG: subject {key[0]}, {key[1]} {key[2]} hand")
