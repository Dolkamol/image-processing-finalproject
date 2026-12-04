"""Rule 2: look for the hotspot only in the central strip (C3-Cz-C4, motor cortex).

python tests/demo02_tests/rule2_strip_demo02.py               (picks an example)
python tests/demo02_tests/rule2_strip_demo02.py 8 imagery left

Both rows use the L/R contrast map and no strength check, so only the search area changes.
"""
import sys

import matplotlib.pyplot as plt

from common_demo02 import (HEAD, STRIP_AREA, SUBJECTS, contrast, detect, draw, draw_mask, finish, load_values,
                           make_map, result_text)

values = load_values()


def both_ways(key):
    m = make_map(contrast(values, key))
    return m, detect(m, HEAD), detect(m, STRIP_AREA)


if len(sys.argv) > 3:
    key = (int(sys.argv[1]), sys.argv[2], sys.argv[3])
else:   # first map that is wrong when searching the whole head and right in the strip
    key = next(k for k in ((s, c, h) for s in SUBJECTS for c in ("imagery", "real") for h in ("left", "right"))
               if both_ways(k)[1]["pred"] != k[2] and both_ways(k)[2]["pred"] == k[2])
m, head, strip = both_ways(key)
hand = key[2]

fig, axes = plt.subplots(2, 3, figsize=(12, 8.5))
for row, r, is_strip, name in ((0, head, False, "OLD: whole head"), (1, strip, True, "NEW: central strip")):
    draw(axes[row, 0], r["img"], f"{name}\ncontrast map after blur", strip=is_strip)
    draw_mask(axes[row, 1], r["thresholded"], f"strongest 10% of the {'strip' if is_strip else 'head'}",
              strip=is_strip)
    draw(axes[row, 2], m, f"largest region -> centroid\n{result_text(r, hand)}", region=r["region"],
         point=r["point"], strip=is_strip)
fig.suptitle(f"Rule 2, subject {key[0]}, {key[1]} {hand} hand (L/R contrast map).\n"
             "Top: the strongest difference is outside the motor area (possibly eye movement or vision). "
             "Bottom: only the strip between the green lines is searched.", fontsize=10)
finish(fig, f"rule2_strip_S{key[0]:02d}_{key[1]}_{hand}.png")
