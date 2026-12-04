"""Rule 3: no strength check on the contrast map.

python tests/demo02_tests/rule3_strength_demo02.py             (picks an example)
python tests/demo02_tests/rule3_strength_demo02.py 2 real right

Both use the L/R contrast map in the central strip. The old check asks that the raw ERD% inside the
hotspot is -10% or lower. The contrast map measures the difference between hands, not the size of the drop.
"""
import sys

import matplotlib.pyplot as plt

from common_demo02 import (MIN_DROP, STRIP_AREA, SUBJECTS, contrast, detect, draw, finish, load_values, make_map,
                           result_text)

values = load_values()


def both_ways(key):
    raw, m = make_map(values[key]), make_map(contrast(values, key))
    return raw, m, detect(m, STRIP_AREA, strength_map=raw), detect(m, STRIP_AREA)


if len(sys.argv) > 3:
    key = (int(sys.argv[1]), sys.argv[2], sys.argv[3])
else:   # first map thrown away by the check that is right without it
    key = next(k for k in ((s, c, h) for s in SUBJECTS for c in ("imagery", "real") for h in ("left", "right"))
               if both_ways(k)[2]["pred"] == "none" and both_ways(k)[3]["pred"] == k[2])
raw, m, checked, free = both_ways(key)
hand = key[2]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
draw(axes[0], m, f"contrast map: hotspot found\nmean contrast inside = {m[free['region']].mean():+.1f}%",
     region=free["region"], point=free["point"], strip=True)
draw(axes[1], raw, f"OLD: check raw ERD% inside the same hotspot\nmean = {checked['drop']:+.1f}%, needs <= {MIN_DROP}%"
     f"\n{result_text(checked, hand)}", region=checked["region"], strip=True)
draw(axes[2], m, f"NEW: no strength check\n{result_text(free, hand)}", region=free["region"], point=free["point"],
     strip=True)
fig.suptitle(f"Rule 3, subject {key[0]}, {key[1]} {hand} hand. The hotspot is in the right place, "
             "but this person's raw drop is small, so the old check threw the answer away.", fontsize=10)
finish(fig, f"rule3_strength_S{key[0]:02d}_{key[1]}_{hand}.png")
