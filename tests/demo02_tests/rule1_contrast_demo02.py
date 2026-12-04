"""Rule 1: compare each person's left and right maps (L/R contrast).

python tests/demo02_tests/rule1_contrast_demo02.py        (picks an imagery-left example)
python tests/demo02_tests/rule1_contrast_demo02.py 3      (subject 3, imagery)

Shows the person's left map, right map and their mean, then each map minus the mean.
Search area = whole head and no strength check in both rows, so only rule 1 changes.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from common_demo02 import (CHANNELS, HEAD, SUBJECTS, contrast, detect, draw, finish, load_values, make_map,
                           person_mean, result_text)

values = load_values()


def both_ways(subject, condition="imagery"):
    plain = {h: detect(make_map(values[(subject, condition, h)])) for h in ("left", "right")}
    diff = {h: detect(make_map(contrast(values, (subject, condition, h)))) for h in ("left", "right")}
    return plain, diff


if len(sys.argv) > 1:
    subject = int(sys.argv[1])
else:   # first person whose imagery left is wrong on the plain map and right after contrast
    subject = next(s for s in SUBJECTS if both_ways(s)[0]["left"]["pred"] != "left"
                   and all(both_ways(s)[1][h]["pred"] == h for h in ("left", "right")))
plain, diff = both_ways(subject)
key = lambda h: (subject, "imagery", h)

fig, axes = plt.subplots(2, 3, figsize=(12, 8.5))
vmax = max(np.abs(make_map(values[key(h)])[HEAD]).max() for h in ("left", "right"))
for ax, h in zip(axes[0], ("left", "right")):
    r = plain[h]
    draw(ax, make_map(values[key(h)]), f"OLD: imagery {h} hand, ERD%\n{result_text(r, h)}",
         vmax=vmax, region=r["region"], point=r["point"])
draw(axes[0, 2], make_map(person_mean(values, key("left"))), "person mean = (left + right) / 2\n"
     "the drop this person has whatever the hand", vmax=vmax)

cmax = max(np.abs(make_map(contrast(values, key(h)))[HEAD]).max() for h in ("left", "right"))
for ax, h in zip(axes[1], ("left", "right")):
    r = diff[h]
    draw(ax, make_map(contrast(values, key(h))), f"NEW: {h} minus person mean\n{result_text(r, h)}",
         vmax=cmax, region=r["region"], point=r["point"])

ax = axes[1, 2]
c3, c4 = CHANNELS.index("C3"), CHANNELS.index("C4")
labels = ["left", "right", "mean", "left - mean", "right - mean"]
data = [values[key("left")], values[key("right")], person_mean(values, key("left")),
        contrast(values, key("left")), contrast(values, key("right"))]
x = np.arange(len(labels))
ax.bar(x - 0.2, [d[c3] for d in data], 0.4, color="orange", label="C3 (left brain -> right hand)")
ax.bar(x + 0.2, [d[c4] for d in data], 0.4, color="violet", label="C4 (right brain -> left hand)")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, labels, rotation=20)
ax.set_ylabel("ERD% (more negative = bigger drop)")
ax.set_title("C3 vs C4: the lower bar wins", fontsize=9)
ax.legend(fontsize=7)

fig.suptitle(f"Rule 1, subject {subject}, imagery. Top: each map alone. Bottom: each map minus the person's mean.\n"
             "Blue = drop, yellow = hotspot (top 10%), star = centroid", fontsize=10)
finish(fig, f"rule1_contrast_S{subject:02d}.png")
