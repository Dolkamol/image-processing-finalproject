"""The whole new method on one map, every step as a picture.

python tests/demo02_tests/pipeline_demo02.py                  (subject 1, imagery, left hand)
python tests/demo02_tests/pipeline_demo02.py 3 imagery left

Steps: ERD% maps -> person mean -> contrast (rule 1) -> blur -> central strip (rule 2) -> strongest 10%
-> close/open -> largest region -> centroid and distance to C3/C4 -> hand (no strength check, rule 3).
"""
import sys

import matplotlib.pyplot as plt

from common_demo02 import (STRIP_AREA, contrast, detect, distances, draw, draw_mask, finish, load_values, make_map,
                           person_mean, result_text)

values = load_values()
key = (int(sys.argv[1]), sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else (1, "imagery", "left")
subject, condition, hand = key
other = "right" if hand == "left" else "left"

this_map = make_map(values[key])
other_map = make_map(values[(subject, condition, other)])
mean_map = make_map(person_mean(values, key))
diff_map = make_map(contrast(values, key))
r = detect(diff_map, STRIP_AREA)
d = distances(r["point"]) if r["point"] is not None else None

fig, axes = plt.subplots(2, 5, figsize=(19, 9.8))
a = axes.ravel()
draw(a[0], this_map, f"1. ERD% map, {condition} {hand} hand\n(the map we want to label)")
draw(a[1], other_map, f"2. ERD% map, {condition} {other} hand\n(same person, other hand)")
draw(a[2], mean_map, "3. person mean = (left + right) / 2\ndrop this person has for either hand")
draw(a[3], diff_map, "4. RULE 1: map 1 minus map 3\nblue = drops MORE for this hand")
draw(a[4], r["img"], "5. subtract head mean, Gaussian blur 7x7")
draw_mask(a[5], STRIP_AREA, "6. RULE 2: central strip\n(search area, between green lines)", strip=True)
draw_mask(a[6], r["thresholded"], "7. strongest 10% of the strip\n(threshold)", strip=True)
draw_mask(a[7], r["morphed"], "8. close then open\n(fill holes, remove specks)", strip=True)
draw_mask(a[8], r["region"], "9. largest connected region\n= hotspot", strip=True, point=r["point"])
dist = f"to C3 {d['C3']:.2f}, to C4 {d['C4']:.2f} steps" if d else "no region"
draw(a[9], diff_map, f"10. nearer of C3/C4: {dist}\nRULE 3 (no strength check): {result_text(r, hand)}",
     region=r["region"], point=r["point"], strip=True)
fig.suptitle(f"New method, step by step: subject {subject}, {condition}, {hand} hand. "
             "Orange = C3 (right hand), violet = C4 (left hand), yellow = hotspot, star = centroid", fontsize=11)
finish(fig, f"pipeline_S{subject:02d}_{condition}_{hand}.png")
