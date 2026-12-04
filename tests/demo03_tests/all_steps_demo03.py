"""Overview: every step of the new method on one map, in one figure.

Run: python tests/demo03_tests/all_steps_demo03.py [subject condition hand]
"""
import matplotlib.pyplot as plt

from settings_demo03 import BLUR, TOP_PERCENT, example_key
from draw_demo03 import draw_map, draw_mask, show
from step0_data_demo03 import erd_map, load_values
from step1_contrast_demo03 import person_mean
from step3_strip_demo03 import STRIP_AREA
from step8_predict_demo03 import run_new
from imaging.make_maps import make_map

values = load_values()
key = example_key()
subject, condition, hand = key
other = "right" if hand == "left" else "left"
r = run_new(values, key)
verdict = "CORRECT" if r["pred"] == hand else "WRONG"

fig, axes = plt.subplots(2, 5, figsize=(19, 9.8))
a = axes.ravel()
draw_map(a[0], erd_map(values, key), f"0. ERD% map, {hand} hand\n(the map to label)", colorbar=False)
draw_map(a[1], erd_map(values, (subject, condition, other)), f"0. ERD% map, {other} hand\n(same person)",
         colorbar=False)
draw_map(a[2], make_map(person_mean(values, subject, condition)), "1a. person mean of both hands", colorbar=False)
draw_map(a[3], r["contrast"], "1b. contrast = this hand - mean\nblue = drops MORE for this hand", colorbar=False)
draw_map(a[4], r["blurred"], f"2. minus head mean, blur {BLUR}x{BLUR}", colorbar=False)
draw_mask(a[5], STRIP_AREA, "3. central strip (search area)", strip=True)
draw_mask(a[6], r["thresholded"], f"4. strongest {TOP_PERCENT}% of the strip", strip=True)
draw_mask(a[7], r["cleaned"], "5. close then open", strip=True)
draw_mask(a[8], r["region"], "6. largest region = hotspot\n7. star = centroid", strip=True, point=r["point"])
dist = f"C3 {r['dist']['C3']:.2f} vs C4 {r['dist']['C4']:.2f} steps" if r["dist"] else "no region"
draw_map(a[9], r["contrast"], f"8. {dist}\npredicted {r['pred']}, true {hand} -> {verdict}", region=r["region"],
         point=r["point"], strip=True, colorbar=False)
show(fig, f"all_steps_S{subject:02d}_{condition}_{hand}",
     f"New method, all steps: subject {subject}, {condition}, {hand} hand. "
     "Orange = C3 (right hand), violet = C4 (left hand)")
