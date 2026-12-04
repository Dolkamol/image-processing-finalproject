"""Overview: every step of the PNG method on one map, in one figure, with demo03's answer at the end.

Run: python tests/demo04_tests/all_steps_demo04.py [subject condition hand]
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from settings_demo04 import BLUR, PNG_RANGE, TOP_PERCENT, example_key
from draw_demo04 import draw_map, draw_mask, draw_rgb, show
from step0_data_demo04 import load_values
from step8_predict_demo03 import run_new
from step1_make_png_demo04 import make_png
from step2_read_png_demo04 import decoded_map
from step4_detect_demo04 import describe, run_png

values = load_values()
key = example_key()
subject, condition, hand = key
other = "right" if hand == "left" else "left"
paths = {h: make_png(values, (subject, condition, h)) for h in (hand, other)}
r, n = run_png(key), run_new(values, key)
rgb = {h: np.flipud(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)) for h, p in paths.items()}

fig, axes = plt.subplots(2, 5, figsize=(21, 10.6))
a = axes.ravel()
draw_rgb(a[0], rgb[hand], f"1. input: {paths[hand].name}\n(the map to label, scale +-{PNG_RANGE}%)")
draw_rgb(a[1], rgb[other], f"1. input: {paths[other].name}\n(same person, other hand)")
draw_map(a[2], decoded_map(key), f"2. colours -> ERD%, {hand} hand", colorbar=False)
draw_map(a[3], r["contrast"], "3. contrast = this - mean of the two\nblue = drops MORE for this hand",
         colorbar=False)
draw_map(a[4], r["blurred"], f"4. minus head mean, blur {BLUR}x{BLUR}", strip=True, colorbar=False)
draw_mask(a[5], r["thresholded"], f"4. lowest {TOP_PERCENT}% of the strip\n{r['thresholded'].sum()} px",
          strip=True)
draw_mask(a[6], r["cleaned"], "4. close then open", strip=True)
draw_mask(a[7], r["region"], "4. largest piece = hotspot\nstar = centroid", strip=True, point=r["point"])
draw_map(a[8], r["contrast"], f"4. PNG result\n{describe(r, hand)}", region=r["region"], point=r["point"],
         strip=True, colorbar=False)
draw_map(a[9], n["contrast"], f"demo03 from the numbers\n{describe(n, hand)}", region=n["region"],
         point=n["point"], strip=True, colorbar=False)
show(fig, f"all_steps_S{subject:02d}_{condition}_{hand}",
     f"demo03's method from PNGs, all steps: subject {subject}, {condition}, {hand} hand. "
     "Orange = C3 (right hand), violet = C4 (left hand)")
