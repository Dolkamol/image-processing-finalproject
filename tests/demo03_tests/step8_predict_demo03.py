"""Step 8 - Predict the hand: the nearer of C3 / C4 decides (no strength check, rule 3).

Input : distances (step 7).
Output: "right" (nearer C3, left brain), "left" (nearer C4, right brain), or "none" (no region).
Why no strength check: the contrast map measures the DIFFERENCE between hands, not the size of the drop. A
        person with a small but lopsided drop still points to the right hand; a -10% raw-ERD check threw
        these answers away.

run_new() chains steps 1-8 for one map and returns every intermediate result (used by steps 9 and all_steps).

Run: python tests/demo03_tests/step8_predict_demo03.py [subject condition hand]
"""
import matplotlib.pyplot as plt

from settings_demo03 import example_key
from step1_contrast_demo03 import contrast_map
from step2_blur_demo03 import blur
from step4_threshold_demo03 import threshold
from step5_morphology_demo03 import close_open
from step6_region_demo03 import largest_region
from step7_measure_demo03 import centroid, distances


def predict(dist):
    if dist is None:
        return "none"
    return "right" if dist["C3"] < dist["C4"] else "left"


def run_new(values, key):
    """The new method (steps 1-8) on one map."""
    r = dict(contrast=contrast_map(values, key))
    r["blurred"] = blur(r["contrast"])
    r["thresholded"], r["level"] = threshold(r["blurred"])
    r["cleaned"] = close_open(r["thresholded"])
    r["region"] = largest_region(r["cleaned"])
    r["point"] = centroid(r["region"])
    r["dist"] = None if r["point"] is None else distances(r["point"])
    r["pred"] = predict(r["dist"])
    return r


if __name__ == "__main__":
    from draw_demo03 import draw_map, show
    from step0_data_demo03 import load_values

    key = example_key()
    r = run_new(load_values(), key)
    verdict = "CORRECT" if r["pred"] == key[2] else "WRONG"
    print(f"distance to C3 {r['dist']['C3']:.2f}, to C4 {r['dist']['C4']:.2f} -> predicted {r['pred']} hand; "
          f"true {key[2]} -> {verdict}")
    fig, ax = plt.subplots(figsize=(6, 5.5))
    draw_map(ax, r["contrast"], f"C3 {r['dist']['C3']:.2f} vs C4 {r['dist']['C4']:.2f} steps\n"
             f"predicted {r['pred']} hand, true {key[2]} -> {verdict}", region=r["region"], point=r["point"],
             strip=True)
    show(fig, "step8_predict", f"Step 8 - prediction: subject {key[0]}, {key[1]} {key[2]} hand")
