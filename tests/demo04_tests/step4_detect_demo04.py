"""Step 4 - Detect and predict: demo03 steps 2-8 on the PNG contrast, unchanged.

Input : contrast map from the PNGs (step 3).
Output: minus head mean and blur -> central strip -> lowest 10% -> close/open -> largest piece = hotspot ->
        centroid -> nearer of C3 (right hand) / C4 (left hand). "none" if nothing is left.

run_png() chains steps 3-4 on one map (its PNGs must exist, see step 1) and returns every intermediate
result (used by step 5 and all_steps).

Run: python tests/demo04_tests/step4_detect_demo04.py [subject condition hand]
"""
from settings_demo04 import example_key
from step2_blur_demo03 import blur
from step4_threshold_demo03 import threshold
from step5_morphology_demo03 import close_open
from step6_region_demo03 import largest_region
from step7_measure_demo03 import centroid, distances
from step8_predict_demo03 import predict
from step3_contrast_demo04 import png_contrast


def run_png(key):
    r = dict(contrast=png_contrast(key))
    r["blurred"] = blur(r["contrast"])
    r["thresholded"], r["level"] = threshold(r["blurred"])
    r["cleaned"] = close_open(r["thresholded"])
    r["region"] = largest_region(r["cleaned"])
    r["point"] = centroid(r["region"])
    r["dist"] = None if r["point"] is None else distances(r["point"])
    r["pred"] = predict(r["dist"])
    return r


def describe(r, hand):
    if r["dist"] is None:
        return f"no hotspot -> WRONG (true {hand})"
    verdict = "CORRECT" if r["pred"] == hand else "WRONG"
    return f"C3 {r['dist']['C3']:.2f} vs C4 {r['dist']['C4']:.2f} steps -> {r['pred']}, true {hand}: {verdict}"


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from draw_demo04 import draw_map, draw_mask, show
    from step0_data_demo04 import load_values
    from step8_predict_demo03 import run_new
    from step1_make_png_demo04 import make_png

    values = load_values()
    key = example_key()
    for h in ("left", "right"):
        make_png(values, (key[0], key[1], h))
    r, n = run_png(key), run_new(values, key)
    overlap = (r["thresholded"] & n["thresholded"]).sum() / (r["thresholded"] | n["thresholded"]).sum()
    for name, x in (("PNG    ", r), ("numbers", n)):
        print(f"{name}: level {x['level']:+.2f}%, mask {x['thresholded'].sum()} px -> hotspot "
              f"{x['region'].sum()} px; {describe(x, key[2])}")
    print(f"threshold masks overlap {overlap:.0%}")
    fig, axes = plt.subplots(1, 4, figsize=(21, 5))
    draw_map(axes[0], r["blurred"], "PNG contrast, minus head mean, blur", strip=True, colorbar=False)
    draw_mask(axes[1], r["thresholded"], f"lowest 10% of the strip\n{r['thresholded'].sum()} px "
              f"(overlap with numbers {overlap:.0%})", strip=True)
    draw_map(axes[2], r["contrast"], f"PNG: hotspot (yellow), centroid (star)\n{describe(r, key[2])}",
             region=r["region"], point=r["point"], strip=True, colorbar=False)
    draw_map(axes[3], n["contrast"], f"demo03 from the numbers\n{describe(n, key[2])}", region=n["region"],
             point=n["point"], strip=True, colorbar=False)
    show(fig, "step4_detect", f"Step 4 - detect and predict: subject {key[0]}, {key[1]} {key[2]} hand")
