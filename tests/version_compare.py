"""Version table: the first pipeline, then each change added one at a time, on the same subjects as works/.

A. first pipeline: plain map of this hand, search the whole head, strength check (mean ERD% in the hotspot <= -10)
B. A + left/right contrast
C. B + central strip
D. C without the strength check  (= the final pipeline in works/run_all.py)
Also two methods with no image at all: compare ERD% at C3 and C4 directly, before and after the contrast.

Uses the final code in works/ and the saved ERD% values (works/output/values.csv, made by run_all.py).
Run from the repo root:  python tests/version_compare.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "works"))

from config import CHANNELS, SUBJECTS  # noqa: E402
from signal_processing.beta_erd import load_values  # noqa: E402
from image_formation.interpolation import HEAD, make_map  # noqa: E402
from image_formation.lr_contrast import contrast  # noqa: E402
from preprocessing.gaussian_blur import blur  # noqa: E402
from preprocessing.central_strip import STRIP_AREA  # noqa: E402
from hotspot_detection.morphology import close_open  # noqa: E402
from hotspot_detection.region import largest_region  # noqa: E402
from measurement.centroid import centroid  # noqa: E402
from measurement.distance import distances  # noqa: E402
from predict_hand.nearest import nearest  # noqa: E402
from evaluate.compare import COLUMNS, score  # noqa: E402

MIN_DROP = -10          # strength check of the first pipeline: mean plain ERD% in the hotspot must be this or lower
TOP_PERCENT = 10        # same threshold share as works/

VERSIONS = {            # (use contrast, search area, strength check)
    "A. first pipeline (plain map, whole head, strength check)": (False, HEAD, True),
    "B. A + left/right contrast": (True, HEAD, True),
    "C. B + central strip": (True, STRIP_AREA, True),
    "D. C without strength check (final)": (True, STRIP_AREA, False),
}


def predict(plain, used, area, check):
    """Same steps as works/run_all.py, with a choice of search area and an optional strength check."""
    img = blur(used)
    level = np.nanpercentile(img[area], TOP_PERCENT)
    region = largest_region(close_open(area & (np.nan_to_num(img, nan=np.inf) <= level)))
    if not region.any() or (check and plain[region].mean() > MIN_DROP):
        return "none"
    return nearest(distances(centroid(region)))


def no_image(erd):
    return "right" if erd[CHANNELS.index("C3")] < erd[CHANNELS.index("C4")] else "left"


values = load_values()
maps = {key: make_map(erd) for key, erd in values.items()}
results = {}
for name, (use_contrast, area, check) in VERSIONS.items():
    rows = []
    for (s, c, h) in values:
        used = contrast({x: maps[(s, c, x)] for x in ("left", "right")}, h) if use_contrast else maps[(s, c, h)]
        rows.append(dict(condition=c, hand=h, pred=predict(maps[(s, c, h)], used, area, check)))
    results[name] = rows
results["No image: C3 vs C4 ERD%"] = [dict(condition=c, hand=h, pred=no_image(erd))
                                      for (s, c, h), erd in values.items()]
results["No image: C3 vs C4 after contrast"] = [
    dict(condition=c, hand=h, pred=no_image(erd - (values[(s, c, "left")] + values[(s, c, "right")]) / 2))
    for (s, c, h), erd in values.items()]

print(f"Subjects {SUBJECTS.start}-{SUBJECTS.stop - 1}: correct / total ('no hotspot' counts as wrong)")
width = max(map(len, results)) + 2
print("version".ljust(width) + "".join(c.rjust(12) for c in COLUMNS) + "  no hotspot")
for name, rows in results.items():
    cells = "".join(f"{ok:>4}/{n:<3}{ok / n:>5.0%}" for ok, n in (score(rows, *w) for w in COLUMNS.values()))
    print(name.ljust(width) + cells + f"{sum(r['pred'] == 'none' for r in rows):>12}")
