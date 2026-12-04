import tempfile
from pathlib import Path

import numpy as np

from config_demo05 import CHANNELS, PNG_RANGE
from imaging.make_maps_demo05 import HEAD, make_map
from imaging.png_io_demo05 import read_png, save_png
from measurement.measure_demo05 import distances
from prediction import rules_demo05 as rules
from run_all_demo05 import detect

drop_at = lambda ch: np.array([-40.0 if c == ch else 0.0 for c in CHANNELS])

for ch, hand in (("C3", "right"), ("C4", "left")):
    erd_map = make_map(drop_at(ch))
    for laplacian in (False, True):
        _, _, point = detect(erd_map, laplacian)
        assert rules.nearest(distances(point)) == hand, (ch, laplacian, point)
    assert rules.baseline(drop_at(ch)) == hand

assert detect(make_map(np.zeros(len(CHANNELS))), False)[2] is None, "flat map must give no hotspot"

png = Path(tempfile.mkdtemp()) / "t.png"
erd_map = make_map(drop_at("C3"))
save_png(png, erd_map)
error = np.abs(read_png(png) - erd_map)[HEAD].max()
assert error <= 2 * (2 * PNG_RANGE / 256), f"PNG round trip error {error:.2f}% ERD"
print("all checks passed")
