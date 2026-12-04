import numpy as np

from config import CHANNELS
from image_formation.lr_contrast import contrast
from image_formation.interpolation import make_map
from measurement.distance import distances
from predict_hand.nearest import nearest
from run_all import detect


def drop_at(ch, size):
    return np.array([size if c == ch else 0.0 for c in CHANNELS])


cases = {
    "drop at C4 for left, C3 for right": (drop_at("C4", -40), drop_at("C3", -40)),
    "both hands drop at C3, more for right": (drop_at("C3", -20), drop_at("C3", -40)),
}
for name, (left, right) in cases.items():
    values = {(1, "real", "left"): left, (1, "real", "right"): right}
    for key in values:
        point = detect(make_map(contrast(values, key)))[2]
        assert nearest(distances(point)) == key[2], (name, key, point)
print("all checks passed")
