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
    maps = {"left": make_map(left), "right": make_map(right)}
    for hand in maps:
        point = detect(contrast(maps, hand))[2]
        assert nearest(distances(point)) == hand, (name, hand, point)
print("all checks passed")
