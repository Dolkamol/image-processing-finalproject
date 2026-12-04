import mne
import numpy as np
from scipy.interpolate import RBFInterpolator

from config import CHANNELS, MASK_RADIUS, SIZE

AXIS = np.linspace(-1, 1, SIZE)
GX, GY = np.meshgrid(AXIS, AXIS)
HEAD = GX ** 2 + GY ** 2 <= MASK_RADIUS ** 2
_POS = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
_CENTRE = np.mean([_POS[c] for c in ["Fpz", "T7", "Oz", "T8"]], axis=0)


def flatten(channels):
    xyz = np.array([_POS[ch] for ch in channels]) - _CENTRE
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    r = np.arccos(xyz[:, 2]) / (np.pi / 2) * 0.72
    angle = np.arctan2(xyz[:, 1], xyz[:, 0])
    return np.c_[np.cos(angle), np.sin(angle)] * r[:, None]


XY = flatten(CHANNELS)
ELECTRODES = dict(zip(["C3", "Cz", "C4"], flatten(["C3", "Cz", "C4"])))


def make_map(erd):
    return RBFInterpolator(XY, erd, kernel="thin_plate_spline")(np.c_[GX.ravel(), GY.ravel()]).reshape(SIZE, SIZE)


def to_head(pixel):
    return np.asarray(pixel) / (SIZE - 1) * 2 - 1
