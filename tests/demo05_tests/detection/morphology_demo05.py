import cv2
import numpy as np

from config_demo05 import KERNEL_FRACTION
from imaging.make_maps_demo05 import HEAD

_DIAMETER = 2 * np.sqrt(HEAD.sum() / np.pi)
_SIZE = max(3, 2 * round((KERNEL_FRACTION * _DIAMETER - 1) / 2) + 1)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_SIZE, _SIZE))


def close_open(mask):
    out = np.pad(mask.astype(np.uint8), _SIZE)
    out = cv2.morphologyEx(cv2.morphologyEx(out, cv2.MORPH_CLOSE, KERNEL), cv2.MORPH_OPEN, KERNEL)
    return HEAD & (out[_SIZE:-_SIZE, _SIZE:-_SIZE] > 0)
