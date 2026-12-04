import cv2
import numpy as np

from config import KERNEL_FRACTION
from image_formation.interpolation import HEAD

_DIAMETER = 2 * np.sqrt(HEAD.sum() / np.pi)
SIZE = max(3, 2 * round((KERNEL_FRACTION * _DIAMETER - 1) / 2) + 1)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SIZE, SIZE))


def _apply(mask, op):
    out = np.pad(mask.astype(np.uint8), SIZE)
    return HEAD & (cv2.morphologyEx(out, op, KERNEL)[SIZE:-SIZE, SIZE:-SIZE] > 0)


def close_open(mask):
    return _apply(_apply(mask, cv2.MORPH_CLOSE), cv2.MORPH_OPEN)
