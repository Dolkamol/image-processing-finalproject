import numpy as np

from config import TOP_PERCENT
from preprocessing.central_strip import STRIP_AREA


def threshold(img):
    level = np.nanpercentile(img[STRIP_AREA], TOP_PERCENT)
    return STRIP_AREA & (np.nan_to_num(img, nan=np.inf) <= level)
