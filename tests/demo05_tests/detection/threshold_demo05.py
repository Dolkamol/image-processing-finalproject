import numpy as np

from config_demo05 import TOP_PERCENT
from imaging.make_maps_demo05 import HEAD


def threshold(img):
    level = np.percentile(img[HEAD], TOP_PERCENT)
    return HEAD & (np.nan_to_num(img, nan=np.inf) <= level)
