import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from config_demo05 import CMAP, PNG_RANGE

_LUT = cKDTree(plt.get_cmap(CMAP)(np.linspace(0, 1, 256))[:, :3] * 255)


def save_png(path, erd_map):
    plt.imsave(path, erd_map, cmap=CMAP, vmin=-PNG_RANGE, vmax=PNG_RANGE, origin="lower")


def read_png(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    _, index = _LUT.query(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    values = (index + 0.5) / 256 * 2 * PNG_RANGE - PNG_RANGE
    return np.flipud(values)
