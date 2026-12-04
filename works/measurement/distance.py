import numpy as np

from image_formation.interpolation import ELECTRODES

STEP = np.linalg.norm(ELECTRODES["C3"] - ELECTRODES["Cz"])


def distances(point):
    return {name: np.linalg.norm(point - xy) / STEP for name, xy in ELECTRODES.items()}
