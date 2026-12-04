import cv2
import numpy as np

from imaging.make_maps_demo05 import ELECTRODES, to_head

STEP = np.linalg.norm(ELECTRODES["C3"] - ELECTRODES["Cz"])


def centroid(region):
    m = cv2.moments(region.astype(np.uint8), binaryImage=True)
    return to_head([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def distances(point):
    return {name: np.linalg.norm(point - xy) / STEP for name, xy in ELECTRODES.items()}
