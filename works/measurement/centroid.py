import cv2
import numpy as np

from image_formation.interpolation import to_head


def centroid(region):
    if not region.any():
        return None
    m = cv2.moments(region.astype(np.uint8), binaryImage=True)
    return to_head([m["m10"] / m["m00"], m["m01"] / m["m00"]])

