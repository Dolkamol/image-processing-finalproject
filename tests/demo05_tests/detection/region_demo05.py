import cv2
import numpy as np

from config_demo05 import MIN_DROP


def largest_region(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count == 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()


def strong_enough(region, erd_map):
    return bool(region.any()) and erd_map[region].mean() <= MIN_DROP
