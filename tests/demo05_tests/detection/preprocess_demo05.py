import cv2
import numpy as np

from config_demo05 import BLUR, LAPLACIAN_KSIZE, SHARPEN
from imaging.make_maps_demo05 import HEAD


def preprocess(erd_map, laplacian):
    img = (erd_map - erd_map[HEAD].mean()).astype(np.float32)
    img = cv2.GaussianBlur(img, (BLUR, BLUR), 0)
    if laplacian:
        lap = cv2.Laplacian(img, cv2.CV_32F, ksize=LAPLACIAN_KSIZE)
        img = img - SHARPEN * lap / np.abs(lap[HEAD]).max() * np.abs(img[HEAD]).max()
    return np.where(HEAD, img, np.nan)
