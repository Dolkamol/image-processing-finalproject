import cv2
import numpy as np

from config import BLUR
from image_formation.interpolation import HEAD


def blur(m):
    img = cv2.GaussianBlur((m - m[HEAD].mean()).astype(np.float32), (BLUR, BLUR), 0)
    return np.where(HEAD, img, np.nan)
