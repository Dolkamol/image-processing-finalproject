import numpy as np

from config import STRIP
from image_formation.interpolation import ELECTRODES, GY, HEAD

STRIP_AREA = HEAD & (np.abs(GY - ELECTRODES["C3"][1]) <= STRIP)
