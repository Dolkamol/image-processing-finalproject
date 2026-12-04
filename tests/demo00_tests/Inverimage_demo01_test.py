"""Inverse-image demo 01: Example 2 of https://www.geeksforgeeks.org/python/opencv-invert-mask/

    1. colour image -> HSV
    2. cv2.inRange keeps the red-orange colours (= high r² in the jet colormap)
    3. cv2.bitwise_not inverts the mask
    4. cv2.bitwise_and(img, img, mask=inverted) -> the C3 hotspot becomes black,
       everything else keeps its colour

The r² topomap image comes from Inverimage_demo00_test.py.

Run:  python tests/demo00_tests/Inverimage_demo01_test.py   (press any key to close the windows)
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so demo00 is found from anywhere
from Inverimage_demo00_test import LOWER, UPPER, r2_topomap_image  # noqa: E402


def example2(img):
    """HSV -> inRange -> bitwise_not -> bitwise_and. Returns (mask, inverted, result)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    inverted = cv2.bitwise_not(mask)
    result = cv2.bitwise_and(img, img, mask=inverted)
    return mask, inverted, result


def test_example2_blacks_out_hotspot():
    img = np.full((40, 40, 3), 200, np.uint8)  # light gray background
    img[10:30, 10:30] = (0, 0, 255)             # red square (BGR)
    _, _, result = example2(img)
    assert tuple(result[20, 20]) == (0, 0, 0)        # red square -> black
    assert tuple(result[0, 0]) == (200, 200, 200)    # background unchanged


if __name__ == "__main__":
    img, c3 = r2_topomap_image()
    mask, inverted, result = example2(img)
    print(f"C3 at pixel {c3}, blacked out: {(result[c3[1], c3[0]] == 0).all()}")

    cv2.imshow("Original r2 map", img)
    cv2.imshow("Mask", mask)
    cv2.imshow("Inverted mask", inverted)
    cv2.imshow("Example 2: C3 hotspot black", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
