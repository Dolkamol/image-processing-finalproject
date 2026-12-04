"""Inverse-image demo 00: mark C3 on the r² map with an inverted mask.

Same steps as Example 1 of https://www.geeksforgeeks.org/python/opencv-invert-mask/
    1. colour image -> HSV
    2. cv2.inRange keeps one colour range: here red-orange = high r² in the jet colormap
    3. erode, open, dilate to clean the mask
    4. cv2.bitwise_not inverts the mask
Then the inverted mask turns everything except the hotspot gray, and C3 is labelled.

The r² map comes from Q-eeg_demo00_test.py.

Run:  python tests/demo00_tests/Inverimage_demo00_test.py   (press any key to close the windows)
"""

import importlib.util
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mne
import numpy as np

# "Q-eeg_demo00_test.py" has a '-' in its name, so load it from its path.
_spec = importlib.util.spec_from_file_location(
    "qeeg", Path(__file__).resolve().parent / "Q-eeg_demo00_test.py")
qeeg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qeeg)

FREQ = 11.0  # Hz, one of qeeg.MAP_FREQS

# HSV range of the hotspot colours (OpenCV hue 0-179: red 0, orange 15, yellow 30)
LOWER = np.array([0, 100, 100])
UPPER = np.array([25, 255, 255])  # up to orange: yellow would also catch the T4 edge


def r2_topomap_image(freq=FREQ):
    """Draw the r² topomap (jet) and return it as a BGR image plus the C3 pixel (x, y)."""
    raw = mne.io.read_raw_edf(qeeg.find_edf(), preload=True, verbose="error")
    rests, tasks, _ = qeeg.get_timeline(raw)
    lap, names, fs = qeeg.prepare(raw)
    _, _, maps, _, _ = qeeg.erd_r2(lap, fs, rests, tasks)
    values = np.clip(maps[freq], 0, None)  # ERD only

    info = mne.create_info(names, sfreq=fs, ch_types="eeg")
    info.set_montage("colin27_1020")
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap="jet", contours=0,
                         sensors=False, mask=np.array([n == "C3" for n in names]),
                         mask_params=dict(marker="o"))

    # read the C3 position from its marker, then remove the marker from the picture
    marker = next(ln for ln in ax.lines if ln.get_marker() == "o")
    c3_display = ax.transData.transform(marker.get_xydata()[0])
    marker.remove()

    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    scale = img.shape[1] / fig.bbox.width  # display pixels -> image pixels
    c3 = (int(c3_display[0] * scale), int(img.shape[0] - c3_display[1] * scale))
    plt.close(fig)
    return img, c3


def invert_mask(img):
    """Example 1: HSV -> inRange -> erode / open / dilate -> bitwise_not."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel)

    inverted = cv2.bitwise_not(mask)
    return mask, inverted


def mark_c3(img, inverted, c3):
    """Gray everywhere the inverted mask is white, keep the hotspot in colour, label C3."""
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    result = img.copy()
    result[inverted == 255] = gray[inverted == 255]

    cv2.drawMarker(result, c3, (0, 0, 0), cv2.MARKER_CROSS, 12, 2)
    cv2.putText(result, "C3", (c3[0] + 8, c3[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 2)
    return result


def test_inverted_mask_is_opposite():
    img = np.zeros((40, 40, 3), np.uint8)
    img[10:30, 10:30] = (0, 0, 255)  # red square (BGR)
    mask, inverted = invert_mask(img)
    assert mask[20, 20] == 255 and inverted[20, 20] == 0
    assert (cv2.bitwise_and(mask, inverted) == 0).all()


if __name__ == "__main__":
    img, c3 = r2_topomap_image()
    mask, inverted = invert_mask(img)
    result = mark_c3(img, inverted, c3)
    print(f"C3 at pixel {c3}, inside hotspot: {mask[c3[1], c3[0]] == 255}")

    cv2.imshow("Original r2 map", img)
    cv2.imshow("Mask", mask)
    cv2.imshow("Inverted mask", inverted)
    cv2.imshow("C3 marked", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
