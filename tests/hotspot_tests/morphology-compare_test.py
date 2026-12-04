import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "works"))
from hotspot_detection.threshold import threshold
from image_formation.interpolation import HEAD, make_map
from image_formation.lr_contrast import contrast
from preprocessing.gaussian_blur import blur
from signal_processing.beta_erd import load_values

MAPS = [(1, "real", "left"), (1, "real", "right"), (1, "imagery", "left"), (1, "imagery", "right")]

KERNEL_FRACTION = 0.06      # kernel diameter / diameter of the head mask
METHODS = ["Erode", "Dilate", "Open", "Close", "Open-close", "Close-open"]
USED = "Close-open"


def make_kernel(head, fraction=KERNEL_FRACTION):
    diameter = 2 * np.sqrt(head.sum() / np.pi)
    size = max(3, 2 * round((fraction * diameter - 1) / 2) + 1)      # odd
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def morphology(mask, head, method=USED, fraction=KERNEL_FRACTION):
    kernel = make_kernel(head, fraction)
    pad = kernel.shape[0]       # keeps the picture border from affecting the result
    out = np.pad(mask.astype(np.uint8), pad)
    if method == "Erode":
        out = cv2.erode(out, kernel)
    elif method == "Dilate":
        out = cv2.dilate(out, kernel)
    elif method in ("Open", "Close", "Open-close", "Close-open"):
        for step in method.lower().split("-"):
            op = cv2.MORPH_OPEN if step == "open" else cv2.MORPH_CLOSE
            out = cv2.morphologyEx(out, op, kernel)
    else:
        raise ValueError(f"unknown method: {method}")
    return head & (out[pad:-pad, pad:-pad] > 0)


def region_sizes(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)


if __name__ == "__main__":
    columns = ["Threshold", *METHODS]
    fig, axes = plt.subplots(len(MAPS), len(columns), figsize=(16, 9))
    values = load_values()
    head = HEAD
    for row, (subject, condition, hand) in zip(axes, MAPS):
        name = f"S{subject:03d} {condition} {hand}"
        maps = {h: make_map(values[(subject, condition, h)]) for h in ("left", "right")}
        mask = threshold(blur(contrast(maps, hand)))
        print(f"{name}: kernel {make_kernel(head).shape[0]} px")
        for ax, method in zip(row, columns):
            result = mask if method == "Threshold" else morphology(mask, head, method)
            print(f"  {method:10s} area = {result.sum() / head.sum():5.1%}, regions = {region_sizes(result)}")
            ax.imshow(result, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{name}\n{method}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    plt.show()
