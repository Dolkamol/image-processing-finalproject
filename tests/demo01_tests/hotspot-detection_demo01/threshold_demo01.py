from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
MAPS = ["real_left", "real_right", "im_left", "im_right"]
COLOR_TOLERANCE = 6     # RGB distance; larger = dot or text
HEAD_SHRINK = 0.9       # the outer rim is unreliable
TOP_PERCENT = 10


def find_head(rgb):
    colored = (rgb < 250).any(axis=2).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(colored)
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()     # leaves out the colour bar
    points = np.argwhere(labels == largest)[:, ::-1].astype(np.float32)
    (x, y), radius = cv2.minEnclosingCircle(points)
    yy, xx = np.indices(labels.shape)
    return np.hypot(xx - x, yy - y) <= radius * HEAD_SHRINK


def load_map(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    head = find_head(rgb)

    colors = cKDTree(plt.get_cmap("RdBu_r")(np.arange(256))[:, :3] * 255)
    distance, _ = colors.query(rgb)
    marks = cv2.dilate((head & (distance > COLOR_TOLERANCE)).astype(np.uint8), np.ones((3, 3)))
    _, index = colors.query(cv2.inpaint(rgb, marks, 3, cv2.INPAINT_TELEA))
    return rgb, index / 127.5 - 1, head


def threshold(values, head, percent=TOP_PERCENT):
    level = np.percentile(values[head], percent)
    return level, head & (values <= level)


if __name__ == "__main__":
    fig, axes = plt.subplots(2, len(MAPS), figsize=(14, 6))
    for (top, bottom), name in zip(axes.T, MAPS):
        rgb, values, head = load_map(DATA_DIR / f"{name}.png")
        level, mask = threshold(values, head)
        print(f"{name:10s} T = {level:.2f}, area = {mask.sum() / head.sum():.1%}")

        top.imshow(rgb)
        top.set_title(name)
        bottom.imshow(mask, cmap="gray", vmin=0, vmax=1)
        bottom.set_title(f"T = {level:.2f}")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    plt.show()
