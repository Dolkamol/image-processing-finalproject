from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

IMAGE_PATH = Path(__file__).resolve().parents[2] / "data" / "real_right.png"
COLORBAR_X = 320        # colour bar starts here
COLOR_TOLERANCE = 6     # RGB distance; larger = dot or text
HEAD_SHRINK = 0.9       # the outer rim is unreliable
FIXED_LEVEL = -0.5
TOP_PERCENT = 10


def load_map(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(img[:, :COLORBAR_X], cv2.COLOR_BGR2RGB)

    colored = (rgb < 250).any(axis=2)
    points = np.argwhere(colored)[:, ::-1].astype(np.float32)
    (x, y), radius = cv2.minEnclosingCircle(points)
    yy, xx = np.indices(colored.shape)
    head = np.hypot(xx - x, yy - y) <= radius * HEAD_SHRINK

    colors = plt.get_cmap("RdBu_r")(np.arange(256))[:, :3] * 255
    distance, _ = cKDTree(colors).query(rgb)
    marks = cv2.dilate((head & (distance > COLOR_TOLERANCE)).astype(np.uint8), np.ones((3, 3)))
    clean = cv2.inpaint(rgb, marks, 3, cv2.INPAINT_TELEA)
    _, index = cKDTree(colors).query(clean)
    return rgb, index / 127.5 - 1, head


def percentile_threshold(values, percent=TOP_PERCENT):
    return np.percentile(values, percent)


def otsu_threshold(values):
    drop = np.round(np.clip(-values, 0, 1) * 255).astype(np.uint8)
    level, _ = cv2.threshold(drop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return -(level + 0.5) / 255     # OpenCV keeps drop > level


def plot_masks(rgb, masks, thresholds):
    fig, axes = plt.subplots(1, len(masks) + 1, figsize=(14, 4))
    axes[0].imshow(rgb)
    axes[0].set_title("Original")
    for ax, (name, mask) in zip(axes[1:], masks.items()):
        ax.imshow(mask, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{name}: T = {thresholds[name]:.2f}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    rgb, values, head = load_map(IMAGE_PATH)
    thresholds = {
        "Fixed": FIXED_LEVEL,
        f"Top {TOP_PERCENT}%": percentile_threshold(values[head]),
        "Otsu": otsu_threshold(values[head]),
    }
    masks = {name: head & (values <= t) for name, t in thresholds.items()}

    for name, t in thresholds.items():
        print(f"{name:8s} T = {t:.2f}, area = {masks[name].sum() / head.sum():.1%}")
    plot_masks(rgb, masks, thresholds)
