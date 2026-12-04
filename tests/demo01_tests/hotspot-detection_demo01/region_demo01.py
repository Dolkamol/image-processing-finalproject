import cv2
import matplotlib.pyplot as plt
import numpy as np

from morphology_demo01 import morphology
from threshold_demo01 import DATA_DIR, MAPS, load_map, threshold


def largest_region(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]     # row 0 is the background
    if areas.size == 0:
        return np.zeros(mask.shape, bool), []
    region = labels == 1 + areas.argmax()
    return region, sorted(areas.tolist(), reverse=True)


if __name__ == "__main__":
    columns = ["Map", "Close-open", "Largest region"]
    fig, axes = plt.subplots(len(MAPS), len(columns), figsize=(8, 9))
    for row, name in zip(axes, MAPS):
        rgb, values, head = load_map(DATA_DIR / f"{name}.png")
        _, mask = threshold(values, head)
        cleaned = morphology(mask, head)
        region, sizes = largest_region(cleaned)
        print(f"{name:10s} area = {region.sum() / head.sum():5.1%}, kept = {sizes[:1]}, removed = {sizes[1:]}")

        for ax, picture, title in zip(row, [rgb, cleaned, region], columns):
            ax.imshow(picture, cmap="gray", vmin=0, vmax=1)     # cmap is ignored for the RGB map
            ax.set_title(f"{name}\n{title}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    plt.show()
