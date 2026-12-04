"""final image making: values.csv -> one head image per person x condition x hand.

Saves maps.npz (the numbers) and one PNG per map in tests/pic (read by system_demo01.py).
The settings were chosen with tests/stepA2_make_all_images.py (see README)."""
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

os.chdir(Path(__file__).resolve().parent)                           # work in this script's folder
PIC_DIR = Path(__file__).resolve().parents[2] / "pic"     # tests/pic, where system_demo01.py looks
PIC_DIR.mkdir(exist_ok=True)

SIZE = 128          # image size in pixels
BLUR = 7            # Gaussian kernel size
SHARPEN = 0.3       # Laplacian strength
MASK_RADIUS = 0.9   # only the area the electrodes cover

grid_x, grid_y = np.meshgrid(np.linspace(-1, 1, SIZE), np.linspace(-1, 1, SIZE))
head = grid_x ** 2 + grid_y ** 2 <= MASK_RADIUS ** 2
positions = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]


def flatten(channels):
    """3D cap positions -> 2D points (head seen from above, nose up)."""
    xyz = np.array([positions[ch] for ch in channels])
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    r = np.arccos(xyz[:, 2]) / (np.pi / 2) * 0.9
    angle = np.arctan2(xyz[:, 1], xyz[:, 0])
    return np.c_[np.cos(angle), np.sin(angle)] * r[:, None]


def make_image(channels, erd):
    """19 electrode values -> 128 x 128 head image (-1 = strongest drop, NaN outside the head)."""
    xy = flatten(channels)
    pixels = np.c_[grid_x.ravel(), grid_y.ravel()]
    image = RBFInterpolator(xy, erd, kernel="thin_plate_spline")(pixels).reshape(SIZE, SIZE)  # 1. interpolate
    image = image - np.mean(image[head])                                    # 2. remove the whole-head drop
    image = cv2.GaussianBlur(image.astype(np.float32), (BLUR, BLUR), 0)      # 3. blur
    image = image / np.abs(image[head]).max()                                # 4. scale to -1...1
    laplacian = cv2.Laplacian(image, cv2.CV_32F, ksize=15)                   # 5. sharpen
    image = image - SHARPEN * laplacian / np.abs(laplacian[head]).max()
    return np.where(head, np.clip(image, -1, 1), np.nan)                     # 6. mask outside the head


values = pd.read_csv("values_demo01.csv")
c3, cz, c4 = flatten(["C3", "Cz", "C4"])
maps = {}
for (subject, condition, hand), one in values.groupby(["subject", "condition", "hand"]):
    name = f"S{subject:03d}_{condition}_{hand}"                              # e.g. S001_real_right
    maps[name] = make_image(list(one.channel), one.erd_percent.to_numpy())

    fig, ax = plt.subplots(figsize=(4, 4.3))
    shown = ax.imshow(maps[name], cmap="RdBu_r", vmin=-1, vmax=1, origin="lower", extent=(-1, 1, -1, 1))
    ax.plot(*c3, "k+", ms=12, mew=2)      # C3 = cross (the biggest mark)
    ax.plot(*cz, "k.", ms=6)              # Cz and C4 = small dots in the same row
    ax.plot(*c4, "k.", ms=6)
    ax.set_title(name)
    ax.axis("off")
    fig.colorbar(shown, ax=ax, shrink=0.7, label="blue = beta drop")
    fig.savefig(PIC_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)                        # close it, so 40 windows don't open

np.savez("maps.npz", **maps)
print(f"Saved {len(maps)} maps to maps.npz and {len(maps)} pictures to {PIC_DIR}")