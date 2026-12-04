"""Person A, step A1 - turn 19 electrode values into a clean head image (one person, one condition, one hand).

values.csv -> 2D electrode positions -> interpolate onto a 128 x 128 grid -> mask outside the head
-> Gaussian blur -> scale to -1...1 -> (optional) Laplacian sharpening -> show every stage.
Negative = beta dropped, so the hotspot is the most negative (blue) area.
"""
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator, griddata

os.chdir(Path(__file__).resolve().parent)       # work in this script's folder

SUBJECT, CONDITION, HAND = 1, "imagery", "left"   # which map to make
SIZE = 128                                      # image is SIZE x SIZE pixels
INTERPOLATION = "spline"                        # "linear", "cubic" or "spline"
BLUR = 7                                        # Gaussian kernel size in pixels (3, 7, ...)
SHARPEN = 0.3                                   # Laplacian strength, 0 = off, 1 = strong

# 1. the 19 values of this map
values = pd.read_csv("values.csv")
one = values[(values.subject == SUBJECT) & (values.condition == CONDITION) & (values.hand == HAND)]
channels, erd = list(one.channel), one.erd_percent.to_numpy()

# 2. electrode positions on a flat head: project the 3D cap positions from above (nose = up)
pos3d = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
xyz = np.array([pos3d[ch] for ch in channels]) - np.mean([pos3d[c] for c in ["Fpz", "T7", "Oz", "T8"]], axis=0)  # head centre
xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)        # points on a unit sphere
angle_from_top = np.arccos(xyz[:, 2])                         # 0 at the top of the head (Cz)
direction = np.arctan2(xyz[:, 1], xyz[:, 0])
xy = np.c_[np.cos(direction), np.sin(direction)] * angle_from_top[:, None] / (np.pi / 2) * 0.72   # Fpz-T7-Oz-T8 ring = 0.72, Nasion-Inion = 0.9

# 3. interpolate: estimate the value at every pixel from the 19 electrodes
grid_x, grid_y = np.meshgrid(np.linspace(-1, 1, SIZE), np.linspace(-1, 1, SIZE))
if INTERPOLATION == "spline":       # smooth thin-plate spline: also fills the rim smoothly
    image = RBFInterpolator(xy, erd, kernel="thin_plate_spline")(np.c_[grid_x.ravel(), grid_y.ravel()]).reshape(SIZE, SIZE)
else:                               # linear/cubic only work between electrodes -> fill the rim with the nearest value
    image = griddata(xy, erd, (grid_x, grid_y), method=INTERPOLATION)
    image = np.where(np.isnan(image), griddata(xy, erd, (grid_x, grid_y), method="nearest"), image)
head = grid_x ** 2 + grid_y ** 2 <= 1                          # mask: inside the head circle
raw_image = np.where(head, image, np.nan)

# 4. Gaussian blur (on the whole square, so the head edge is not pulled towards 0; mask comes at the end)
blurred = cv2.GaussianBlur(image.astype(np.float32), (BLUR, BLUR), 0)

# 5. scale to -1...1 so people can be compared (keep the sign: -1 = strongest drop)
scaled = blurred / np.abs(blurred[head]).max()

# 6. Laplacian sharpening: subtract the second derivative (large 15-px kernel = hotspot-sized),
#    scaled so SHARPEN = 1 means "as strong as the image itself"
laplacian = cv2.Laplacian(scaled, cv2.CV_32F, ksize=15)
sharpened = scaled - SHARPEN * laplacian / np.abs(laplacian[head]).max()
final = np.where(head, np.clip(sharpened, -1, 1), np.nan)

np.save(f"map_S{SUBJECT:03d}_{CONDITION}_{HAND}.npy", final)   # hand-over to person B

# 7. show every stage (blue = beta drop)
stages = [("1. interpolated", raw_image, np.nanmax(np.abs(raw_image))),
          (f"2. Gaussian blur {BLUR}x{BLUR}", np.where(head, blurred, np.nan), np.abs(blurred[head]).max()),
          ("3. scaled to -1...1", np.where(head, scaled, np.nan), 1),
          (f"4. Laplacian sharpened ({SHARPEN})", final, 1)]
fig, axs = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, (title, img, lim) in zip(axs, stages):
    shown = ax.imshow(img, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", extent=(-1, 1, -1, 1))
    ax.plot(xy[:, 0], xy[:, 1], "k.", ms=4)                    # electrodes
    c3 = xy[channels.index("C3")]
    ax.plot(*c3, "k+", ms=12, mew=2); ax.text(c3[0], c3[1] + 0.08, "C3", ha="center")
    ax.set_title(title); ax.axis("off")
    fig.colorbar(shown, ax=ax, shrink=0.7)
fig.suptitle(f"Subject {SUBJECT}, {CONDITION} {HAND} hand (blue = beta drop, nose = up, left = left)")
plt.tight_layout()
plt.savefig(f"stepA1_S{SUBJECT:03d}_{CONDITION}_{HAND}.png")
plt.show()