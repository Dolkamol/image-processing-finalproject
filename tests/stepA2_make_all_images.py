import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator, griddata

os.chdir(Path(__file__).resolve().parent)  #work in tests folder

SIZE = 128     #image size in pixel
BLUR = 7       #GAussian kernel size
SHARPEN = 0.3      #LAPlacian strength (0 = OFF)
MASK_RADIUS = 0.8    #1.0 = full-head circle, 0.9 = only where elctrode are
SUBTRACT_MEAN = True      #True = show drop relative to head average
INTERPOLATION = "spline"    # linear, cubic, or spline

grid_x, grid_y = np.meshgrid(np.linspace(-1, 1, SIZE), np.linspace(-1, 1, SIZE))    #pixrl ccoordinate
head = grid_x ** 2 + grid_y ** 2 <= MASK_RADIUS ** 2        #TRUE inside head circle
positions = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]      #3D cap position
# centre of the Fpz-T7-Oz-T8 ring: the montage origin is not the head centre
_CENTRE = np.mean([positions[c] for c in ["Fpz", "T7", "Oz", "T8"]], axis=0)

def flatten(channels):
    """3D cap positions -> 2D points"""
    xyz = np.array([positions[ch] for ch in channels]) - _CENTRE
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    r = np.arccos(xyz[:, 2]) / (np.pi / 2) * 0.72   # ring 10% in from the 0.9 Nasion-Inion circle
    angle = np.arctan2(xyz[:, 1], xyz[:, 0])
    return np.c_[np.cos(angle), np.sin(angle)] * r[:, None]

def make_image(channels, erd):
    xy = flatten(channels)

    # 2. Interpolate: fill every pixel from 19 electrodes
    pixels = np.c_[grid_x.ravel(), grid_y.ravel()]
    if INTERPOLATION == "spline":
        image = RBFInterpolator(xy, erd, kernel="thin_plate_spline")(pixels).reshape(SIZE, SIZE)
    else:
        image = griddata(xy, erd, (grid_x, grid_y), method=INTERPOLATION)    #empty (NaN) outside electrodes
        nearest = griddata(xy, erd, (grid_x, grid_y), method="nearest")
        image = np.where(np.isnan(image), nearest, image)
    if SUBTRACT_MEAN:
        image = image - np.mean(image[head])   #remove the whole head drop

    #3. Gaussian Blur
    image = cv2.GaussianBlur(image.astype(np.float32), (BLUR, BLUR), 0)

    #4. scale to -1 to 1
    image = image / np.abs(image[head]).max()

    #5. Laplacian sharpening
    laplacian = cv2.Laplacian(image, cv2.CV_32F, ksize=15)
    image = image - SHARPEN * laplacian / np.abs(laplacian[head]).max()

    #6. mask outside the head
    return np.where(head, np.clip(image, -1, 1), np.nan)

def target_contrast(image, hand):
    """How much bluer the area around the target electrode is than the rest of the head (more negative = clearer)."""
    target = flatten(["C4" if hand == "left" else "C3"])[0]                 # left hand -> C4, right hand -> C3
    near = (grid_x - target[0]) ** 2 + (grid_y - target[1]) ** 2 <= 0.2 ** 2 # small disk around the target
    return np.nanmean(image[near & head]) - np.nanmean(image[~near & head])

values = pd.read_csv("values.csv")
maps = {}                                                            # name -> image
for (subject, condition, hand), one in values.groupby(["subject", "condition", "hand"]):
    name = f"S{subject:03d}_{condition}_{hand}"                      # e.g. S001_real_right
    maps[name] = make_image(list(one.channel), one.erd_percent.to_numpy())

np.savez("maps.npz", **maps)                                         # one file with all maps, for person B
print(f"Saved {len(maps)} maps:", list(maps))

c3, c4 = flatten(["C3", "C4"])     #where c3 and c4 sits on the image
order = ["real_left", "real_right", "imagery_left", "imagery_right"]
subjects = sorted({name[:4] for name in maps})

fig, axs = plt.subplots(len(subjects), 4, figsize=(12, 3 * len(subjects)), squeeze=False)
for row, s in enumerate(subjects):
    for col, cond in enumerate(order):
        ax = axs[row, col]
        ax.imshow(maps[f"{s}_{cond}"], cmap="RdBu_r", vmin=-1, vmax=1, origin="lower", extent=(-1, 1, -1, 1))
        ax.plot(*c3, "k+", ms=10, mew=2)                           # + = C3 (left motor cortex)
        ax.plot(*c4, "kx", ms=8, mew=2)                            # x = C4 (right motor cortex)
        ax.set_title(f"{s} {cond.replace('_', ' ')}", fontsize=9)
        ax.axis("off")
fig.suptitle("Blue = beta drop. Right hand should be blue at C3 (+), left hand at C4 (x)")
plt.tight_layout()
plt.savefig("stepA2_overview.png")
#plt.show()

scores = {"real": [], "imagery": []}
for name, image in maps.items():
    subject, condition, hand = name.split("_")                              # 'S001_real_right' -> 3 parts
    scores[condition].append(target_contrast(image, hand))
for condition, s in scores.items():
    print(f"{condition:8s} mean target contrast {np.mean(s):.2f}   (more negative = clearer hotspot at the target)")

# 5. comparison figure for the slides: one map, one setting changed at a time
one = values[(values.subject == 1) & (values.condition == "real") & (values.hand == "right")]
tests = [("final",            "spline", 7,  0.3, True),
         ("linear",           "linear", 7,  0.3, True),
         ("cubic",            "cubic",  7,  0.3, True),
         ("blur 15",          "spline", 15, 0.3, True),
         ("no sharpen",       "spline", 7,  0,   True),
         ("sharpen 0.6",      "spline", 7,  0.6, True),
         ("no subtract mean", "spline", 7,  0.3, False)]
fig, axs = plt.subplots(1, len(tests), figsize=(3 * len(tests), 3.5))
for ax, (title, INTERPOLATION, BLUR, SHARPEN, SUBTRACT_MEAN) in zip(axs, tests):
    image = make_image(list(one.channel), one.erd_percent.to_numpy())
    ax.imshow(image, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower", extent=(-1, 1, -1, 1))
    ax.plot(*c3, "k+", ms=10, mew=2)
    ax.set_title(f"{title}\nscore {target_contrast(image, 'right'):.2f}", fontsize=10)
    ax.axis("off")
fig.suptitle("S001 real right hand: effect of each setting (blue = beta drop, + = C3)")
plt.tight_layout(rect=(0, 0, 1, 0.88))   # leave room at the top for the big title
plt.savefig("stepA2_compare_settings.png", dpi=150)
plt.show()