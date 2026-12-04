"""Step-by-step pictures of the pipeline in the order INTERPOLATION FIRST, then L/R contrast, for subject 1.

Each hand's 19 ERD% values are interpolated to its own 128 x 128 map first; the L/R contrast is then
taken pixel by pixel between the two maps. The rest (blur, strip, threshold, ...) uses the works/ modules.

Run:  python tests/demo_tests/interpolationfirst_demo/interpolationfirst_demo.py
Pictures go to tests/demo_tests/interpolationfirst_demo/output/, one PNG per step.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import mne
import numpy as np

WORKS = Path(__file__).resolve().parents[3] / "works"
sys.path.insert(0, str(WORKS))

from config import BAND, BLUR, CHANNELS, EPOCH, HEAD_RADIUS, MASK_RADIUS, RUNS, SIZE, STRIP, TOP_PERCENT  # noqa: E402
from evaluate.figures import draw  # noqa: E402
from hotspot_detection.morphology import KERNEL, SIZE as KSIZE, _apply  # noqa: E402
from hotspot_detection.region import largest_region  # noqa: E402
from hotspot_detection.threshold import threshold  # noqa: E402
from image_formation.interpolation import (AXIS, ELECTRODES, GX, GY, HEAD, XY, _CENTRE, _POS,  # noqa: E402
                                           make_map, to_head)
from measurement.centroid import centroid  # noqa: E402
from measurement.distance import STEP, distances  # noqa: E402
from predict_hand.nearest import nearest  # noqa: E402
from preprocessing.central_strip import STRIP_AREA  # noqa: E402
from preprocessing.gaussian_blur import blur  # noqa: E402
from signal_processing.beta_erd import load_values  # noqa: E402
from signal_processing.eeg_input import read_raw  # noqa: E402

SUBJECT = 1
OUT = Path(__file__).resolve().parent / "output"
MARKS = {"C3": "orange", "Cz": "white", "C4": "violet"}
EXTENT = (-1, 1, -1, 1)


def contrast(values, key):
    subject, condition, _ = key
    mean = (values[(subject, condition, "left")] + values[(subject, condition, "right")]) / 2
    return values[key] - mean


# ---------- the new part: interpolate each hand, then contrast the images ----------

def hand_maps(values, subject, condition):
    """One 128 x 128 map per hand, straight from its 19 ERD% values."""
    return {hand: make_map(values[(subject, condition, hand)]) for hand in ("left", "right")}


def contrast_image(maps, hand):
    """Pixel-wise L/R contrast: this hand's map minus the mean map of both hands."""
    return maps[hand] - (maps["left"] + maps["right"]) / 2


def detect(img_map):
    img = blur(img_map)
    region = largest_region(_apply(_apply(threshold(img), cv2.MORPH_CLOSE), cv2.MORPH_OPEN))
    point = centroid(region)
    dist = None if point is None else distances(point)
    return img, region, point, dist


# ---------- drawing helpers ----------

def head(ax, labels=False):
    """Head outline, nose, and electrode dots (C3/Cz/C4 coloured)."""
    ax.add_patch(plt.Circle((0, 0), HEAD_RADIUS, fill=False, color="black", lw=1))
    ax.plot([-0.08, 0, 0.08], [HEAD_RADIUS - 0.01, HEAD_RADIUS + 0.08, HEAD_RADIUS - 0.01], color="black", lw=1)
    for ch, (x, y) in zip(CHANNELS, XY):
        ax.plot(x, y, "o", ms=6 if ch in MARKS else 3, color=MARKS.get(ch, "black"), mec="black")
        if labels or ch in MARKS:
            ax.text(x, y + 0.06, ch, ha="center", fontsize=7)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axis("off")


def show_map(ax, img, title, fig=None, vmax=None, label="% ERD"):
    img = np.where(HEAD, img, np.nan)
    vmax = vmax or np.nanmax(np.abs(img))
    im = ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=EXTENT)
    if fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=label)
    head(ax)
    ax.set_title(title, fontsize=9)


def show_points(ax, vals, title, vmax=None):
    vmax = vmax or np.abs(vals).max()
    ax.scatter(*XY.T, c=vals, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=220, edgecolors="black", zorder=3)
    for (px, py), v in zip(XY, vals):
        ax.text(px, py - 0.12, f"{v:+.0f}", ha="center", fontsize=7)
    head(ax, labels=True)
    ax.set_title(title, fontsize=9)


def show_mask(ax, mask, title, color="gold"):
    ax.imshow(np.where(HEAD, 0.15, np.nan), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=EXTENT)
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = matplotlib.colors.to_rgba(color)
    ax.imshow(rgba, origin="lower", extent=EXTENT)
    strip_lines(ax)
    head(ax)
    ax.set_title(title, fontsize=9)


def strip_lines(ax):
    for y in (ELECTRODES["C3"][1] - STRIP, ELECTRODES["C3"][1] + STRIP):
        ax.axhline(y, color="green", ls="--", lw=1)


def hotspot(ax, region, point):
    ax.contour(AXIS, AXIS, region, levels=[0.5], colors="yellow", linewidths=1.5)
    ax.plot(*point, "*", ms=18, color="lime", mec="black", zorder=5)


def save(fig, name, title):
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("saved", name)


# ---------- choose the clearest map of subject 1 ----------

def pick_case(values):
    """Of subject 1's four maps, take the correct one whose C3/C4 distances differ the most."""
    best = None
    print("subject 1 maps (margin = |dist C3 - dist C4| in electrode steps):")
    for condition in RUNS:
        maps = hand_maps(values, SUBJECT, condition)
        for hand in ("left", "right"):
            dist = detect(contrast_image(maps, hand))[3]
            pred = nearest(dist)
            margin = 0 if dist is None else abs(dist["C3"] - dist["C4"])
            print(f"  {condition:8} {hand:5} -> predicted {pred:5} margin {margin:.2f}")
            if pred == hand and (best is None or margin > best[1]):
                best = ((SUBJECT, condition, hand), margin)
    print(f"clearest: {best[0][1]} {best[0][2]} hand\n")
    return best[0]


# ---------- the steps ----------

def step01_eeg_input(condition, hand):
    raw = read_raw(SUBJECT, RUNS[condition])
    first = next(a for a in raw.annotations if a["description"] == ("T1" if hand == "left" else "T2"))
    t0 = max(0.0, first["onset"] - 4.0)
    start, stop = raw.time_as_index([t0, t0 + 12.0])
    data, times = raw.get_data(start=start, stop=stop, return_times=True)
    data = data * 1e6
    gap = 4 * np.median(np.std(data, axis=1))
    fig, ax = plt.subplots(figsize=(13, 8))
    colors = {"T0": "lightgrey", "T1": "lightblue", "T2": "mistyrose"}
    names = {"T0": "rest (T0)", "T1": "left hand (T1)", "T2": "right hand (T2)"}
    for a in raw.annotations:
        a0, a1 = max(a["onset"], times[0]), min(a["onset"] + a["duration"], times[-1])
        if a1 > a0:
            ax.axvspan(a0, a1, color=colors[a["description"]], alpha=0.6, lw=0)
            ax.text((a0 + a1) / 2, gap * 1.4, names[a["description"]], ha="center", fontsize=10, weight="bold")
    for i, ch in enumerate(CHANNELS):
        ax.plot(times, data[i] - i * gap, lw=0.6, color=MARKS[ch] if ch in ("C3", "C4") else "black")
    ax.set_yticks([-i * gap for i in range(len(CHANNELS))], CHANNELS)
    ax.set_xlabel("time (s)")
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(-len(CHANNELS) * gap, gap * 2)
    save(fig, "step01_eeg_input.png",
         f"Step 1  EEG input: subject {SUBJECT}, {condition} runs {RUNS[condition]}, 19 channels, "
         f"average reference (12 s shown; C3 orange, C4 violet)")


def step02_beta_erd(values, condition):
    """Both hands are needed later, so both get a spectrum and a bar chart."""
    raw = read_raw(SUBJECT, RUNS[condition])
    events, ids = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(raw, events, ids, *EPOCH, baseline=None, preload=True, verbose=False)
    psd = epochs.compute_psd(fmin=4, fmax=40, verbose=False)
    freqs, power, code = psd.freqs, psd.get_data(), epochs.events[:, 2]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), gridspec_kw=dict(width_ratios=[1, 1.5]))
    for row, (hand, t, ch) in enumerate((("left", "T1", "C4"), ("right", "T2", "C3"))):
        i = CHANNELS.index(ch)
        a1, a2 = axes[row]
        a1.semilogy(freqs, power[code == ids["T0"], i].mean(axis=0) * 1e12, color="grey", label="rest (T0)")
        a1.semilogy(freqs, power[code == ids[t], i].mean(axis=0) * 1e12, color="tab:blue", label=f"{hand} hand ({t})")
        a1.axvspan(*BAND, color="gold", alpha=0.3, label=f"beta {BAND[0]}-{BAND[1]} Hz")
        a1.set_xlabel("frequency (Hz)")
        a1.set_ylabel("power (µV²/Hz)")
        a1.set_title(f"{hand} hand: spectrum at {ch} (opposite side), {EPOCH[0]}-{EPOCH[1]} s after cue", fontsize=9)
        a1.legend(fontsize=8)
        erd = values[(SUBJECT, condition, hand)]
        bars = a2.bar(CHANNELS, erd, color=["tab:blue" if v < 0 else "tab:red" for v in erd])
        for b, name in zip(bars, CHANNELS):
            if name in MARKS:
                b.set_edgecolor(MARKS[name])
                b.set_linewidth(3)
        a2.axhline(0, color="black", lw=0.8)
        a2.set_ylabel("ERD %")
        a2.set_title(f"{hand} hand: beta ERD% = (task − rest) / rest × 100 of all 19 channels", fontsize=9)
        a2.tick_params(axis="x", labelsize=8)
    save(fig, "step02_beta_erd.png", f"Step 2  Beta ERD% for BOTH hands ({condition}); negative = beta drops")


def step03_electrode_positions():
    """3D cap positions -> 2D points on the flat head that the maps are drawn on."""
    xyz = np.array([_POS[ch] for ch in CHANNELS]) - _CENTRE
    unit = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    angle_top = np.degrees(np.arccos(unit[:, 2]))
    fig = plt.figure(figsize=(16, 5.5))
    a1 = fig.add_subplot(1, 3, 1, projection="3d")
    a1.scatter(*xyz.T * 100, c=[MARKS.get(c, "grey") for c in CHANNELS], s=50, edgecolors="black")
    for (x, y, z), ch in zip(xyz * 100, CHANNELS):
        a1.text(x, y, z + 0.6, ch, fontsize=7)
    a1.set_xlabel("x (cm)")
    a1.set_ylabel("y (cm)")
    a1.set_zlabel("z (cm)")
    a1.set_title("19 electrodes on the 3D cap (colin27), centred\non the Fpz-T7-Oz-T8 ring", fontsize=9)

    a2 = fig.add_subplot(1, 3, 2)
    a2.barh(CHANNELS[::-1], angle_top[::-1], color=[MARKS.get(c, "lightgrey") for c in CHANNELS[::-1]],
            edgecolor="black")
    a2.axvline(90, color="red", ls="--", lw=1, label="90° = Fpz-T7-Oz-T8 ring")
    a2.set_xlabel("angle from the top of the head (°)")
    a2.legend(fontsize=8, loc="lower right")
    a2.set_title("Angle from the vertex → radius on the flat head\nr = angle / 90° × 0.72", fontsize=9)
    a2.tick_params(axis="y", labelsize=8)

    a3 = fig.add_subplot(1, 3, 3)
    for r, style, text in ((0.72, ":", "0.72 ring (90°)"), (MASK_RADIUS, "-", f"{MASK_RADIUS} map edge")):
        a3.add_patch(plt.Circle((0, 0), r, fill=False, ls=style, color="grey" if style == ":" else "black"))
        a3.text(0, -r - 0.07, text, ha="center", fontsize=7, color="grey")
    head(a3, labels=True)
    a3.set_title("Flat head seen from above (nose up)", fontsize=9)
    save(fig, "step03_electrode_positions.png", "Step 3  Electrode positions: 3D cap → 2D head (azimuthal projection)")


def step04_interpolation(values, condition):
    """The core of this demo: 19 points -> 128 x 128 map, done separately for each hand."""
    maps = hand_maps(values, SUBJECT, condition)
    vmax = max(np.abs(values[(SUBJECT, condition, h)]).max() for h in maps)
    fig = plt.figure(figsize=(18, 10))
    for row, hand in enumerate(("left", "right")):
        erd = values[(SUBJECT, condition, hand)]
        show_points(fig.add_subplot(2, 3, 3 * row + 1), erd, f"{hand} hand: 19 ERD% values (input)", vmax)
        ax = fig.add_subplot(2, 3, 3 * row + 2)
        show_map(ax, maps[hand], f"{hand} hand: thin-plate spline → {SIZE} × {SIZE} map", fig, vmax)
        ax.contour(AXIS, AXIS, np.where(HEAD, maps[hand], np.nan), levels=8, colors="black", linewidths=0.4)
        ax3 = fig.add_subplot(2, 3, 3 * row + 3, projection="3d")
        surf = np.where(HEAD, maps[hand], np.nan)
        ax3.plot_surface(GX, GY, surf, cmap="RdBu_r", vmin=-vmax, vmax=vmax, linewidth=0, antialiased=True)
        ax3.scatter(*XY.T, erd, color="black", s=12, depthshade=False)
        ax3.set_zlim(-vmax, vmax)
        ax3.view_init(elev=30, azim=-60)
        ax3.set_title(f"{hand} hand: same map as a surface\n(passes exactly through the 19 black points)",
                      fontsize=9)
        ax3.set_zlabel("% ERD")
    save(fig, "step04_interpolation.png",
         f"Step 4  Interpolation FIRST: each hand's 19 values → its own {SIZE} × {SIZE} scalp map "
         f"(same colour scale, ±{vmax:.0f}%)")
    return maps


def step05_lr_contrast(values, maps, key):
    """Contrast between images: this hand's map minus the mean map; check against contrast-first."""
    _, condition, hand = key
    mean_map = (maps["left"] + maps["right"]) / 2
    con_map = contrast_image(maps, hand)
    first = make_map(contrast(values, key))
    diff = np.abs(con_map - first)[HEAD].max()
    vmax = max(np.abs(np.where(HEAD, m, 0)).max() for m in maps.values())
    fig, axes = plt.subplots(1, 4, figsize=(21, 5.4))
    show_map(axes[0], maps[hand], f"{hand} hand map", fig, vmax)
    show_map(axes[1], mean_map, "mean map of both hands\n(drop common to any movement)", fig, vmax)
    show_map(axes[2], con_map, f"contrast = {hand} map − mean map\n(what is specific to the {hand} hand)", fig)
    show_map(axes[3], first, f"check: contrast first, then interpolate\nmax difference = {diff:.1e} (same map)", fig)
    for ax, sym in zip(axes[:2], ("−", "=")):
        ax.text(1.32, 0.5, sym, transform=ax.transAxes, fontsize=26, ha="center", va="center", weight="bold")
    save(fig, "step05_lr_contrast.png",
         f"Step 5  L/R contrast on the IMAGES, pixel by pixel ({condition}, {hand} hand)")
    return con_map


def step06_gaussian_blur(con_map):
    img = blur(con_map)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    show_map(axes[0], con_map, f"Contrast map (head mean = {con_map[HEAD].mean():+.2f})", fig)
    show_map(axes[1], con_map - con_map[HEAD].mean(), "Minus the head mean (head mean = 0)", fig)
    show_map(axes[2], img, f"Gaussian blur {BLUR} × {BLUR}, outside the head removed", fig)
    save(fig, "step06_gaussian_blur.png", "Step 6  Preprocessing: minus head mean, then Gaussian blur")
    return img


def step07_central_strip(img):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    show_map(a1, img, "Blurred map with the strip lines", fig)
    strip_lines(a1)
    show_map(a2, np.where(STRIP_AREA, img, np.nan), f"Only the strip is kept: C3 row ± {STRIP}", fig)
    strip_lines(a2)
    save(fig, "step07_central_strip.png", "Step 7  Central strip: search only the band through C3–Cz–C4 (motor cortex)")


def step08_threshold(img):
    strip_vals = img[STRIP_AREA]
    level = np.nanpercentile(strip_vals, TOP_PERCENT)
    mask = threshold(img)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    a1.hist(strip_vals, bins=50, color="lightgrey", edgecolor="grey")
    a1.hist(strip_vals[strip_vals <= level], bins=10, color="gold", edgecolor="black")
    a1.axvline(level, color="red", lw=2, label=f"{TOP_PERCENT}th percentile = {level:.2f}")
    a1.set_xlabel("blurred contrast value in the strip")
    a1.set_ylabel("pixels")
    a1.legend(fontsize=8)
    a1.set_title(f"Pixels of the strip: the lowest {TOP_PERCENT}% are kept", fontsize=9)
    show_mask(a2, mask, f"Threshold mask: {mask.sum()} pixels ≤ {level:.2f}")
    save(fig, "step08_threshold.png", f"Step 8  Threshold: lowest {TOP_PERCENT}% of the strip")
    return mask


def step09_morphology(mask):
    closed = _apply(mask, cv2.MORPH_CLOSE)
    opened = _apply(closed, cv2.MORPH_OPEN)
    fig, axes = plt.subplots(1, 4, figsize=(19, 5), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.45]))
    show_mask(axes[0], mask, f"Threshold mask ({mask.sum()} px)")
    show_mask(axes[1], closed, f"After closing: small gaps filled ({closed.sum()} px)")
    show_mask(axes[2], opened, f"After opening: thin bits removed ({opened.sum()} px)")
    axes[3].imshow(KERNEL, cmap="Greys", vmin=0, vmax=1)
    axes[3].set_title(f"Kernel: ellipse {KSIZE} × {KSIZE}", fontsize=9)
    axes[3].set_xticks([])
    axes[3].set_yticks([])
    save(fig, "step09_morphology.png", "Step 9  Morphology: close, then open")
    return opened


def step10_region(clean):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean.astype(np.uint8), connectivity=8)
    region = largest_region(clean)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    a1.imshow(np.where(HEAD, 0.15, np.nan), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=EXTENT)
    a1.imshow(np.where(labels > 0, labels, np.nan), cmap="tab10", vmin=0.5, vmax=10.5, origin="lower", extent=EXTENT)
    for i in range(1, count):
        cx = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2
        cy = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2
        a1.text(*(to_head([cx, cy]) + [0, 0.12]), f"#{i}: {stats[i, cv2.CC_STAT_AREA]} px",
                ha="center", fontsize=8, weight="bold")
    strip_lines(a1)
    head(a1)
    a1.set_title(f"{count - 1} connected piece(s), 8-connectivity", fontsize=9)
    show_mask(a2, region, f"Largest piece kept ({region.sum()} px)")
    save(fig, "step10_region.png", "Step 10  Region: keep the largest connected piece = the hotspot")
    return region


def step11_centroid(region, img):
    m = cv2.moments(region.astype(np.uint8), binaryImage=True)
    point = centroid(region)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    show_mask(a1, region, "Centroid from image moments")
    a1.plot(*point, "*", ms=18, color="lime", mec="black")
    a1.text(-0.95, -0.95, f"m00 = {m['m00']:.0f} (area)\nm10 = {m['m10']:.0f}\nm01 = {m['m01']:.0f}\n"
            f"x = m10/m00 = {m['m10'] / m['m00']:.1f} px\ny = m01/m00 = {m['m01'] / m['m00']:.1f} px",
            fontsize=8, family="monospace", va="bottom")
    show_map(a2, img, f"Centroid on the blurred map: ({point[0]:+.3f}, {point[1]:+.3f}) head units", fig)
    hotspot(a2, region, point)
    save(fig, "step11_centroid.png", "Step 11  Centroid: the centre of the hotspot")
    return point


def step12_distance(point, img, region):
    dist = distances(point)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    show_map(ax, img, "", fig)
    hotspot(ax, region, point)
    for name in ("C3", "C4"):
        xy = ELECTRODES[name]
        ax.plot([point[0], xy[0]], [point[1], xy[1]], color=MARKS[name], lw=2.5)
        mid = (point + xy) / 2
        ax.text(mid[0], mid[1] - 0.14, f"{dist[name]:.2f}", ha="center", fontsize=11, weight="bold",
                bbox=dict(facecolor=MARKS[name], alpha=0.8, edgecolor="none"))
    ax.set_title(f"Distance in electrode steps (1 step = C3→Cz = {STEP:.3f} head units)\n"
                 f"to C3 = {dist['C3']:.2f}, to Cz = {dist['Cz']:.2f}, to C4 = {dist['C4']:.2f}", fontsize=9)
    save(fig, "step12_distance.png", "Step 12  Distance from the centroid to C3 and C4")
    return dist


def step13_predict(dist, key, img, region, point):
    pred = nearest(dist)
    nearer = "C3" if dist["C3"] < dist["C4"] else "C4"
    ok = pred == key[2]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    show_map(a1, img, f"Hotspot is nearer {nearer}", fig)
    hotspot(a1, region, point)
    a1.add_patch(plt.Circle(ELECTRODES[nearer], 0.12, fill=False, color=MARKS[nearer], lw=3))
    a2.axis("off")
    a2.text(0.02, 0.95,
            "Rule (motor cortex is crossed):\n"
            "  nearer C3 (left side)  → right hand\n"
            "  nearer C4 (right side) → left hand\n\n"
            f"dist to C3 = {dist['C3']:.2f}\ndist to C4 = {dist['C4']:.2f}\nnearer: {nearer}\n\n"
            f"predicted hand: {pred}\ntrue hand:      {key[2]}\n→ {'CORRECT' if ok else 'WRONG'}",
            va="top", fontsize=12, family="monospace", color="darkgreen" if ok else "red")
    save(fig, "step13_predict_hand.png", "Step 13  Predict hand: nearer C3 = right, nearer C4 = left")


def step14_evaluate(values, key):
    rows = []
    for condition in RUNS:
        maps = hand_maps(values, SUBJECT, condition)
        for hand in ("left", "right"):
            img, region, point, dist = detect(contrast_image(maps, hand))
            rows.append(dict(subject=SUBJECT, condition=condition, hand=hand, img=img, region=region,
                             point=point, dist=dist, pred=nearest(dist)))
    ok = sum(r["pred"] == r["hand"] for r in rows)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, r in zip(axes, rows):
        mark = "  ← shown in steps 1-13" if (r["condition"], r["hand"]) == key[1:] else ""
        draw(ax, r, f"{r['condition']}, true {r['hand']} hand{mark}", colorbar=True)
        strip_lines(ax)
    save(fig, "step14_evaluate.png",
         f"Step 14  Evaluate: subject {SUBJECT}, all four maps, {ok}/{len(rows)} correct "
         f"(yellow = hotspot, star = centroid)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = load_values()
    key = pick_case(values)
    _, condition, hand = key
    step01_eeg_input(condition, hand)
    step02_beta_erd(values, condition)
    step03_electrode_positions()
    maps = step04_interpolation(values, condition)
    con_map = step05_lr_contrast(values, maps, key)
    img = step06_gaussian_blur(con_map)
    step07_central_strip(img)
    mask = step08_threshold(img)
    clean = step09_morphology(mask)
    region = step10_region(clean)
    point = step11_centroid(region, img)
    dist = step12_distance(point, img, region)
    step13_predict(dist, key, img, region, point)
    step14_evaluate(values, key)
    print(f"\nPictures in {OUT}")


if __name__ == "__main__":
    main()
