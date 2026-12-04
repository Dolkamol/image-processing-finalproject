"""Interpolation-first pipeline, one PNG per picture (no multi-panel figures).

Same steps as interpolationfirst_demo, but every panel is saved as its own image, in the style of the
step pictures (nose up, only C3 / Cz / C4 marked, colour bar "% ERD").
Case: subject 25, real, left hand. A correctly predicted map that keeps 2 pieces after morphology
(238 px on C4, 91 px between Cz and C4; mean about -2.5 and -2.8 % ERD, with strong red at C3),
so step 10 shows the "largest connected region" choice.

Mask colours: yellow = selected pixels / hotspot (same yellow as the final hotspot outline),
red line = after closing, grey = piece that is discarded, green = central strip, lime star = centroid.

Run:  python tests/demo_tests/interpolationfirst_steps/interpolationfirst_steps.py
Pictures go to tests/demo_tests/interpolationfirst_steps/output/.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

WORKS = Path(__file__).resolve().parents[3] / "works"
sys.path.insert(0, str(WORKS))

from config import BAND, BLUR, CHANNELS, EPOCH, HEAD_RADIUS, MASK_RADIUS, RUNS, SIZE, STRIP, TOP_PERCENT  # noqa: E402
from evaluate.figures import draw  # noqa: E402
from hotspot_detection.morphology import KERNEL, SIZE as KSIZE, _apply, close_open  # noqa: E402
from hotspot_detection.region import largest_region  # noqa: E402
from hotspot_detection.threshold import threshold  # noqa: E402
from image_formation.interpolation import (AXIS, ELECTRODES, GX, GY, HEAD, XY, _CENTRE, _POS,  # noqa: E402
                                           make_map)
from image_formation.lr_contrast import contrast  # noqa: E402
from measurement.centroid import centroid  # noqa: E402
from measurement.distance import STEP, distances  # noqa: E402
from predict_hand.nearest import nearest  # noqa: E402
from preprocessing.central_strip import STRIP_AREA  # noqa: E402
from preprocessing.gaussian_blur import blur  # noqa: E402
from signal_processing.beta_erd import load_values  # noqa: E402
from signal_processing.eeg_input import read_raw  # noqa: E402

KEY = (25, "real", "left")
SUBJECT, CONDITION, HAND = KEY
OUT = Path(__file__).resolve().parent / "output"
MARKS = {"C3": "orange", "Cz": "white", "C4": "violet"}
EXTENT = (-1, 1, -1, 1)
MAP_SIZE = (8, 7)
YELLOW, RED, GREY, GREEN = "gold", "red", "dimgrey", "limegreen"


# ---------- pipeline (interpolate each hand, then contrast the images) ----------

def hand_maps(values, subject, condition):
    return {hand: make_map(values[(subject, condition, hand)]) for hand in ("left", "right")}


def detect(img_map):
    img = blur(img_map)
    region = largest_region(close_open(threshold(img)))
    point = centroid(region)
    dist = None if point is None else distances(point)
    return img, region, point, dist


# ---------- drawing helpers ----------

def head(ax, all_labels=False):
    """Head outline, nose, C3/Cz/C4 dots (all 19 electrodes when all_labels)."""
    ax.add_patch(plt.Circle((0, 0), HEAD_RADIUS, fill=False, color="black", lw=1.5, zorder=4))
    ax.plot([-0.08, 0, 0.08], [HEAD_RADIUS - 0.005, HEAD_RADIUS + 0.09, HEAD_RADIUS - 0.005],
            color="black", lw=1.5, zorder=4)
    for ch, (x, y) in zip(CHANNELS, XY):
        if ch in MARKS:
            ax.plot(x, y, "o", ms=10, color=MARKS[ch], mec="black", zorder=6)
            ax.text(x, y - 0.075, ch, ha="center", va="top", fontsize=10, weight="bold", zorder=6)
        elif all_labels:
            ax.plot(x, y, "o", ms=5, color="black", zorder=6)
            ax.text(x, y - 0.06, ch, ha="center", va="top", fontsize=8, zorder=6)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")


def show_map(ax, img, fig, vmax=None, label="% ERD"):
    img = np.where(HEAD, img, np.nan)
    vmax = vmax or np.nanmax(np.abs(img))
    im = ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=EXTENT)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)
    head(ax)


def fill(ax, mask, color, alpha=0.75):
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = matplotlib.colors.to_rgba(color, alpha)
    ax.imshow(rgba, origin="lower", extent=EXTENT, zorder=3)


def outline(ax, mask, color, lw=2.5, ls="-"):
    if mask.any():
        ax.contour(AXIS, AXIS, mask.astype(float), levels=[0.5], colors=color, linewidths=lw,
                   linestyles=ls, zorder=5)


def strip_lines(ax):
    for y in (ELECTRODES["C3"][1] - STRIP, ELECTRODES["C3"][1] + STRIP):
        ax.axhline(y, color="green", ls="--", lw=1.5, zorder=5)


def legend(ax, items):
    ax.legend(handles=items, loc="lower left", fontsize=8, framealpha=0.9, bbox_to_anchor=(-0.02, -0.04))


def patch(color, text, alpha=0.75):
    return Patch(facecolor=matplotlib.colors.to_rgba(color, alpha), edgecolor="black", label=text)


def line(color, text, ls="-"):
    return Line2D([], [], color=color, lw=2.5, ls=ls, label=text)


def new(size=MAP_SIZE, **kw):
    return plt.subplots(figsize=size, **kw)


def save(fig, name, title):
    fig.axes[0].set_title(title, fontsize=13, pad=14)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("saved", name)


def map_pic(img, name, title, vmax=None, strip=False):
    fig, ax = new()
    show_map(ax, img, fig, vmax)
    if strip:
        strip_lines(ax)
    save(fig, name, title)


# ---------- steps ----------

def step01_eeg_input():
    raw = read_raw(SUBJECT, RUNS[CONDITION])
    first = next(a for a in raw.annotations if a["description"] == ("T1" if HAND == "left" else "T2"))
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
         f"Step 1 - EEG input: subject {SUBJECT}, {CONDITION} runs {RUNS[CONDITION]}, 19 channels "
         f"(12 s shown; C3 orange, C4 violet)")


def step02_beta_erd(values):
    raw = read_raw(SUBJECT, RUNS[CONDITION])
    events, ids = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(raw, events, ids, *EPOCH, baseline=None, preload=True, verbose=False)
    psd = epochs.compute_psd(fmin=4, fmax=40, verbose=False)
    freqs, power, code = psd.freqs, psd.get_data(), epochs.events[:, 2]
    for letters, (hand, t, ch) in zip(("ab", "cd"), (("left", "T1", "C4"), ("right", "T2", "C3"))):
        i = CHANNELS.index(ch)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.semilogy(freqs, power[code == ids["T0"], i].mean(axis=0) * 1e12, color="grey", label="rest (T0)")
        ax.semilogy(freqs, power[code == ids[t], i].mean(axis=0) * 1e12, color="tab:blue", label=f"{hand} hand ({t})")
        ax.axvspan(*BAND, color="gold", alpha=0.3, label=f"beta {BAND[0]}-{BAND[1]} Hz")
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("power (µV²/Hz)")
        ax.legend(fontsize=9)
        save(fig, f"step02{letters[0]}_{hand}_spectrum.png",
             f"Step 2 - {hand} hand: spectrum at {ch} (opposite side), {EPOCH[0]}-{EPOCH[1]} s after cue")

        erd = values[(SUBJECT, CONDITION, hand)]
        fig, ax = plt.subplots(figsize=(11, 6))
        bars = ax.bar(CHANNELS, erd, color=["tab:blue" if v < 0 else "tab:red" for v in erd])
        for b, name in zip(bars, CHANNELS):
            if name in MARKS:
                b.set_edgecolor(MARKS[name] if name != "Cz" else "black")
                b.set_linewidth(3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("ERD %")
        save(fig, f"step02{letters[1]}_{hand}_beta_erd.png",
             f"Step 2 - {hand} hand: beta ERD% = (task − rest) / rest × 100, all 19 channels\n"
             f"(negative = beta drops)")


def step03_electrode_positions():
    xyz = np.array([_POS[ch] for ch in CHANNELS]) - _CENTRE
    unit = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    angle_top = np.degrees(np.arccos(unit[:, 2]))

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*xyz.T * 100, c=[MARKS.get(c, "grey") for c in CHANNELS], s=60, edgecolors="black")
    for (x, y, z), ch in zip(xyz * 100, CHANNELS):
        ax.text(x, y, z + 0.6, ch, fontsize=8)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_zlabel("z (cm)")
    save(fig, "step03a_3d_cap.png", "Step 3 - 19 electrodes on the 3D cap (colin27),\n"
                                    "centred on the Fpz-T7-Oz-T8 ring")

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(CHANNELS[::-1], angle_top[::-1], color=[MARKS.get(c, "lightgrey") for c in CHANNELS[::-1]],
            edgecolor="black")
    ax.axvline(90, color="red", ls="--", lw=1, label="90° = Fpz-T7-Oz-T8 ring")
    ax.set_xlabel("angle from the top of the head (°)")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, "step03b_angle_to_radius.png", "Step 3 - Angle from the vertex → radius on the flat head\n"
                                             "r = angle / 90° × 0.72")

    fig, ax = plt.subplots(figsize=(7, 7))
    for r, style, text in ((0.72, ":", "0.72 ring (90°)"), (MASK_RADIUS, "-", f"{MASK_RADIUS} map edge")):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ls=style, color="grey" if style == ":" else "black"))
        ax.text(0, -r - 0.07, text, ha="center", fontsize=8, color="grey")
    head(ax, all_labels=True)
    save(fig, "step03c_flat_head.png", "Step 3 - Flat head seen from above (nose up)")


def step04_interpolation(values):
    maps = hand_maps(values, SUBJECT, CONDITION)
    vmax = max(np.abs(values[(SUBJECT, CONDITION, h)]).max() for h in maps)
    for letters, hand in zip(("abc", "def"), ("left", "right")):
        erd = values[(SUBJECT, CONDITION, hand)]

        fig, ax = new()
        sc = ax.scatter(*XY.T, c=erd, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=320, edgecolors="black", zorder=7)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="% ERD")
        for (px, py), v in zip(XY, erd):
            ax.text(px, py + 0.07, f"{v:+.0f}", ha="center", fontsize=8, weight="bold", zorder=7)
        head(ax, all_labels=True)
        save(fig, f"step04{letters[0]}_{hand}_points.png", f"Step 4 - {hand} hand: 19 ERD% values (input)")

        fig, ax = new()
        show_map(ax, maps[hand], fig, vmax)
        ax.contour(AXIS, AXIS, np.where(HEAD, maps[hand], np.nan), levels=8, colors="black", linewidths=0.4)
        save(fig, f"step04{letters[1]}_{hand}_map.png",
             f"Step 4 - {hand} hand: thin-plate spline → {SIZE} × {SIZE} map")

        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(projection="3d")
        ax.plot_surface(GX, GY, np.where(HEAD, maps[hand], np.nan), cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                        linewidth=0, antialiased=True)
        ax.scatter(*XY.T, erd, color="black", s=14, depthshade=False)
        ax.set_zlim(-vmax, vmax)
        ax.view_init(elev=30, azim=-60)
        ax.set_zlabel("% ERD")
        save(fig, f"step04{letters[2]}_{hand}_surface.png",
             f"Step 4 - {hand} hand: same map as a surface\n(passes exactly through the 19 black points)")
    return maps


def step05_lr_contrast(values, maps):
    mean_map = (maps["left"] + maps["right"]) / 2
    con_map = contrast(maps, HAND)
    first = make_map(contrast({h: values[(SUBJECT, CONDITION, h)] for h in ("left", "right")}, HAND))
    diff = np.abs(con_map - first)[HEAD].max()
    vmax = max(np.abs(np.where(HEAD, m, 0)).max() for m in maps.values())
    map_pic(maps[HAND], "step05a_hand_map.png", f"Step 5 - {HAND} hand map", vmax)
    map_pic(mean_map, "step05b_mean_map.png", "Step 5 - Mean map of both hands\n(drop common to any movement)", vmax)
    map_pic(con_map, "step05c_contrast.png",
            f"Step 5 - L/R contrast = {HAND} map − mean map\n(what is specific to the {HAND} hand)")
    map_pic(first, "step05d_check_contrast_first.png",
            f"Step 5 - Check: contrast first, then interpolate\nmax difference = {diff:.1e} (same map)")
    return con_map


def step06_gaussian_blur(con_map):
    img = blur(con_map)
    map_pic(con_map, "step06a_contrast_map.png", f"Step 6 - Contrast map (head mean = {con_map[HEAD].mean():+.2f})")
    map_pic(con_map - con_map[HEAD].mean(), "step06b_minus_head_mean.png", "Step 6 - Minus head mean (head mean = 0)")
    map_pic(img, "step06c_gaussian_blur.png", f"Step 6 - Minus head mean + Gaussian blur {BLUR} × {BLUR}")
    return img


def step07_central_strip(img):
    fig, ax = new()
    show_map(ax, img, fig)
    fill(ax, STRIP_AREA, "lightgreen", 0.55)
    strip_lines(ax)
    save(fig, "step07a_strip_area.png",
         f"Step 7 - Search area: central strip around C3-Cz-C4\n(±{STRIP:.2f} head units)")
    fig, ax = new()
    show_map(ax, np.where(STRIP_AREA, img, np.nan), fig, np.nanmax(np.abs(img)))
    strip_lines(ax)
    save(fig, "step07b_strip_only.png", f"Step 7 - Only the strip is kept (C3 row ± {STRIP:.2f})")


def step08_threshold(img):
    strip_vals = img[STRIP_AREA]
    level = np.nanpercentile(strip_vals, TOP_PERCENT)
    mask = threshold(img)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(strip_vals, bins=50, color="lightgrey", edgecolor="grey", label="strip pixels")
    ax.hist(strip_vals[strip_vals <= level], bins=10, color=YELLOW, edgecolor="black",
            label=f"lowest {TOP_PERCENT}% (kept)")
    ax.axvline(level, color="red", lw=2, label=f"{TOP_PERCENT}th percentile = {level:.2f}")
    ax.set_xlabel("blurred contrast value in the strip (% ERD)")
    ax.set_ylabel("pixels")
    ax.legend(fontsize=9)
    save(fig, "step08a_histogram.png", f"Step 8 - Pixels of the strip: the lowest {TOP_PERCENT}% are kept")

    fig, ax = new()
    show_map(ax, img, fig)
    fill(ax, mask, YELLOW)
    strip_lines(ax)
    legend(ax, [patch(YELLOW, f"kept: {mask.sum()} px ≤ {level:.2f}")])
    save(fig, "step08b_threshold_mask.png", f"Step 8 - Threshold mask: lowest {TOP_PERCENT}% of the strip")
    return mask


def step09_morphology(img, mask):
    closed = _apply(mask, cv2.MORPH_CLOSE)
    opened = _apply(closed, cv2.MORPH_OPEN)

    def mask_pic(m, name, title, text):
        fig, ax = new()
        show_map(ax, img, fig)
        fill(ax, m, YELLOW)
        strip_lines(ax)
        legend(ax, [patch(YELLOW, text)])
        save(fig, name, title)

    mask_pic(mask, "step09a_threshold_mask.png", "Step 9 - Morphology input: threshold mask", f"mask: {mask.sum()} px")
    mask_pic(closed, "step09b_after_closing.png", "Step 9 - After closing: small gaps filled",
             f"after closing: {closed.sum()} px")
    mask_pic(opened, "step09c_after_opening.png", "Step 9 - After opening: thin bits removed",
             f"after opening: {opened.sum()} px")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(KERNEL, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, KSIZE, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, KSIZE, 1), minor=True)
    ax.grid(which="minor", color="grey", lw=0.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    save(fig, "step09d_kernel.png", f"Step 9 - Kernel: ellipse {KSIZE} × {KSIZE} px")

    fig, ax = new()
    show_map(ax, img, fig)
    fill(ax, opened, YELLOW)
    outline(ax, closed, RED)
    strip_lines(ax)
    legend(ax, [line(RED, f"after closing: {closed.sum()} px"),
                patch(YELLOW, f"after opening: {opened.sum()} px"),
                Patch(facecolor="none", edgecolor="none",
                      label=f"inside red, not yellow = removed by opening ({closed.sum() - opened.sum()} px)")])
    save(fig, "step09e_closing_vs_opening.png", "Step 9 - Closing outline (red) vs opening result (yellow)")
    return opened


def step10_region(img, clean):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean.astype(np.uint8), connectivity=8)
    region = largest_region(clean)
    keep = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()

    fig, ax = new()
    show_map(ax, img, fig)
    items = []
    for i in sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA]):
        piece = labels == i
        color = YELLOW if i == keep else GREY
        fill(ax, piece, color)
        outline(ax, piece, "black", lw=1.2)
        items.append(patch(color, f"{stats[i, cv2.CC_STAT_AREA]} px - "
                                  f"{'largest piece (kept)' if i == keep else 'smaller piece (discarded)'}"))
    strip_lines(ax)
    legend(ax, items)
    save(fig, "step10a_connected_pieces.png", f"Step 10 - {count - 1} connected pieces (8-connectivity)")

    fig, ax = new()
    show_map(ax, img, fig)
    outline(ax, region, "yellow", lw=3)
    strip_lines(ax)
    save(fig, "step10b_largest_region.png", "Step 10 - Largest connected region = hotspot")
    return region


def step11_centroid(region, img):
    m = cv2.moments(region.astype(np.uint8), binaryImage=True)
    point = centroid(region)
    fig, ax = new()
    show_map(ax, img, fig)
    fill(ax, region, YELLOW)
    ax.plot(*point, "*", ms=22, color="lime", mec="black", zorder=8)
    ax.text(-1.0, -0.98, f"m00 = {m['m00']:.0f} (area)\nm10 = {m['m10']:.0f}\nm01 = {m['m01']:.0f}\n"
            f"x = m10/m00 = {m['m10'] / m['m00']:.1f} px\ny = m01/m00 = {m['m01'] / m['m00']:.1f} px",
            fontsize=8, family="monospace", va="bottom", zorder=8,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    save(fig, "step11a_moments.png", "Step 11 - Centroid from image moments")

    fig, ax = new()
    show_map(ax, img, fig)
    outline(ax, region, "yellow", lw=3)
    ax.plot(*point, "*", ms=22, color="lime", mec="black", zorder=8)
    save(fig, "step11b_centroid.png",
         f"Step 11 - Centroid of the hotspot: ({point[0]:+.3f}, {point[1]:+.3f}) head units")
    return point


def step12_distance(point, img, region):
    dist = distances(point)
    fig, ax = new()
    show_map(ax, img, fig)
    outline(ax, region, "yellow", lw=3)
    for name in ("C3", "C4"):
        xy = ELECTRODES[name]
        ax.plot([point[0], xy[0]], [point[1], xy[1]], color=MARKS[name], lw=3, zorder=7)
        mid = (point + xy) / 2
        ax.text(mid[0], mid[1] + 0.06, f"{dist[name]:.2f}", ha="center", fontsize=11, weight="bold", zorder=8,
                bbox=dict(facecolor=MARKS[name], alpha=0.85, edgecolor="none"))
    ax.plot(*point, "*", ms=22, color="lime", mec="black", zorder=8)
    save(fig, "step12_distance.png",
         f"Step 12 - Distance from the centroid (electrode steps, 1 step = {STEP:.3f})\n"
         f"to C3 = {dist['C3']:.2f}, to C4 = {dist['C4']:.2f}")
    return dist


def step13_predict(dist, img, region, point):
    pred = nearest(dist)
    nearer = "C3" if dist["C3"] < dist["C4"] else "C4"
    ok = pred == HAND
    fig, ax = new()
    show_map(ax, img, fig)
    outline(ax, region, "yellow", lw=3)
    ax.plot(*point, "*", ms=22, color="lime", mec="black", zorder=8)
    ax.add_patch(plt.Circle(ELECTRODES[nearer], 0.12, fill=False, color=MARKS[nearer], lw=3, zorder=8))
    save(fig, "step13a_nearer_electrode.png", f"Step 13 - Hotspot is nearer {nearer}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axis("off")
    ax.text(0.02, 0.95,
            "Rule (motor cortex is crossed):\n"
            "  nearer C3 (left side)  → right hand\n"
            "  nearer C4 (right side) → left hand\n\n"
            f"dist to C3 = {dist['C3']:.2f}\ndist to C4 = {dist['C4']:.2f}\nnearer: {nearer}\n\n"
            f"predicted hand: {pred}\ntrue hand:      {HAND}\n→ {'CORRECT' if ok else 'WRONG'}",
            va="top", fontsize=13, family="monospace", color="darkgreen" if ok else "red")
    save(fig, "step13b_rule.png", "Step 13 - Predict hand: nearer C3 = right, nearer C4 = left")


def step14_evaluate(values):
    letters = iter("abcd")
    for condition in RUNS:
        maps = hand_maps(values, SUBJECT, condition)
        for hand in ("left", "right"):
            img, region, point, dist = detect(contrast(maps, hand))
            r = dict(img=img, region=region, point=point, pred=nearest(dist), hand=hand)
            fig, ax = new()
            mark = "  (shown in steps 1-13)" if (condition, hand) == (CONDITION, HAND) else ""
            draw(ax, r, f"subject {SUBJECT}, {condition}, true {hand} hand{mark}", colorbar=True)
            ax.title.set_fontsize(10)
            fig.suptitle(f"Step 14 - Evaluate: {condition} {hand}", fontsize=13)
            fig.tight_layout()
            name = f"step14{next(letters)}_{condition}_{hand}.png"
            fig.savefig(OUT / name, dpi=130)
            plt.close(fig)
            print("saved", name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = load_values()
    step01_eeg_input()
    step02_beta_erd(values)
    step03_electrode_positions()
    maps = step04_interpolation(values)
    con_map = step05_lr_contrast(values, maps)
    img = step06_gaussian_blur(con_map)
    step07_central_strip(img)
    mask = step08_threshold(img)
    clean = step09_morphology(img, mask)
    region = step10_region(img, clean)
    point = step11_centroid(region, img)
    dist = step12_distance(point, img, region)
    step13_predict(dist, img, region, point)
    step14_evaluate(values)
    print(f"\nPictures in {OUT}")


if __name__ == "__main__":
    main()
