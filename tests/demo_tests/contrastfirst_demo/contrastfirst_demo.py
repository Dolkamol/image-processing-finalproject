"""Step-by-step pictures of the works/ pipeline (L/R contrast first, then interpolation) for subject 1.

Run:  python tests/demo_tests/contrastfirst_demo/contrastfirst_demo.py
Pictures go to tests/demo_tests/contrastfirst_demo/output/, one PNG per step.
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

from config import BAND, BLUR, CHANNELS, EPOCH, HEAD_RADIUS, RUNS, STRIP, TOP_PERCENT  # noqa: E402
from evaluate.figures import draw  # noqa: E402
from hotspot_detection.morphology import KERNEL, SIZE as KSIZE, _apply  # noqa: E402
from hotspot_detection.region import largest_region  # noqa: E402
from hotspot_detection.threshold import threshold  # noqa: E402
from image_formation.interpolation import AXIS, ELECTRODES, HEAD, XY, make_map, to_head  # noqa: E402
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


# ---------- drawing helpers ----------

def head(ax, labels=False):
    """Head outline, nose, and electrode dots (C3/Cz/C4 coloured)."""
    ax.add_patch(plt.Circle((0, 0), HEAD_RADIUS, fill=False, color="black", lw=1))
    ax.plot([-0.08, 0, 0.08], [HEAD_RADIUS - 0.01, HEAD_RADIUS + 0.08, HEAD_RADIUS - 0.01], color="black", lw=1)
    for ch, (x, y) in zip(CHANNELS, XY):
        color = MARKS.get(ch, "black")
        ax.plot(x, y, "o", ms=6 if ch in MARKS else 3, color=color, mec="black")
        if labels or ch in MARKS:
            ax.text(x, y + 0.06, ch, ha="center", fontsize=7)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axis("off")


def show_map(ax, img, title, cbar_label="% ERD", fig=None):
    img = np.where(HEAD, img, np.nan)
    vmax = np.nanmax(np.abs(img))
    im = ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=EXTENT)
    if fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=cbar_label)
    head(ax)
    ax.set_title(title, fontsize=9)


def show_mask(ax, mask, title, color="gold"):
    shown = np.where(HEAD, 0.15, np.nan)
    ax.imshow(shown, cmap="Greys", vmin=0, vmax=1, origin="lower", extent=EXTENT)
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = matplotlib.colors.to_rgba(color)
    ax.imshow(rgba, origin="lower", extent=EXTENT)
    strip_lines(ax)
    head(ax)
    ax.set_title(title, fontsize=9)


def strip_lines(ax):
    for y in (ELECTRODES["C3"][1] - STRIP, ELECTRODES["C3"][1] + STRIP):
        ax.axhline(y, color="green", ls="--", lw=1)


def save(fig, name, title):
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("saved", name)


# ---------- choose the clearest map of subject 1 ----------

def pick_case(values):
    """Of subject 1's four maps, take the correct one whose C3/C4 distances differ the most."""
    best, rows = None, []
    for condition in RUNS:
        for hand in ("left", "right"):
            key = (SUBJECT, condition, hand)
            region = largest_region(_apply(_apply(threshold(blur(make_map(contrast(values, key)))),
                                                  cv2.MORPH_CLOSE), cv2.MORPH_OPEN))
            point = centroid(region)
            dist = None if point is None else distances(point)
            pred = nearest(dist)
            margin = 0 if dist is None else abs(dist["C3"] - dist["C4"])
            rows.append((key, pred, margin))
            if pred == hand and (best is None or margin > best[1]):
                best = (key, margin)
    print("subject 1 maps (margin = |dist C3 - dist C4| in electrode steps):")
    for key, pred, margin in rows:
        print(f"  {key[1]:8} {key[2]:5} -> predicted {pred:5} margin {margin:.2f}")
    print(f"clearest: {best[0][1]} {best[0][2]} hand\n")
    return best[0]


# ---------- the steps ----------

def step01_eeg_input(condition, hand):
    raw = read_raw(SUBJECT, RUNS[condition])
    want = "T1" if hand == "left" else "T2"
    first = next(a for a in raw.annotations if a["description"] == want)
    t0 = max(0.0, first["onset"] - 4.0)
    start, stop = raw.time_as_index([t0, t0 + 12.0])
    data, times = raw.get_data(start=start, stop=stop, return_times=True)
    data = data * 1e6
    gap = 4 * np.median(np.std(data, axis=1))
    fig, ax = plt.subplots(figsize=(13, 8))
    colors = {"T0": "lightgrey", "T1": "lightblue", "T2": "mistyrose"}
    names = {"T0": "rest (T0)", "T1": "left hand (T1)", "T2": "right hand (T2)"}
    for a in raw.annotations:
        a0, a1 = a["onset"], a["onset"] + a["duration"]
        if a1 > times[0] and a0 < times[-1]:
            ax.axvspan(max(a0, times[0]), min(a1, times[-1]), color=colors[a["description"]], alpha=0.6, lw=0)
            ax.text((max(a0, times[0]) + min(a1, times[-1])) / 2, gap * 1.4, names[a["description"]],
                    ha="center", fontsize=10, weight="bold")
    for i, ch in enumerate(CHANNELS):
        ax.plot(times, data[i] - i * gap, lw=0.6, color=MARKS.get(ch, "black") if ch in ("C3", "C4") else "black")
    ax.set_yticks([-i * gap for i in range(len(CHANNELS))], CHANNELS)
    ax.set_xlabel("time (s)")
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(-len(CHANNELS) * gap, gap * 2)
    save(fig, "step01_eeg_input.png",
         f"Step 1  EEG input: subject {SUBJECT}, {condition} runs {RUNS[condition]}, 19 channels, "
         f"average reference (12 s shown; C3 orange, C4 violet)")


def step02_beta_erd(values, condition, hand):
    raw = read_raw(SUBJECT, RUNS[condition])
    events, ids = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(raw, events, ids, *EPOCH, baseline=None, preload=True, verbose=False)
    psd = epochs.compute_psd(fmin=4, fmax=40, verbose=False)
    freqs, power = psd.freqs, psd.get_data()
    code = epochs.events[:, 2]
    task = ids["T1" if hand == "left" else "T2"]
    ch = "C4" if hand == "left" else "C3"
    i = CHANNELS.index(ch)
    rest_spec = power[code == ids["T0"], i].mean(axis=0)
    task_spec = power[code == task, i].mean(axis=0)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1, 1.4]))
    a1.semilogy(freqs, rest_spec * 1e12, color="grey", label="rest (T0)")
    a1.semilogy(freqs, task_spec * 1e12, color="tab:blue", label=f"{hand} hand task")
    a1.axvspan(*BAND, color="gold", alpha=0.3, label=f"beta {BAND[0]}-{BAND[1]} Hz")
    a1.set_xlabel("frequency (Hz)")
    a1.set_ylabel("power (µV²/Hz)")
    a1.set_title(f"Power spectrum at {ch}, epoch {EPOCH[0]}-{EPOCH[1]} s after cue", fontsize=9)
    a1.legend(fontsize=8)

    erd = values[(SUBJECT, condition, hand)]
    bars = a2.bar(CHANNELS, erd, color=["tab:blue" if v < 0 else "tab:red" for v in erd])
    for b, ch_name in zip(bars, CHANNELS):
        if ch_name in MARKS:
            b.set_edgecolor(MARKS[ch_name])
            b.set_linewidth(3)
    a2.axhline(0, color="black", lw=0.8)
    a2.set_ylabel("ERD %  =  (task − rest) / rest × 100")
    a2.set_title(f"Beta ERD% of all 19 channels, {hand} hand (negative = beta drops)", fontsize=9)
    a2.tick_params(axis="x", labelsize=8)
    save(fig, "step02_beta_erd.png", "Step 2  Beta ERD%: beta power in the task vs at rest")


def step03_lr_contrast(values, key):
    s, c, hand = key
    other = "right" if hand == "left" else "left"
    mine, theirs = values[key], values[(s, c, other)]
    mean = (mine + theirs) / 2
    con = contrast(values, key)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    x = np.arange(len(CHANNELS))
    a1.bar(x - 0.27, mine, 0.27, label=f"{hand} hand ERD%", color="tab:blue")
    a1.bar(x, mean, 0.27, label="mean of both hands", color="lightgrey")
    a1.bar(x + 0.27, con, 0.27, label=f"contrast = {hand} − mean", color="tab:purple")
    a1.axhline(0, color="black", lw=0.8)
    a1.set_xticks(x, CHANNELS, fontsize=8)
    a1.set_ylabel("%")
    a1.legend(fontsize=8)
    a1.set_title("Common drop (both hands) removed; what is left is specific to this hand", fontsize=9)
    vmax = np.abs(con).max()
    a2.scatter(*XY.T, c=con, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=260, edgecolors="black", zorder=3)
    for (px, py), v in zip(XY, con):
        a2.text(px, py - 0.11, f"{v:+.1f}", ha="center", fontsize=7)
    head(a2, labels=True)
    a2.set_title("Contrast values on the 19 electrodes (blue = drops more for this hand)", fontsize=9)
    save(fig, "step03_lr_contrast.png", f"Step 3  L/R contrast on the 19 channel values, {c} {hand} hand")
    return con


def step04_interpolation(values, key, con):
    s, c, _ = key
    erd_map = make_map(con)
    left, right = make_map(values[(s, c, "left")]), make_map(values[(s, c, "right")])
    other_order = make_map(values[key]) - (left + right) / 2
    diff = np.abs(erd_map - other_order)[HEAD].max()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    vmax = np.abs(con).max()
    axes[0].scatter(*XY.T, c=con, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=200, edgecolors="black", zorder=3)
    head(axes[0], labels=True)
    axes[0].set_title("Input: 19 contrast values", fontsize=9)
    show_map(axes[1], erd_map, "Thin-plate-spline interpolation → 128 × 128 map", fig=fig)
    show_map(axes[2], other_order,
             f"Check: interpolate each hand first, then subtract\nmax difference = {diff:.1e} (same map)", fig=fig)
    save(fig, "step04_interpolation.png", "Step 4  Interpolation: 19 points to a 128 × 128 scalp map")
    return erd_map


def step05_gaussian_blur(erd_map):
    centred = erd_map - erd_map[HEAD].mean()
    img = blur(erd_map)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    show_map(axes[0], erd_map, f"Interpolated map (head mean = {erd_map[HEAD].mean():+.2f})", fig=fig)
    show_map(axes[1], centred, "Minus the head mean (head mean = 0)", fig=fig)
    show_map(axes[2], img, f"Gaussian blur {BLUR} × {BLUR}, outside the head removed", fig=fig)
    save(fig, "step05_gaussian_blur.png", "Step 5  Preprocessing: minus head mean, then Gaussian blur")
    return img


def step06_central_strip(img):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    show_map(a1, img, "Blurred map with the strip lines", fig=fig)
    strip_lines(a1)
    show_map(a2, np.where(STRIP_AREA, img, np.nan), f"Only the strip is kept: C3 row ± {STRIP}", fig=fig)
    strip_lines(a2)
    save(fig, "step06_central_strip.png",
         "Step 6  Central strip: search only the band through C3–Cz–C4 (motor cortex)")


def step07_threshold(img):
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
    save(fig, "step07_threshold.png", f"Step 7  Threshold: lowest {TOP_PERCENT}% of the strip")
    return mask


def step08_morphology(mask):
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
    save(fig, "step08_morphology.png", "Step 8  Morphology: close, then open")
    return opened


def step09_region(clean):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean.astype(np.uint8), connectivity=8)
    region = largest_region(clean)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    shown = np.where(labels > 0, labels, np.nan)
    a1.imshow(np.where(HEAD, 0.15, np.nan), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=EXTENT)
    a1.imshow(shown, cmap="tab10", vmin=0.5, vmax=10.5, origin="lower", extent=EXTENT)
    for i in range(1, count):
        cx, cy = (stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2,
                  stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2)
        a1.text(*(to_head([cx, cy]) + [0, 0.12]), f"#{i}: {stats[i, cv2.CC_STAT_AREA]} px",
                ha="center", fontsize=8, weight="bold")
    strip_lines(a1)
    head(a1)
    a1.set_title(f"{count - 1} connected piece(s), 8-connectivity", fontsize=9)
    show_mask(a2, region, f"Largest piece kept ({region.sum()} px)")
    save(fig, "step09_region.png", "Step 9  Region: keep the largest connected piece = the hotspot")
    return region


def step10_centroid(region, img):
    m = cv2.moments(region.astype(np.uint8), binaryImage=True)
    point = centroid(region)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    show_mask(a1, region, "Hotspot region")
    a1.plot(*point, "*", ms=18, color="lime", mec="black")
    a1.text(-0.95, -0.95, f"m00 = {m['m00']:.0f} (area)\nm10 = {m['m10']:.0f}\nm01 = {m['m01']:.0f}\n"
            f"x = m10/m00 = {m['m10'] / m['m00']:.1f} px\ny = m01/m00 = {m['m01'] / m['m00']:.1f} px",
            fontsize=8, family="monospace", va="bottom")
    a1.set_title("Centroid from image moments", fontsize=9)
    show_map(a2, img, f"Centroid on the blurred map: ({point[0]:+.3f}, {point[1]:+.3f}) head units", fig=fig)
    a2.contour(AXIS, AXIS, region, levels=[0.5], colors="yellow", linewidths=1.5)
    a2.plot(*point, "*", ms=18, color="lime", mec="black")
    save(fig, "step10_centroid.png", "Step 10  Centroid: the centre of the hotspot")
    return point


def step11_distance(point, img, region):
    dist = distances(point)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    show_map(ax, img, "", fig=fig)
    ax.contour(AXIS, AXIS, region, levels=[0.5], colors="yellow", linewidths=1.5)
    ax.plot(*point, "*", ms=18, color="lime", mec="black", zorder=5)
    for name in ("C3", "C4"):
        xy = ELECTRODES[name]
        ax.plot([point[0], xy[0]], [point[1], xy[1]], color=MARKS[name], lw=2.5)
        mid = (point + xy) / 2
        ax.text(mid[0], mid[1] - 0.14, f"{dist[name]:.2f}", color="black", ha="center", fontsize=11, weight="bold",
                bbox=dict(facecolor=MARKS[name], alpha=0.8, edgecolor="none"))
    ax.set_title(f"Distance in electrode steps (1 step = C3→Cz = {STEP:.3f} head units)\n"
                 f"to C3 = {dist['C3']:.2f}, to Cz = {dist['Cz']:.2f}, to C4 = {dist['C4']:.2f}", fontsize=9)
    save(fig, "step11_distance.png", "Step 11  Distance from the centroid to C3 and C4")
    return dist


def step12_predict(dist, key, img, region, point):
    pred = nearest(dist)
    nearer = "C3" if dist["C3"] < dist["C4"] else "C4"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1, 1]))
    show_map(a1, img, f"Hotspot is nearer {nearer}", fig=fig)
    a1.contour(AXIS, AXIS, region, levels=[0.5], colors="yellow", linewidths=1.5)
    a1.plot(*point, "*", ms=18, color="lime", mec="black")
    a1.add_patch(plt.Circle(ELECTRODES[nearer], 0.12, fill=False, color=MARKS[nearer], lw=3))
    a2.axis("off")
    ok = pred == key[2]
    a2.text(0.02, 0.95,
            "Rule (motor cortex is crossed):\n"
            "  nearer C3 (left side)  → right hand\n"
            "  nearer C4 (right side) → left hand\n\n"
            f"dist to C3 = {dist['C3']:.2f}\n"
            f"dist to C4 = {dist['C4']:.2f}\n"
            f"nearer: {nearer}\n\n"
            f"predicted hand: {pred}\n"
            f"true hand:      {key[2]}\n"
            f"→ {'CORRECT' if ok else 'WRONG'}",
            va="top", fontsize=12, family="monospace", color="darkgreen" if ok else "red")
    save(fig, "step12_predict_hand.png", "Step 12  Predict hand: nearer C3 = right, nearer C4 = left")


def step13_evaluate(values, key):
    rows = []
    for condition in RUNS:
        for hand in ("left", "right"):
            k = (SUBJECT, condition, hand)
            img = blur(make_map(contrast(values, k)))
            region = largest_region(_apply(_apply(threshold(img), cv2.MORPH_CLOSE), cv2.MORPH_OPEN))
            point = centroid(region)
            dist = None if point is None else distances(point)
            rows.append(dict(subject=SUBJECT, condition=condition, hand=hand, img=img, region=region,
                             point=point, dist=dist, pred=nearest(dist)))
    ok = sum(r["pred"] == r["hand"] for r in rows)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, r in zip(axes, rows):
        mark = "  ← shown in steps 1-12" if (r["condition"], r["hand"]) == key[1:] else ""
        draw(ax, r, f"{r['condition']}, true {r['hand']} hand{mark}", colorbar=True)
        strip_lines(ax)
    save(fig, "step13_evaluate.png",
         f"Step 13  Evaluate: subject {SUBJECT}, all four maps, {ok}/{len(rows)} correct "
         f"(yellow = hotspot, star = centroid)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = load_values()
    key = pick_case(values)
    _, condition, hand = key
    step01_eeg_input(condition, hand)
    step02_beta_erd(values, condition, hand)
    con = step03_lr_contrast(values, key)
    erd_map = step04_interpolation(values, key, con)
    img = step05_gaussian_blur(erd_map)
    step06_central_strip(img)
    mask = step07_threshold(img)
    clean = step08_morphology(mask)
    region = step09_region(clean)
    point = step10_centroid(region, img)
    dist = step11_distance(point, img, region)
    step12_predict(dist, key, img, region, point)
    step13_evaluate(values, key)
    print(f"\nPictures in {OUT}")


if __name__ == "__main__":
    main()
