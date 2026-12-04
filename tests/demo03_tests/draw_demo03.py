"""Drawing helpers shared by every step. Nose up, blue = drop (RdBu_r), colour scale centred on 0."""
import matplotlib.pyplot as plt
import numpy as np

from settings_demo03 import OUT, STRIP
from imaging.make_maps import ELECTRODES, HEAD, XY

MARKS = {"C3": "orange", "Cz": "white", "C4": "violet"}   # C3 = left brain = right hand, C4 = right hand's opposite


def _decorate(ax, title, strip):
    ax.add_patch(plt.Circle((0, 0), 0.9, fill=False, color="black", lw=1))
    ax.plot(*XY.T, ".", color="gray", ms=3)
    for name, colour in MARKS.items():
        ax.plot(*ELECTRODES[name], "o", ms=6, color=colour, mec="black")
        ax.annotate(name, ELECTRODES[name], xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
    if strip:
        for y in (ELECTRODES["C3"][1] - STRIP, ELECTRODES["C3"][1] + STRIP):
            ax.axhline(y, color="green", ls="--", lw=1.2)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.axis("off")


def draw_map(ax, m, title, region=None, point=None, strip=False, vmax=None, colorbar=True):
    """A value map (ERD%). Yellow outline = region, green star = centroid."""
    m = np.where(HEAD, m, np.nan)
    vmax = vmax or np.nanmax(np.abs(m))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=(-1, 1, -1, 1))
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
    if region is not None and region.any():
        axis = np.linspace(-1, 1, region.shape[0])
        ax.contour(axis, axis, region, levels=[0.5], colors="yellow", linewidths=1.8)
    if point is not None:
        ax.plot(*point, "*", ms=14, color="lime", mec="black")
    _decorate(ax, title, strip)


def draw_mask(ax, mask, title, strip=False, point=None):
    """A yes/no mask: dark = kept pixels."""
    ax.imshow(np.where(HEAD, mask * 0.8, np.nan), cmap="Greys", vmin=0, vmax=1, origin="lower",
              extent=(-1, 1, -1, 1))
    if point is not None:
        ax.plot(*point, "*", ms=14, color="lime", mec="black")
    _decorate(ax, title, strip)


def show(fig, name, title):
    """Add the title, save to output/<name>.png and open the window."""
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=130)
    print(f"figure: {OUT / name}.png")
    plt.show()
