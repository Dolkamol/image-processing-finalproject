"""Drawing helpers: demo03's map and mask drawing, plus a PNG view. Figures are saved in demo04_tests/output/."""
import matplotlib.pyplot as plt

from settings_demo04 import OUT
from draw_demo03 import MARKS, _decorate, draw_map, draw_mask  # noqa: F401  (re-exported)


def draw_rgb(ax, rgb, title, strip=False, point=None):
    """A colour image (uint8 or 0-255 floats), rows bottom-up like the maps."""
    ax.imshow(rgb.astype("uint8"), origin="lower", extent=(-1, 1, -1, 1))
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
