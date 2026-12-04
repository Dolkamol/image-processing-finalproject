"""All settings for demo03 in one place.

EEG -> ERD% and the scalp-map interpolation come from works/ (Person A's part) and are used unchanged.
Every detection step (1-8) is written out in its own file in this folder.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "works"))

OUT = Path(__file__).resolve().parent / "output"   # figures and the cached ERD% values
SUBJECTS = range(1, 12)                             # PhysioNet subjects used in step 9
EXAMPLE = (1, "imagery", "left")                    # map shown by steps 0-8 when no arguments are given

BLUR = 7                 # step 2: Gaussian kernel size (pixels)
STRIP = 0.30             # step 3: half-width of the central strip, head units (C3 to Cz is about 0.45)
TOP_PERCENT = 10         # step 4: keep the strongest 10% of the strip
KERNEL_FRACTION = 0.06   # step 5: morphology kernel = 6% of the head diameter
MIN_DROP = -10           # step 9, OLD method only: strength check on the raw ERD%


def example_key():
    """python stepN_xxx_demo03.py [subject condition hand], e.g. 3 imagery left."""
    if len(sys.argv) > 3:
        return int(sys.argv[1]), sys.argv[2], sys.argv[3]
    return EXAMPLE
