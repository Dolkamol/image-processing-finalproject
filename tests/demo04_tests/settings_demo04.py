"""All settings for demo04: demo03's method when the input is a PNG per map instead of the numbers.

The PNGs are written and read with works/imaging/png_io.py (Person A's format: RdBu_r, fixed scale
+-PNG_RANGE %, nose up). Reading turns each colour back into ERD% with the colour scale.
Every detection step (contrast, blur, strip, threshold, morphology, region, measure, predict) is imported
from tests/demo03_tests unchanged, so the only difference from demo03 is where the ERD% values come from.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demo03_tests"))

from settings_demo03 import BLUR, STRIP, TOP_PERCENT, example_key  # noqa: E402,F401  (also puts works/ on the path)
from config import PNG_RANGE  # noqa: E402,F401

OUT = HERE / "output"           # figures, the PNG maps and the cached ERD% values
PNG_DIR = OUT / "png"           # one PNG per map: S01_imagery_left.png, ...
SUBJECTS = range(1, 41)         # step 5 reports subjects 1-11 (as demo03) and 1-40
SMALL = range(1, 12)
