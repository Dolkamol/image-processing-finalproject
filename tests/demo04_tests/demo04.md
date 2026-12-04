# demo04: demo03's method when the input is PNG pictures

Question: if each map came as a coloured PNG instead of a grid of numbers, would demo03's method still work?

demo04 starts from PNGs only: one per subject, condition and hand. It turns each colour back into ERD% with the colour scale, then runs demo03's method on the result. Every detection step is imported from `tests/demo03_tests/` unchanged, so the only difference from demo03 is where the ERD% values come from.

Run from the repo root:

```bash
python tests/demo04_tests/all_steps_demo04.py                   # default map: subject 1, imagery, left hand
python tests/demo04_tests/all_steps_demo04.py 29 real left      # any subject / condition / hand
python tests/demo04_tests/step5_evaluate_demo04.py              # accuracy, subjects 1-11 and 1-40
```

Figures and the PNGs are saved in `tests/demo04_tests/output/` (PNGs in `output/png/`).

## Files

| File | Step | Input → output |
| --- | --- | --- |
| `settings_demo04.py` | — | Settings; puts `demo03_tests/` on the path and reuses its settings |
| `draw_demo04.py` | — | demo03's drawing helpers, plus `draw_rgb` for a picture; saves to `demo04_tests/output/` |
| `step0_data_demo04.py` | 0. Data | EEG → ERD% for subjects 1–40, cached in `output/values_demo04.csv` |
| `step1_make_png_demo04.py` | 1. Make the PNGs | ERD% map → PNG in Person A's format (`works/imaging/png_io.save_png`). This is demo04's input |
| `step2_read_png_demo04.py` | 2. Read the PNG | PNG → ERD% map: each colour → the value at that place on the colour scale (`works/imaging/png_io.read_png`) |
| `step3_contrast_demo04.py` | 3. L/R contrast | Two decoded maps of the same person → this hand minus the mean of the two (demo03 rule 1, on pictures) |
| `step4_detect_demo04.py` | 4. Detect and predict | demo03 steps 2–8 unchanged: blur, strip, lowest 10%, close/open, largest piece, centroid, C3 / C4 |
| `step5_evaluate_demo04.py` | 5. Evaluate | All maps → accuracy, PNG vs numbers |
| `all_steps_demo04.py` | Overview | Every step on one map in one figure, with demo03's answer next to it |

## How a colour becomes a number again

The PNG uses the RdBu_r colour scale with a **fixed** range of −50% (dark blue) to +50% (dark red), the same for every map (`PNG_RANGE` in `works/config.py`). The scale has 256 colours. Step 2 finds the nearest of these colours for each pixel and takes its value.

- **Same order as the numbers:** dark blue stays the lowest value, so "keep the lowest 10%" picks the same area. Taking a single channel or R − B does not do this: white has more blue than dark blue, and R − B is lowest for medium blue, which gives a ring around the real spot. An earlier version of demo04 used R − B; it got 137/160 and lost one map (`35 real left`) to this ring.
- **Fixed scale:** the same colour means the same ERD% in every PNG, so two PNGs can be subtracted (step 3).
- **Contrast on pictures is the same as on numbers:** making a map is a weighted sum of the 19 electrode values, so "map of (this − mean)" equals "map of this − map of mean". The only difference is the PNG rounding.

## Results (`step5_evaluate_demo04.py`)

| Method | Subjects | Left | Right | Real L | Real R | Imag L | Imag R | Real | Imagery | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Numbers (demo03) | 1–11 | 86% | 86% | 100% | 91% | 73% | 82% | 95% | 77% | 86% (38/44) |
| **PNG (demo04)** | 1–11 | 86% | 86% | 100% | 91% | 73% | 82% | 95% | 77% | **86% (38/44)** |
| Numbers (demo03) | 1–40 | 84% | 89% | 88% | 88% | 80% | 90% | 88% | 85% | 86% (138/160) |
| **PNG (demo04)** | 1–40 | 84% | 89% | 88% | 88% | 80% | 90% | 88% | 85% | **86% (138/160)** |

| Subjects 1–40 | Same answer as numbers | Threshold mask overlap (mean, lowest) | Maps with no hotspot |
| --- | --- | --- | --- |
| PNG (demo04) | 160/160 | 93%, 33% | 0 |

The PNG gives the same answer as the numbers on every map.

## Good examples

- **Default:** subject 1, imagery, left. Decoding error at most 0.6% (one step of the scale is 0.39%). The masks overlap 96%; both point to C4.
- **Values beyond the scale:** `29 real left`. Part of the map is beyond ±50%, so those pixels are cut off at the end of the scale. The masks overlap only 33%, but the answer is the same. 28 of the 160 maps have pixels beyond ±50%, and they make up the lowest overlaps.
- **Former R − B failure:** `35 real left`. Decoded with the colour scale, it finds the spot on C4 (overlap 97%) and answers correctly.

## Limitations

- The method only works if the colour scale is known and the same in every PNG. A PNG with an unknown or per-map scale cannot be turned back into ERD%, and two such PNGs cannot be subtracted.
- The PNGs here are clean: only the map, no axes, electrode dots, text or colour bar. A picture from elsewhere needs those removed first (demo01 does this with `inpaint`).
- 256 colours over ±50% is a step of 0.39%, while a contrast map often spans only about ±6%. Values beyond ±50% are cut off. A narrower scale would lose less, but would cut off more maps.
- The PNGs are made here from the numbers. With real data, the numbers would still be the better input when they exist.
