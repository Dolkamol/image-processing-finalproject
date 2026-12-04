# demo03: The new hotspot method, one step per file

Each step is its own file. Run any step on its own: it runs the steps before it, then prints and draws **its own** input and output. Figures are saved in `tests/demo03_tests/output/`.

Run from the repo root:

```bash
python tests/demo03_tests/step4_threshold_demo03.py                 # default map: subject 1, imagery, left hand
python tests/demo03_tests/step4_threshold_demo03.py 8 imagery right # any subject / condition / hand
```

## Files

| File | Step | Input → output |
| --- | --- | --- |
| `settings_demo03.py` | — | All settings: subjects, example map, blur, strip width, threshold %, kernel |
| `draw_demo03.py` | — | Drawing helpers (scalp map, mask, save and show) |
| `step0_data_demo03.py` | 0. Data | EEG → ERD% per electrode → 128 × 128 map (from `works/`, Person A's part) |
| `step1_contrast_demo03.py` | 1. L/R contrast (rule 1) | This hand's ERD% → this hand minus the person's mean of both hands |
| `step2_blur_demo03.py` | 2. Smooth | Contrast map → minus head mean, Gaussian blur 7 × 7 |
| `step3_strip_demo03.py` | 3. Central strip (rule 2) | Head → search area within ±0.30 of the C3–Cz–C4 line |
| `step4_threshold_demo03.py` | 4. Threshold | Blurred map in the strip → mask of the strongest 10% |
| `step5_morphology_demo03.py` | 5. Morphology | Mask → close then open (7 × 7 ellipse) |
| `step6_region_demo03.py` | 6. Region | Cleaned mask → largest connected piece = hotspot |
| `step7_measure_demo03.py` | 7. Measure | Hotspot → centroid, distance to C3 / Cz / C4 (C3–Cz = 1 step) |
| `step8_predict_demo03.py` | 8. Predict (rule 3) | Distances → nearer of C3 (right hand) / C4 (left hand); no strength check |
| `step9_evaluate_demo03.py` | 9. Evaluate | All maps → accuracy, old vs new |
| `all_steps_demo03.py` | Overview | Steps 0–8 on one map in one figure |

Each step imports only the functions of the steps before it, so the chain is: `step0 → step1 → step2 → step3 → step4 → step5 → step6 → step7 → step8 → step9`. `step8_predict_demo03.run_new()` runs steps 1–8 on one map.

Only step 0 uses `works/` (EEG → ERD% and map making, unchanged). Steps 1–8 are written out here.

## What is new compared with the old method

| | Old | New |
| --- | --- | --- |
| Step 1 | Map of this hand alone | This hand **minus the person's mean of both hands** |
| Step 3 | Whole head | **Central strip** (C3–Cz–C4) |
| Step 8 | Raw ERD% in the hotspot must be −10% or lower, else "no hotspot" | **No strength check** |
| Steps 2, 4–7 | Same | Same |

Why:
1. **Contrast.** Many people drop at C3 for both hands, so a single map almost always says "right hand". Subtracting the person's mean leaves where the drop is bigger for this hand than for the other.
2. **Strip.** The strongest left/right difference is often at the forehead or back of the head, possibly eye movement or vision towards the target, not the hand.
3. **No check.** The contrast measures the difference between hands, not the size of the drop. A person with a small but lopsided drop still points to the right hand.

## Results, subjects 1–11 (`step9_evaluate_demo03.py`)

| Method | Left | Right | Real L | Real R | Imag L | Imag R | Real | Imagery | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old | 59% | 82% | 82% | 91% | 36% | 73% | 86% | 55% | 70% (31/44) |
| **New** | **86%** | **86%** | **100%** | **91%** | **73%** | **82%** | **95%** | **77%** | **86% (38/44)** |
| Change (points) | +27 | +5 | +18 | 0 | +36 | +9 | +9 | +23 | +16 |

The old method gave "no hotspot" on 5 maps, the new one on none. On subjects 1–40 (see demo02), the new method goes from 68% to 86% overall and imagery left from 50% to 80%.

## Good examples

- **Steps 0–8, rule 1:** subject 1, imagery, left (default). The plain map points to C3 (wrong); the contrast points to C4.
- **Steps 5–6 (morphology, several pieces):** `8 imagery right` has two pieces, and opening removes 105 pixels.

## Limitations

- The method needs both the left and right map of the same person, and answers "which of these two is the left hand?", an easier question than labelling one map.
- Without a strength check, every map gets a hotspot, even a flat one.
- 11 subjects per group: one map changes a group by 9%.
