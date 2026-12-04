# demo02: Three logic changes for imagery left hand

On the old method, imagined left hand was right only 36% of the time (subjects 1–11). Most people show the beta drop at C3 for **both** hands, so a single map almost always says "right hand". demo02 tests three changes, one at a time, and draws each step.

Run from the repo root. Each script saves its figure in `tests/demo02_tests/output/` and opens it.

| Script | Shows |
| --- | --- |
| `pipeline_demo02.py [subject condition hand]` | The whole new method on one map, 10 steps |
| `rule1_contrast_demo02.py [subject]` | Rule 1: each map alone vs. each map minus the person's own mean |
| `rule2_strip_demo02.py [subject condition hand]` | Rule 2: searching the whole head vs. the central strip |
| `rule3_strength_demo02.py [subject condition hand]` | Rule 3: a correct hotspot thrown away by the −10% strength check |
| `accuracy_demo02.py` | Accuracy when the rules are added one at a time |

Without arguments, each rule script picks the first subject where that rule changes the answer. `common_demo02.py` holds the shared code. The map making and detection steps come from `works/`, unchanged. Laplacian is off.

## The three rules

1. **L/R contrast.** Subtract the person's mean of the left and right maps (same condition) before finding the hotspot. What is left is where the drop is *bigger for this hand than for the other one*. This removes the drop a person shows whatever the hand.
2. **Central strip.** Look for the hotspot only within ±0.30 head units of the C3–Cz–C4 line (C3 to Cz is about 0.45). Without it, the strongest left/right difference is often at the forehead or the back of the head, which may come from eye movement or vision towards the target, not from the hand.
3. **No strength check.** The −10% check asks for a large raw drop. The contrast map measures the *difference* between hands, so a person with a small but lopsided drop still points to the right hand. The check threw these answers away.

## Results, subjects 1–11 (44 maps, 11 per group)

| Version | Real L | Real R | Imagery L | Imagery R | Imagery | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| A. Old (plain map, whole head, strength check) | 82% | 91% | 36% | 73% | 55% | 70% (31/44) |
| B. + rule 1 | 73% | 55% | 45% | 82% | 64% | 64% (28/44) |
| C. + rule 2 | 91% | 73% | 64% | 55% | 59% | 70% (31/44) |
| **D. + rule 3 (new method)** | **100%** | **91%** | **73%** | **82%** | **77%** | **86% (38/44)** |
| Baseline: C3 vs C4 ERD%, no image | 64% | 64% | 36% | 82% | 59% | 61% (27/44) |
| Baseline + L/R contrast, no image | 91% | 91% | 73% | 73% | 73% | 82% (36/44) |

B and C alone are not better than A because the strength check (rule 3) still throws away 9–10 of the 44 maps as "no hotspot". The rules only work together.

### Check on 40 subjects

The same settings were part of a larger sweep on subjects 1–40: 12 EEG versions (band 13–30 / 8–30 / 8–13 Hz, task window 0.5–4 / 0.5–2.5 s, rest window 0.5–4 / 1.5–4 s) × image versions. To avoid picking a lucky setting, the method was chosen on subjects 1–20 and checked on 21–40:

| | Chosen on 1–20 | Checked on 21–40 | All 1–40 | Imagery L |
| --- | --- | --- | --- | --- |
| Old method | 69% | 68% | 68% (109/160) | 50% |
| New method (D) | 89% | 84% | 86% (138/160) | 80% |
| Baseline + L/R contrast | 88% | 90% | 89% (142/160) | 90% |

- **No effect:** Laplacian on/off, rest window starting at 1.5 s (to avoid the beta rebound).
- **Worse:** the mu band alone (8–13 Hz), and a strength check on the contrast map itself (−5%): 39%.
- **13–30 Hz** is as good as or better than 8–30 Hz once the contrast is used, so the EEG step stays as it is.

## Limitations

- **Needs both maps.** The method needs the left and right maps of the same person. The question becomes "which of these two maps is the left hand?", which is easier than labelling one map alone, so its accuracy cannot be compared directly with the old one.
- **Always finds a hotspot.** Without a strength check, every map gets a hotspot, even a flat one.
- **Not better than the plain C3 vs C4 contrast at guessing the hand** (86% vs 89% on 40 subjects). What the image step adds is *where* the hotspot is, which is the project's question (is it at C3?).
- **Small groups.** 11 subjects per group, so one map changes a group by 9%.
