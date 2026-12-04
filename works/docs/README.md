# works/: overview

`works/` finds the beta-drop hotspot on each EEG scalp map and uses its position to predict which hand moved. The method is "L/R contrast, central strip, no strength check".

Run from the repo root:

```bash
python works/run_all.py   # whole pipeline: terminal table, results.csv and figures in works/output/
python works/check.py     # self-check on fake values with a known answer (no EEG needed)
```

## Flow

```
EEG (PhysioNet) ─ signal_processing/ ─> eeg_input → beta_erd: 19 ERD% values per subject × condition × hand
   ─ image_formation/ ─> interpolation (128 × 128 map per hand) → lr_contrast (this hand's map minus the mean map of both hands)
   ─ preprocessing/ ─> gaussian_blur → central_strip
   ─ hotspot_detection/ ─> threshold (lowest 10%) → morphology (close/open) → region (largest piece = hotspot)
   ─ measurement/ ─> centroid → distance to C3 / Cz / C4
   ─ predict_hand/ ─> nearer C3 = right hand, nearer C4 = left hand
   ─ evaluate/ ─> terminal, results.csv, figures
```

## Files and folders

| Path | What it is | Docs |
| --- | --- | --- |
| `config.py` | Every setting: subjects, EEG band and epoch, map size, blur, strip, threshold %, kernel | below |
| `run_all.py` | Runs the whole chain on every map and writes the output | below |
| `check.py` | Fake values with a known answer; fails loudly if a step breaks the logic | below |
| `signal_processing/` | EEG input → beta ERD% per electrode | [signal_processing.md](signal_processing.md) |
| `image_formation/` | Interpolation to a scalp map, L/R contrast | [image_formation.md](image_formation.md) |
| `preprocessing/` | Gaussian blur, central strip | [preprocessing.md](preprocessing.md) |
| `hotspot_detection/` | Threshold, morphology, region | [hotspot_detection.md](hotspot_detection.md) |
| `measurement/` | Centroid and distances | [measurement.md](measurement.md) |
| `predict_hand/` | Distances → hand | [predict_hand.md](predict_hand.md) |
| `evaluate/` | Accuracy, terminal print, CSV, figures | [evaluate.md](evaluate.md) |
| `output/` | Results of the last run (rebuilt every run) | below |
| `docs/` | These files | |

### config.py

| Setting | Value | Meaning |
| --- | --- | --- |
| `SUBJECTS` | 1–50 | PhysioNet subjects |
| `RUNS` | real 3, 7, 11; imagery 4, 8, 12 | Runs per condition |
| `BAND`, `EPOCH` | 13–30 Hz, 0.5–4 s | Beta band, time window after the cue |
| `CHANNELS` | 19 | The BrainMaster electrodes |
| `SIZE`, `MASK_RADIUS` | 128, 0.8 | Map size in pixels, radius of the head mask |
| `HEAD_RADIUS` | 0.8 | Radius of the head outline drawn in the figures |
| `BLUR` | 7 | Gaussian kernel (pixels) |
| `STRIP` | 0.30 | Half-width of the central strip (C3 to Cz is about 0.36) |
| `TOP_PERCENT` | 10 | Share of the strip kept by the threshold |
| `KERNEL_FRACTION` | 0.06 | Morphology kernel, as a share of the head diameter (7 px) |

### run_all.py

`detect(map)` does gaussian blur → threshold → close/open → largest region → centroid. `main()` loads the ERD% values, makes the map of every subject × condition × hand, takes the contrast of each against the mean map of both hands, runs `detect`, measures, predicts, then prints and saves everything.

### check.py

Two fake people:
1. Drop at C4 for the left hand and at C3 for the right hand. Both must be predicted correctly.
2. Drop at C3 for **both** hands, bigger for the right hand. A plain map would say "right" for both. The contrast must still get both right.

### output/

| File | Content |
| --- | --- |
| `people/S001.png` … | One figure per person: real L, real R, imagery L, imagery R, each with its colour bar |
| `all_people.png` | Every person side by side: 4 rows (real L, real R, imagery L, imagery R) × one column per subject, with the score per row |
| `accuracy.png` | % correct per group (real L, real R, imag L, imag R), per condition, and overall |
| `results.csv` | One row per map: subject, condition, hand, predicted, correct, centroid x/y, distance to C3/Cz/C4 |
| `values.csv` | Cache of the ERD% values (recomputed only when `SUBJECTS` changes) |

How to read a map: nose up; blue = drops more for this hand than for the other; green dashes = central strip; yellow = hotspot; star = centroid; orange dot = C3 (right hand), white = Cz, violet = C4 (left hand). The title is red when the prediction is wrong.

The terminal shows the same information: one line per map (true hand → predicted, distances to C3 and C4), then the accuracy table.
