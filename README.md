# EGBI443 Image Processing Project – Beta Hotspot: Real Movement vs Motor Imagery

Class project for **EGBI443 Image Processing in Medicine**.

**Authors:** Dolkamol Dechasilarak and Thus Pokabut, Department of Biomedical Engineering, Faculty of Engineering, Mahidol University
**Instructor:** Asst. Prof. Dr. Panrasee Ritthipravat

The project uses image processing on EEG scalp maps to find where beta power drops during real and imagined hand movement, and checks whether that spot is **C3**, the electrode our neurofeedback thesis trains.

**Title:** Automated Detection of Beta-ERD Hotspots on EEG Topographic Maps for Real and Imagined Hand Movements

## Problem and motivation

In the thesis, a participant imagines punching. If beta power at C3 falls below a threshold, the punch lands in the game. This needs two things to be true, and the thesis currently assumes both:

1. **Imagery works like real movement.** Imagined movement must lower beta too, although its effects are known to be weaker and less consistent.
2. **The drop happens at C3.** If a person's drop sits nearby (for example toward FC3 or CP3), a fixed C3 electrode barely sees it.

If either fails, the feedback feels random to the participant, motivation falls, and the real-vs-sham comparison loses power. The project tests two thesis design choices: C3 as the feedback electrode and kinesthetic motor imagery (KMI) as the task.

## Research question and objectives

**Question:** How accurately can hand-specific beta-ERD hotspots extracted via image processing predict real and imagined hand movements, and how closely do motor-imagery hotspot locations align with real-movement hotspots around C3 and C4?

**Objectives**

1. Build an image-processing system that converts EEG recordings into scalp-map images and locates the beta-drop hotspot on each map.
2. Evaluate how the image-processing choices (interpolation method, Gaussian smoothing, threshold method and decision rule) affect the detected hotspot and the accuracy of predicting the hand.
3. Compare real and imagined movement in terms of hotspot location.

**Scoring:** "which hand?" is the scoring method, not the topic. A hotspot on the left side (near C3) should mean the right hand moved, and on the right side (near C4) the left hand. The dataset says which hand was used, so every map can be marked correct or incorrect.

## What is %ERD?

Event-related desynchronization (ERD) is a drop in band power during a task or event, measured against a resting baseline. This project uses the **beta band (13–30 Hz)**.

```
%ERD = (P_event - P_baseline) / P_baseline × 100
```

- `P_baseline` is the band power during the reference (rest) period
- `P_event` is the band power during the task/event period
- A negative value means desynchronization (ERD), and a positive value means synchronization (ERS)

## Why C3?

The data include left- and right-hand movement, real and imagined. The thesis trains **C3**, the electrode expected to reflect the **right hand**; **C4** is its counterpart for the left hand.

- Movement is controlled by the **primary motor cortex**, which runs across the top of the head like a band (the precentral gyrus).
- Each side of the brain controls the **opposite** side of the body (contralateral control): the left motor cortex moves the right hand, and the right motor cortex moves the left hand.
- In the international 10-20 electrode system, the "C" (central) electrodes sit over the motor cortex:
  - **C3** is over the **left** motor cortex, in the hand area, so it reflects the **right hand**
  - **C4** is over the **right** motor cortex, so it reflects the **left hand**
  - **Cz** is at the midline, over the area for the feet and legs
- When a person moves or imagines moving their right hand, the mu (8–13 Hz) and beta (13–30 Hz) rhythms over the left motor cortex decrease. That decrease is the ERD, so it is expected near **C3**; this project tests that expectation.

```
          Front (nose)
              Fp1  Fp2
       F7   F3   Fz   F4   F8
       T7  [C3]  Cz   C4   T8
       P7   P3   Pz   P4   P8
              O1   O2
          Back

  [C3] = left motor cortex → right hand
```

## Data

| Dataset | People used | Electrodes | What it gives |
| --- | --- | --- | --- |
| [PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk et al., 2004; Goldberger et al., 2000) | Subjects 1–50 (of 109) | 64 recorded (10-10 system, 160 Hz, EDF+); 19 used | Real and imagined left/right fist in the same session |

- **Runs:** 3, 7, 11 = real movement; 4, 8, 12 = imagery. In these runs, T0 = rest, T1 = left fist, T2 = right fist.
- **Electrodes:** only the 19 electrodes that our BrainMaster amplifier records: Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2. PhysioNet uses the newer names **T7/T8** for T3/T4 and **P7/P8** for T5/T6.
- **Maps:** one per person × condition × hand (trials averaged): 50 × 2 × 2 = 200 maps.
- **Loading:** `mne.datasets.eegbci` downloads the files on the first run (about 2.4 MB per run file, so about 0.7 GB for 50 subjects) and keeps them in `~/mne_data`.

## Method

Each person's EEG becomes a scalp-map image (one per person × real/imagery × hand, trials averaged). A fixed chain of image-processing steps finds the beta-drop hotspot on that image, and the side of the hotspot predicts the hand: left side (C3) = right hand, right side (C4) = left hand.

### Run

```bash
python works/run_all.py     # whole pipeline: table in the terminal, results.csv and figures in works/output/
python works/check.py       # self-check on fake values with a known answer
```

All settings are in `works/config.py`. Each file and folder is explained in [`works/docs/`](works/docs/README.md). [`tests/demo_tests/demo.md`](tests/demo_tests/demo.md) draws one picture per step for one map:

```bash
python tests/demo_tests/demo.py   # pictures in tests/demo_tests/output/
```

### Pipeline

| Step | File | What it does |
| --- | --- | --- |
| 1. EEG → ERD% | `works/signal_processing/` (`eeg_input.py`, `beta_erd.py`) | PhysioNet runs 3, 7, 11 (real) and 4, 8, 12 (imagery); 19 BrainMaster electrodes; common average reference; beta power (13–30 Hz) in 0.5–4 s epochs; ERD% = (task − rest) / rest × 100 against T0 rest; left and right trials averaged separately |
| 2. Scalp image | `works/image_formation/interpolation.py` | 2D projection of the electrodes (centred on the Fpz–T7–Oz–T8 ring) → thin-plate spline onto a 128 × 128 grid for each hand, not rescaled |
| 3. L/R contrast | `works/image_formation/lr_contrast.py` | This hand's map minus the mean map of both hands (same person, same condition), pixel by pixel |
| 4. Smooth | `works/preprocessing/gaussian_blur.py` | Subtract the head mean → Gaussian blur 7 × 7 → head mask (radius 0.8) |
| 5. Central strip | `works/preprocessing/central_strip.py` | Search only within ±0.30 of the C3–Cz–C4 line |
| 6. Threshold | `works/hotspot_detection/threshold.py` | Lowest 10% of the strip |
| 7. Morphology | `works/hotspot_detection/morphology.py` | Close then open, elliptical kernel 6% of the head diameter (7 px) |
| 8. Region | `works/hotspot_detection/region.py` | Largest connected piece = hotspot. No strength check |
| 9. Measure | `works/measurement/` (`centroid.py`, `distance.py`) | Centroid; distance to C3, Cz, C4 in electrode steps (C3–Cz = 1) |
| 10. Predict | `works/predict_hand/nearest.py` | Nearer C3 = right hand, nearer C4 = left hand |
| 11. Evaluate | `works/evaluate/` | Terminal table, `results.csv`, one figure per person, all people side by side, accuracy figure |

Why steps 3, 5 and 8 changed from the first pipeline:
1. **Contrast.** Many people drop at C3 for both hands, so a single map almost always said "right hand". Subtracting the person's mean leaves where the drop is bigger for this hand.
2. **Strip.** The strongest left/right difference was often at the forehead or back of the head (eyes, vision), not the hand.
3. **No strength check.** The contrast measures the difference between hands, not the size of the drop, so the −10% check threw away good answers.

### Output (`works/output/`)

| File | Content |
| --- | --- |
| `people/S001.png` … | One figure per person: real L, real R, imagery L, imagery R |
| `all_people.png` | Every person side by side (4 rows × one column per subject) |
| `accuracy.png` | % correct per group, per condition and overall |
| `results.csv` | One row per map: predicted hand, correct, centroid, distance to C3/Cz/C4 |

### Settings of the image

Each setting was changed one at a time in the final pipeline, on subjects 1–50 (200 maps). The result is correct predictions out of 200. Every other setting stays at its chosen value.

| Setting | Tested (correct / 200) | Chosen | Why |
| --- | --- | --- | --- |
| Interpolation | linear 167 / cubic 172 / spline 170 | spline | Cubic is 2 maps higher (within noise). Linear and cubic only cover the area inside the outer electrodes and add triangle edges; the spline is smooth everywhere |
| Gaussian blur | 3 → 170 / 7 → 170 / 15 → 171 | 7 | Almost no change |
| Laplacian sharpening (img − k · Laplacian) | 0 → 170 / 0.3 → 170 / 0.6 → 169 | off | No gain |
| Mask radius | 1.0 → 159 / 0.9 → 166 / 0.8 → 170 | 0.8 | Keeps only the area the electrodes cover (electrodes re-centred, outer ring at 0.72) |
| Subtract head mean | off 170 / on 170 | on | A percentile threshold ignores a constant shift, so the hotspot is the same; subtracting it only centres the colours on 0 |

Maps are not scaled to −1…1: scaling makes weak imagery maps look as strong as real-movement maps and does not move a lowest-10% hotspot.

## Results

PhysioNet subjects 1–50, 200 maps (50 per group). Accuracy = correct predictions of the hand (`python works/run_all.py`).

| Left | Right | Real L | Real R | Imagery L | Imagery R | Real | Imagery | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 84% (84/100) | 86% (86/100) | 88% (44/50) | 88% (44/50) | 80% (40/50) | 84% (42/50) | **88% (88/100)** | **82% (82/100)** | **85% (170/200)** |

- **Real movement:** 88/100 correct. **Imagery:** 82/100. Both are far above chance (50%; p < 0.001, binomial test).
- **No hand bias:** left 84% and right 86%.
- **Wrong maps:** 30 of 200 (12 real, 18 imagery). One map (S010 imagery right) gave no hotspot.
- **Hotspot location** (`results.csv`, distance from the centroid to the expected electrode: C3 for the right hand, C4 for the left; 1 step = C3–Cz):

| | Median distance | Mean distance | Within 1 step |
| --- | --- | --- | --- |
| Real movement | 0.67 steps | 0.81 steps | 84/100 |
| Imagery | 0.77 steps | 0.94 steps | 76/99 |

For the same person and hand, the real and imagery centroids were a median of 0.82 steps apart (59 of 99 pairs within 1 step), and both conditions predicted the same hand in 80 of 100 pairs.

### Version table: first pipeline vs final

Each change added one at a time, on the same 50 subjects and the same code. "No hotspot" counts as wrong.

| Version | Left | Right | Real | Imagery | Overall | No hotspot |
| --- | --- | --- | --- | --- | --- | --- |
| A. First pipeline: plain map, whole head, strength check (mean ERD% in the hotspot ≤ −10) | 63% | 77% | 76% | 64% | 70% (140/200) | 9 |
| B. A + left/right contrast | 70% | 67% | 73% | 64% | 68% (137/200) | 44 |
| C. B + central strip | 74% | 71% | 82% | 63% | 72% (145/200) | 38 |
| **D. C without the strength check (final)** | **84%** | **86%** | **88%** | **82%** | **85% (170/200)** | **1** |
| No image: C3 vs C4 ERD% | 64% | 81% | 75% | 70% | 72% (145/200) | 0 |
| No image: C3 vs C4 after the contrast | 90% | 90% | 90% | 90% | 90% (180/200) | 0 |

- **A is biased towards "right hand"** (left 63% vs right 77%; imagery left 50%): many people drop at C3 for both hands.
- **B and C alone do not help much,** because the strength check rejects many contrast maps as "no hotspot" (44 and 38): the contrast shows a difference between hands, so the raw drop in its hotspot is often weaker than −10%.
- **D (final)** keeps the contrast and the strip and drops the check: 85%, no hand bias, 1 map without a hotspot.
- **No image after the contrast (90%)** is slightly more accurate than the image method (85%). Its left and right maps are exact opposites, so each person's pair is always both right or both wrong. The image steps add **where** the drop is (centroid, distance to C3), not a higher accuracy.

### Limitations

- 50 people, one averaged map per person, condition and hand, so one map changes a group of 50 by 2%.
- No held-out data: the pipeline changes and settings were chosen on the same subjects 1–50 that are scored, so 85% is likely a little optimistic.
- PhysioNet is not the thesis setup: healthy volunteers, a 64-electrode cap of which 19 are kept, re-referenced to their own average. Our BrainMaster recordings may behave differently. The PhysioNet imagery instruction also does not say whether imagery was kinesthetic (KMI) or visual.
- No artifact rejection: trials with eye blinks, eye movements or jaw clenching are averaged in. `n_trials` per map is not recorded.
- 19 electrodes only: values between electrodes are interpolated, so a hotspot can only be located at the scale of electrode positions.
- The hotspot is found on the contrast map, so it marks where the drop is **bigger for this hand than for the other**, not where the raw drop is deepest. Distance to C3 is measured on this relative map.
- The contrast needs both the left and right map of the same person, and answers "which of these two is the left hand?", an easier question than labelling one map alone.
- The central strip removes frontal and posterior artifacts, but a real hotspot outside the strip cannot be found.
- Without a strength check, almost every map gets a hotspot, even a flat one. The only exception is S010 imagery R: its lowest 10% is in thin pieces that the opening removes.
- The largest region is chosen by area, not strength.
- Not done yet: Dice overlap between real and imagery hotspots.

## Repository layout

```
works/                                     the pipeline (run_all.py, check.py, config.py, one folder per step)
works/docs/                                one page per folder
tests/demo_tests/demo.py                   one picture per step for one map (subject 25, real, left hand)
requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```
