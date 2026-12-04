# EGBI443 Image Processing Project – Beta Hotspot: Real Movement vs Motor Imagery

Class project for **EGBI443 Image Processing in Medicine**.

The project uses image processing on EEG scalp maps to find where beta power drops during real and imagined hand movement, and checks whether that spot is **C3**, the electrode our neurofeedback thesis trains.

**Working title:** Does Motor Imagery Hit the Same Target as Real Movement? Locating Beta-Suppression Hotspots on EEG Scalp Maps Using Image Processing

## Problem and motivation

In the thesis, a participant imagines punching. If beta power at C3 falls below a threshold, the punch lands in the game. This needs two things to be true, and the thesis currently assumes both:

1. **Imagery works like real movement.** Imagined movement must lower beta too, although its effects are known to be weaker and less consistent.
2. **The drop happens at C3.** If a person's drop sits nearby (for example toward FC3 or CP3), a fixed C3 electrode barely sees it.

If either fails, the feedback feels random to the participant, motivation falls, and the real-vs-sham comparison loses power. The project tests two thesis design choices: C3 as the feedback electrode and kinesthetic motor imagery (KMI) as the task.

## Research question and objectives

**Question:** When people imagine a hand movement, does the beta-drop hotspot appear in the same place as during real movement, and is that place C3?

**Objectives**

1. Build an image-processing pipeline that turns EEG into scalp-map images and locates the beta-drop hotspot on each map.
2. Compare real and imagined hand movement on hotspot location, detection accuracy, and distance from C3.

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
  A1  T3   [C3]  Cz   C4   T4  A2
       T5   P3   Pz   P4   T6
              O1   O2
          Back

  [C3] = left motor cortex → right hand
```

## Data

| Role | Dataset | People | Electrodes | What it gives |
| --- | --- | --- | --- | --- |
| Main | [PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk, 2009) | 109 | 64, 10-10 system, 160 Hz, EDF+ | Real and imagined left/right fist in the same session |
| Check | [Cho et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5493744) | 52 | 64 | Left/right hand imagery (100–120 trials per class) plus 20 real-movement trials, and recorded noise such as jaw clenching |
| Optional | [Ofner et al. 2017](https://doi.org/10.1371/journal.pone.0182578) | 15 | 61 | Right-arm movements, real and imagined, on separate days |
| Demo | Team's own pilot (BrainMaster Discovery 24) | 1 | 24 | Shows the pipeline on the thesis setup; the October pilot has no event markers |

- **PhysioNet runs:** 3, 7, 11 = real; 4, 8, 12 = imagined. In these runs, T0 = rest, T1 = left fist, T2 = right fist.
- **Electrodes:** to match the thesis setup, the plan is to keep only the electrodes the BrainMaster records (still to be confirmed). PhysioNet uses the newer names **T7/T8** for T3/T4 and **P7/P8** for T5/T6; the other 15 of the 19 names match.
- **Size:** each run file is about 2.5 MB, so 6 runs × 109 people ≈ 1.6 GB. 10–20 people are enough to build and test the pipeline.
- **Maps:** one per person per condition (trials averaged), about 109 × 4 = 436 from PhysioNet.
- **Loading:** PhysioNet loads through `mne.datasets.eegbci` or MOABB; Cho 2017 loads through MOABB. Local `.edf` files are excluded by `.gitignore` because they are large, so get them separately and put them in the repo root.

## Method

Each person's EEG becomes a scalp-map image (one per person × real/imagery × hand, trials averaged). A fixed chain of image-processing steps finds the beta-drop hotspot on that image, and the side of the hotspot predicts the hand: left side (C3) = right hand, right side (C4) = left hand.

### Run

```bash
python works/run_all.py     # whole pipeline: table in the terminal, results.csv and figures in works/output/
python works/check.py       # self-check on fake values with a known answer
```

All settings are in `works/config.py`. Each file and folder is explained in [`works/docs/`](works/docs/README.md). [`tests/demo_tests/interpolationfirst_steps/`](tests/demo_tests/interpolationfirst_steps/interpolationfirst_steps.md) draws one picture per step for one map:

```bash
python tests/demo_tests/interpolationfirst_steps/interpolationfirst_steps.py   # pictures in tests/demo_tests/interpolationfirst_steps/output/
```

### Pipeline

| Step | File | What it does |
| --- | --- | --- |
| 1. EEG → ERD% | `works/signal_processing/` (`eeg_input.py`, `beta_erd.py`) | PhysioNet runs 3, 7, 11 (real) and 4, 8, 12 (imagery); 19 BrainMaster electrodes; common average reference; beta power (13–30 Hz) in 0.5–4 s epochs; ERD% = (task − rest) / rest × 100 against T0 rest; left and right trials averaged separately |
| 2. Scalp image | `works/image_formation/interpolation.py` | 2D projection of the electrodes → thin-plate spline onto a 128 × 128 grid for each hand, not rescaled |
| 3. L/R contrast | `works/image_formation/lr_contrast.py` | This hand's map minus the mean map of both hands (same person, same condition), pixel by pixel |
| 4. Smooth | `works/preprocessing/gaussian_blur.py` | Subtract the head mean → Gaussian blur 7 × 7 → head mask (radius 0.9) |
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

Score: target contrast = mean value in a disk (r = 0.2) around the target electrode minus the rest of the head. More negative = clearer hotspot at the target.

| Setting | Tested | Result | Chosen |
| --- | --- | --- | --- |
| Interpolation | linear / cubic / spline | same hotspot locations; linear/cubic add triangle edges | spline |
| Gaussian blur | 3 / 7 / 15 | almost no change | 7 |
| Laplacian | 0 / 0.3 / 0.6 | on and off gave the same accuracy (first pipeline, subjects 1–15) | off |
| Mask radius | 1.0 / 0.9 | small change; 0.9 = area the electrodes cover | 0.9 |
| Subtract mean | off / on | removes whole-head drops (S004, S005, S010) | on |

Maps are not scaled to −1…1: scaling makes weak imagery maps look as strong as real-movement maps and does not move a lowest-10% hotspot.

### Which value goes on the map (still open)

| Option | What it shows | Pros | Cons |
| --- | --- | --- | --- |
| ERD% (used now) | Average size of the beta drop, movement vs rest | Simple; the thesis already computes it for calibration | Ignores how consistent the drop is from trial to trial |
| Signed r² | How reliably beta separates movement trials from rest trials | Matches the neurofeedback's moment-to-moment decisions; standard for electrode choice in BCI2000 | Plain r² has no direction, so the signed version is needed to keep only drops |

Either way, threshold the numeric grid, never the coloured picture. Show the map with a two-colour scale (blue = drop) rather than jet, since jet is not ordered by brightness.

## Results

PhysioNet subjects 1–10, 40 maps (10 per group). Accuracy = correct predictions of the hand (`python works/run_all.py`).

| Real L | Real R | Imagery L | Imagery R | Real | Imagery | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| 100% (10/10) | 100% (10/10) | 80% (8/10) | 90% (9/10) | **100% (20/20)** | **85% (17/20)** | **92% (37/40)** |

Wrong maps: S003 imagery right, S005 imagery left, S009 imagery left. All three are imagery.

How it compares with earlier versions:

| Version | Subjects | Real | Imagery | Overall |
| --- | --- | --- | --- | --- |
| First pipeline: plain map, whole head, strength check | 1–15 | 80% | 63% | 72% (43/60) |
| Baseline: C3 vs C4 ERD%, no image | 1–15 | 67% | 67% | 67% (40/60) |
| Current method | 1–11 | 95% | 77% | 86% (38/44) |
| Current method | 1–40 | 88% | 85% | 86% (138/160) |
| Current method, from PNG pictures | 1–40 | 88% | 85% | 86% (138/160), same answer as numbers on 160/160 |

- **Real movement:** 20/20 correct on subjects 1–10.
- **Imagery:** 17/20 (85%). By chance (50%), 17 or more of 20 happens about 0.1% of the time. Imagery points the same way as real movement, with weaker contrasts.
- **The contrast is what made the difference:** on subjects 1–11, imagery left went from 36% (old) to 73% (new), because the plain map almost always said "right hand".

### Limitations

- 10 people, one averaged map each per condition, so one map changes a group by 10%.
- The method needs both the left and right map of the same person, and answers "which of these two is the left hand?", an easier question than labelling one map alone.
- Without a strength check, every map gets a hotspot, even a flat one.
- The largest region is chosen by area, not strength.
- Not done yet: artifact rejection and `n_trials` per map, and Dice overlap between real and imagery hotspots.

## Repository layout

```
works/                                     the pipeline (run_all.py, check.py, config.py, one folder per step)
works/docs/                                one page per folder
tests/demo_tests/interpolationfirst_steps/ one picture per step for one map (subject 25, real, left hand)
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
