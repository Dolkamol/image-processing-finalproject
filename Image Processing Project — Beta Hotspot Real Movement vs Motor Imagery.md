# Image Processing Project — Beta Hotspot: Real Movement vs Motor Imagery

Nov 24, 2026 · @Thus Pokabut

## At a glance

The project uses image processing on EEG scalp maps to find where beta power drops during real and imagined hand movement, and checks whether that spot is C3, the electrode the neurofeedback thesis trains.

| Item | Detail |
| --- | --- |
| Working title | Does Motor Imagery Hit the Same Target as Real Movement? Locating Beta-Suppression Hotspots on EEG Scalp Maps Using Image Processing |
| Class | Image Processing in Medicine (EGBI443 — to confirm) |
| Link to the thesis | Tests two design choices the beta-neurofeedback thesis assumes: C3 as the feedback electrode and kinesthetic motor imagery (KMI) as the task |
| Difficulty | Low to moderate: standard image steps (interpolation, blur, threshold, morphology, region centre); no time-frequency analysis needed |
| Format model | The example project "Pupil Detection and Eye Tracking": step-by-step pipeline slides, correct and incorrect examples, an accuracy table, limitations |

## Problem and motivation

The neurofeedback system only works if imagining a movement lowers beta power exactly where the electrode sits, and the thesis currently assumes this rather than tests it.

In the thesis, a participant imagines punching; if beta power at C3 falls below a threshold, the punch lands in the game. That chain needs two things to be true:

1. **Imagery works like real movement.** Imagined movement must lower beta, not only real movement. Imagery effects are known to be weaker and less consistent.
2. **The drop happens at C3.** If a person's drop sits nearby (for example toward FC3 or CP3), a fixed C3 electrode barely sees it.

If either fails, the feedback feels random to the participant, motivation falls, and the real-vs-sham comparison loses power. It is like placing a microphone in the wrong spot: the person sings, but the mic hears little.

The thesis committee is also likely to ask "why C3?" and "why imagery?". This project produces figures that answer both.

## Research question and objectives

**Question:** When people imagine a hand movement, does the beta-drop hotspot appear in the same place as during real movement, and is that place C3?

**Objectives**

1. Build an image-processing pipeline that turns EEG into scalp-map images and locates the beta-drop hotspot on each map.
2. Compare real and imagined hand movement on hotspot location, detection accuracy, and distance from C3 (the thesis feedback electrode).

**How "which hand?" fits in:** it is the scoring method, not the topic. A hotspot on the left side (near C3) should mean the right hand moved; on the right side (near C4), the left hand. Because the dataset says which hand was used, every map can be marked correct or incorrect, which gives an accuracy table like the example project's.

## Data

The main dataset is the PhysioNet EEG Motor Movement/Imagery Dataset, with Cho et al. 2017 as an independent check and the team's own pilot as a final demonstration.

| Role | Dataset | People | Electrodes | What it gives |
| --- | --- | --- | --- | --- |
| Main | [PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/) (Schalk, 2009) | 109 | 64, 10-10 system, 160 Hz, EDF+ | Real and imagined left/right fist in the same session. Runs 3, 7, 11 = real; runs 4, 8, 12 = imagined. T0 = rest, T1/T2 = left/right in those runs |
| Check | [Cho et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5493744) (GigaScience) | 52 | 64 | Left/right hand imagery (100–120 trials per class) plus 20 real-movement trials; also recorded noise such as jaw clenching |
| Optional | [Ofner et al. 2017](https://doi.org/10.1371/journal.pone.0182578) (BNCI Horizon) | 15 | 61 | Right-arm movements, real and imagined, on separate days |
| Demo | Team's own pilot (BrainMaster Discovery 24) | 1 | 24 | Shows the pipeline running on the thesis setup; the October pilot has no event markers |

To match the thesis setup, keep only the electrodes the BrainMaster records. Both public datasets load in Python through MOABB (PhysioNet also through `mne.datasets.eegbci`).

PhysioNet uses newer 10-10 names for four electrodes: T3/T4 = **T7/T8** and T5/T6 = **P7/P8**. The other 15 match (Fp1, Fp2, F7, F3, Fz, F4, F8, C3, Cz, C4, P3, Pz, P4, O1, O2). Each run file is about 2.5 MB, so 6 runs × 109 people ≈ 1.6 GB; 10–20 people are enough to build and test the pipeline.

One map per person per condition (trials averaged) gives about 109 × 4 = 436 maps from PhysioNet.

## Method

Each person's EEG becomes a scalp-map image, and a fixed chain of image-processing steps finds the hotspot on that image.

### Which value goes on the map (still open)

| Option | What it shows | Pros | Cons |
| --- | --- | --- | --- |
| ERD% | Average size of the beta drop, movement vs rest | Simple; the thesis already computes it for calibration | Ignores how consistent the drop is from trial to trial |
| Signed r² | How reliably beta separates movement trials from rest trials | Matches the neurofeedback's moment-to-moment decisions; standard for electrode choice in BCI2000 | Plain r² has no direction, so use signed r² to keep only drops |

Either way: threshold the numeric grid, never the coloured picture. Show the map with a two-colour scale (blue = drop) rather than jet, since jet is not ordered by brightness.

### Pipeline

1. **Band power per electrode:** beta power (13–30 Hz, FFT as in the thesis) for rest and for movement in each trial; reject trials with large artifacts; then ERD% (or signed r²) per electrode, with `n_trials` recorded for each map.
2. **Make the image:** interpolate the electrode values onto a 2D head grid (thin-plate or spherical spline); mask outside the head.
3. **Preprocess:** Gaussian blur to reduce noise. Do **not** rescale each map to −1…1: that makes weak imagery maps look as strong as real-movement maps and hides the main finding. Rescale only for display.
4. **Laplacian (on/off comparison, not a fixed step):** discrete Laplacian sharpening, the image version of the surface Laplacian the thesis uses. Always blur first. It sharpens the hotspot but adds strong artifacts at the rim.
5. **Threshold:** keep the strongest 10% of the drop inside a slightly shrunken head mask (the outer rim is unreliable). Compare with Otsu or a fixed ERD level.
6. **Clean up:** morphological close, then open.
7. **Find the hotspot:** largest connected region.
8. **Strength check:** the hotspot must reach a minimum drop (about −10% ERD, set from real-movement maps); otherwise report "no hotspot" and count it as a miss.
9. **Measure:** hotspot centre; side of the head with a dead zone around Cz set in electrode units (e.g. 0.3 of the C3–Cz distance); distance to C3 (or C4 for the left hand); Dice overlap between real and imagery hotspots.
10. **Visualise:** coloured hotspot on a grey head, with electrode C3 and the hotspot centre as two separate markers.

### Input options

| Option | Starts from | Pros | Cons |
| --- | --- | --- | --- |
| A (simplest) | `values.csv`: one ERD% value per electrode, from a ready-made MNE script | Fewest steps; numbers can be checked | The EEG step is not image processing (1 slide only) |
| B (more image processing) | Exported scalp-map PNGs | Whole project works on images | Needs a colour-to-value step: match each pixel's colour to the nearest colour in the colorbar, because jet colours are not ordered by brightness |

## Recheck notes

A review of the pipeline found two problems (already fixed above) and six points to watch when running real data.

| Issue | Why it matters | What to do |
| --- | --- | --- |
| Rescaling each map to −1…1 (fixed) | Weak imagery maps look as strong as real-movement maps | Threshold real ERD% values; rescale for display only |
| A percentile threshold always finds something (fixed) | Pure noise still gives a "hotspot" | Strength check: minimum drop of about −10% ERD |
| Top 10% makes every hotspot the same size | Size can't be compared; Dice is partly fixed in advance | Also try a fixed ERD level (e.g. below −15%) |
| Blur and Laplacian work against each other | Laplacian amplifies noise and rim artifacts | Keep it as an on/off test; blur first |
| Left/right orientation | A flip reverses every result | Check one real right-hand map: hotspot must land near C3 |
| Unreliable rim | Interpolation stretches edge values; jaw and temple muscle noise | Shrink the head mask for detection |
| Dead zone size | Must mean the same on every map | Set it in electrode units |
| Trial quality | Maps from few trials are unreliable | Reject artifact trials; report `n_trials` per map |

## Outputs and evaluation

Three numbers per condition answer the question: how often the hotspot lands on the correct side, how far it sits from the target electrode, and how much real and imagery hotspots overlap.

| Measure | How it is computed | What it answers |
| --- | --- | --- |
| Correct-side accuracy (%) | Hotspot side matches the hand used; "unclear" counts as wrong | Can the drop be found reliably? |
| Distance to target | Hotspot centre to C3 (right hand) or C4 (left hand), in electrode steps (C3 to Cz = 1 step) | Is C3 the right spot? |
| Overlap (Dice) | Shared area of the real and imagery hotspots for the same person, 0 to 1 | Does imagery hit the same place as real movement? |

The results table has four rows (real left, real right, imagery left, imagery right), like the example project's per-direction table.

**Slides that follow the example project's structure:** title → problem → objectives → pipeline overview → one slide per step with images → correct and incorrect examples → results table → limitations.

**Optional extra test:** run the pipeline with and without Laplacian sharpening and compare accuracy, which gives evidence for the thesis's choice of a Laplacian filter.

## Expected results and impact

Real movement should give clear hotspots near C3/C4; imagery should give weaker, wider hotspots, with more "unclear" and wrong-side maps. A clear gap between the two is a useful result, not a failure.

Ofner et al. 2017 point the same way: movement-vs-rest classification was 87% for real and 73% for imagined movements.

**Impact**

- **Thesis:** evidence for three design choices: C3 as the feedback electrode, imagery (KMI) as the task, and C4 as the control channel.
- **Data collection:** the pipeline can become a quick target check in calibration (System A). The pre-test button presses already provide real-movement data; adding a 1–2 minute imagery block would complete it. People with weak or off-target imagery can be coached or noted, instead of their result being read as "neurofeedback doesn't work".
- **Parkinson's, longer term:** patients' brains may differ from healthy ones, so a fixed C3 may fit them even less. A per-person target check is a step toward neurofeedback that works for them.

**One line for the slides:** Neurofeedback only works if the electrode sits where imagery changes the brain. This project builds an image-based tool to check that, and shows whether real and imagined movement hit the same target.

## Work so far

Example code and figures exist but have not been run by the team yet; a first r² map from real data has been thresholded into a hotspot mask.

| Item | Status | Notes |
| --- | --- | --- |
| Example scripts (`demo.py`, `steps.py`) | Drafted by Claude; not yet run by the team | Full pipeline on simulated ERD% maps for 19 electrodes, plus example figures. Numbers were chosen for illustration and must not be quoted |
| Add scripts to the team repo | To do | Download both scripts, put them in the repo, and run them once locally to check they work |
| System pipeline diagram | Drafted | Overview in the style of the example slides: input → image formation → preprocessing → hotspot detection → measurement → visualisation |
| Step-by-step example slides | Drafted (simulated) | Six slide-style figures from `steps.py`; rerun on real maps to get the real versions |
| Own r² map test | First try done | Original map → mask → inverted mask → coloured hotspot on a grey head, marked near C3 |
| EEG → `values.csv` script | Not started | Load PhysioNet runs, compute ERD% per electrode |
| Real dataset run | Not started | Replace the simulated maps with real per-electrode values |
| Work split | Done | In its own file (not repeated here) |

**Fixes from the r² test**

- Threshold the numeric r² grid, not the jet-coloured picture.
- Use signed r² so only beta drops count.
- Check the bright patch at the right edge near T4: likely interpolation at the rim or jaw/temple muscle noise.
- Mark electrode C3 and the hotspot centre separately. In the test map the hotspot looked slightly in front of C3 (toward FC3), worth checking on more data.

## Limitations

The maps are coarse, so hotspot positions should be reported at roughly electrode level, not as exact points.

- **Few electrodes:** with 19–24 electrodes, everything between them is filled in by interpolation. "Near C3, slightly toward CP3" is the right level of precision.
- **Edge effects:** values at the rim of the head are stretched by interpolation and are easily affected by muscle noise.
- **Weak imagery responders:** some people show almost no beta drop during imagery, so their maps have no real hotspot.
- **Different equipment:** public datasets use other caps and amplifiers than the BrainMaster setup, so results transfer only roughly.
- **Small own data:** the team's pilot is one person without event markers, so it can demonstrate the pipeline but cannot support conclusions.

## Timeline option: one day

A basic version fits in one day (about 8–9 hours for two people) if the scope is cut; the full version with all comparison tests takes 2–3 days.

| Hours | Work |
| --- | --- |
| 1 | Together: install MNE, download 10–20 people, check labels and channel names |
| 2–3 | Run and fix the EEG → `values.csv` script; adapt `demo.py` to read it; build the slide template |
| 4 | Download the rest of the 109 people; first real maps; check they look sensible |
| 5–6 | One comparison test (Laplacian on vs off); results table; pick correct and incorrect examples |
| 7–8 | Together: figures into slides; write limitations |
| 9 | Rehearse |

**Cuts for one day:** ERD% only (signed r² as future work); one comparison test; skip Cho 2017 and the team's pilot; start from `values.csv`, not PNGs.

**Main risks:** download speed (use 20–30 people if slow); first-time MNE setup (install the night before); unclear results, which usually mean a wrong time window or wrong labels.

## Open decisions and next steps

Three choices need to be made before running on real data.

**Decisions**

- [ ] Map value: ERD% or signed r²
- [ ] Datasets: PhysioNet alone, or PhysioNet plus Cho 2017 as a check
- [ ] Electrodes: all 64, or only those the BrainMaster records (19–24)

**Next steps**

1. Load PhysioNet with MOABB or `mne.datasets.eegbci`; split runs into real and imagery; label left and right.
2. Compute per-electrode values and make one averaged map per person per condition.
3. Run the pipeline on all maps; build the results table.
4. Pick correct and incorrect examples for the slides.
5. Optional: repeat on Cho 2017; run on the team's pilot as a demonstration.
6. Build the slides in the example project's format.

## References

No published paper applies this exact pipeline (threshold, morphology, region analysis) to scalp maps to compare real and imagined movement; each step has its own source. Quartiles are the journals' usual standing and must be checked on SJR or JCR before citing.

| Purpose | Reference | Use in this project |
| --- | --- | --- |
| Main question | [Miller et al. 2010, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC2840149) (Q1) | Imagery activity has the same spatial layout as movement at about 25% of the size; feedback strengthens it. Also the published version of the overlap measure. ECoG, not scalp EEG |
| Closest earlier study | [McFarland et al. 2000, Brain Topography](https://doi.org/10.1023/A:1023437823106) (likely Q2) | Compared scalp topographies of real and imagined hand movement; beta peaked near the vertex (Cz) |
| Why the target matters | [Hänselmann et al. 2015, J NeuroEng Rehabil](https://pmc.ncbi.nlm.nih.gov/articles/PMC4547425) (Q1) | Imagery modulation centre sat about 1.6 cm from the hand area; better placement gave better BCI control. Uses centre of gravity, like the centroid step |
| Imagery type | Neuper et al. 2005, Cognitive Brain Research (journal discontinued) | Kinesthetic imagery focuses near the hand area; visual imagery shows no clear pattern. Supports KMI |
| ERD/ERS method | Pfurtscheller & Lopes da Silva 1999, Clinical Neurophysiology (Q1) | Standard reference for ERD% |
| Interpolation and Laplacian | Perrin et al. 1989, Electroencephalogr Clin Neurophysiol | Spherical splines for scalp maps and current density |
| Left/right index | [Kim et al. 2016, J NeuroEng Rehabil](https://jneuroengrehab.biomedcentral.com/track/pdf/10.1186/s12984-016-0120-2) (Q1) | Laterality coefficients and topography of beta power in stroke patients; a second way to decide the side |
| Region statistics | [Maris & Oostenveld 2007, J Neurosci Methods](https://pubmed.ncbi.nlm.nih.gov/17517438/) | Cluster-based test that keeps the largest cluster; upgrade path for the strength check |
| Dataset | [Schalk et al., PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/) | Data source |
| Image-processing classics | Otsu 1979 (IEEE Trans SMC); Dice 1945 (Ecology); Serra 1982 (Mathematical Morphology); Gonzalez & Woods (Digital Image Processing) | Threshold, overlap, morphology, filters; details to verify before citing |

**Read first:** Miller 2010, McFarland 2000, Hänselmann 2015.

**Gap for the slides:** earlier work measured hotspot location with centre of gravity (Hänselmann 2015) or spatial overlap (Miller 2010), or tested regions statistically (Maris & Oostenveld 2007). None applied a standard image-processing pipeline to scalp maps to compare real movement with imagery at the neurofeedback electrode (C3).
