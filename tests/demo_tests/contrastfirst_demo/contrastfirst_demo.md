# contrastfirst_demo: every step of works/ as a picture

Follows subject 1 through the `works/` pipeline (L/R contrast first, then interpolation) and saves one picture per step. It imports the real `works/` modules, so the pictures show exactly what the pipeline computes.

```bash
python tests/demo_tests/contrastfirst_demo/contrastfirst_demo.py   # pictures in tests/demo_tests/contrastfirst_demo/output/
```

The demo picks the clearest of subject 1's four maps: the correct one whose distances to C3 and C4 differ the most. Right now that is **real movement, left hand** (C4 0.58 steps, C3 2.59 steps).

| Picture | Step |
|---|---|
| `step01_eeg_input.png` | 12 s of the 19-channel EEG around the first left-hand cue |
| `step02_beta_erd.png` | spectrum at C4, rest vs task, plus beta ERD% of all 19 channels |
| `step03_lr_contrast.png` | left-hand ERD%, mean of both hands, contrast; contrast on the head |
| `step04_interpolation.png` | 19 points → 128 × 128 map; check that interpolating first gives the same map |
| `step05_gaussian_blur.png` | map → minus head mean → 7 × 7 Gaussian blur |
| `step06_central_strip.png` | the C3 row ± 0.30 band |
| `step07_threshold.png` | histogram of the strip and the lowest-10% mask |
| `step08_morphology.png` | mask → close → open, and the kernel |
| `step09_region.png` | connected pieces and the largest one |
| `step10_centroid.png` | centroid from image moments |
| `step11_distance.png` | distances from the centroid to C3 and C4 |
| `step12_predict_hand.png` | the rule and the result |
| `step13_evaluate.png` | all four maps of subject 1 and how many are correct |
