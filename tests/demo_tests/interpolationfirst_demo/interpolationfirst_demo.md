# interpolationfirst_demo: every step as a picture, interpolation before contrast

Follows subject 1 through the pipeline with the image-formation order swapped: each hand's 19 ERD% values are **interpolated to their own 128 × 128 map first**, and the L/R contrast is then taken **pixel by pixel between the two images** (`hand map − mean of both maps`). Every step after that uses the real `works/` modules.

```bash
python tests/demo_tests/interpolationfirst_demo/interpolationfirst_demo.py   # pictures in tests/demo_tests/interpolationfirst_demo/output/
```

The thin-plate-spline interpolation is linear in its input values, so this order gives the same map as contrast-first (step 5 checks this: the largest difference is about 1e-14). The demo picks the clearest of subject 1's four maps: the correct one whose distances to C3 and C4 differ the most. At present that is **real movement, left hand**.

| Picture | Step |
|---|---|
| `step01_eeg_input.png` | 12 s of the 19-channel EEG around the first left-hand cue |
| `step02_beta_erd.png` | for both hands: the spectrum at the opposite C electrode, rest vs task, plus beta ERD% of all 19 channels |
| `step03_electrode_positions.png` | 3D cap positions → angle from the vertex → 2D flat head (0.72 ring, 0.8 map edge) |
| `step04_interpolation.png` | for each hand: 19 values → thin-plate-spline map → the same map as a 3D surface |
| `step05_lr_contrast.png` | left map − mean map = contrast map, and a check against contrast-first |
| `step06_gaussian_blur.png` | contrast map → minus head mean → 7 × 7 Gaussian blur |
| `step07_central_strip.png` | the C3 row ± 0.30 band |
| `step08_threshold.png` | histogram of the strip and the lowest-10% mask |
| `step09_morphology.png` | mask → close → open, and the kernel |
| `step10_region.png` | connected pieces and the largest one |
| `step11_centroid.png` | centroid from image moments |
| `step12_distance.png` | distances from the centroid to C3 and C4 |
| `step13_predict_hand.png` | the rule and the result |
| `step14_evaluate.png` | all four maps of subject 1 and how many are correct |
