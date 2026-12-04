# interpolationfirst_steps: one picture per panel, interpolation before contrast

Every step of the `works/` pipeline drawn for one map, interpolation before contrast. Every panel is its own PNG.

```bash
python tests/demo_tests/interpolationfirst_steps/interpolationfirst_steps.py   # pictures in output/
```

Case: **subject 25, real, left hand**. A correctly predicted map that still has 2 pieces after morphology, both in light blue (mean about −2.5 % and −2.8 % ERD), with strong red at C3 (colour range about ±7 % after blur). The pieces are 238 px (on C4) and 91 px (between Cz and C4), so step 10 shows the largest piece being chosen.

Colours: yellow = selected pixels / hotspot, red line = mask after closing, grey = discarded piece, green = central strip, lime star = centroid.

| Step | Pictures |
|---|---|
| 1 EEG input | `step01` |
| 2 Beta ERD | `step02a-d`: spectrum and ERD bars, left then right hand |
| 3 Electrode positions | `step03a` 3D cap, `b` angle → radius, `c` flat head |
| 4 Interpolation | `step04a-c` left hand (points, map, surface), `d-f` right hand |
| 5 L/R contrast | `step05a` hand map, `b` mean map, `c` contrast, `d` check against contrast-first |
| 6 Gaussian blur | `step06a` contrast, `b` minus head mean, `c` blurred |
| 7 Central strip | `step07a` strip shaded, `b` strip only |
| 8 Threshold | `step08a` histogram, `b` mask |
| 9 Morphology | `step09a` mask, `b` after closing, `c` after opening, `d` kernel, `e` closing outline + opening fill |
| 10 Region | `step10a` both pieces, `b` largest region = hotspot |
| 11 Centroid | `step11a` moments, `b` centroid |
| 12 Distance | `step12` |
| 13 Predict hand | `step13a` nearer electrode, `b` rule |
| 14 Evaluate | `step14a-d`: subject 25's four maps |
