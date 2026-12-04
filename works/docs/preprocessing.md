# preprocessing/: clean the map and limit the search

The files run in this order. Each file holds one step.

| File | Input → output | Why |
| --- | --- | --- |
| `gaussian_blur.py` | Map → minus the head mean, Gaussian blur 7 × 7, NaN outside the head | Blue then means "lower than the rest of this head"; the blur removes pixel noise so the threshold finds one solid area |
| `central_strip.py` | `STRIP_AREA`: the head within ±0.30 of the C3–Cz–C4 line | The strongest left/right difference is often at the forehead or back of the head (eyes, vision), not the hand. The hotspot may only be inside the strip |
