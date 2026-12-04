# image_formation/: 19 values → scalp map

## lr_contrast.py

`contrast(values, key)`: 19 ERD% of this hand → this hand minus the person's mean of both hands (same condition). Many people drop at C3 for **both** hands, so a plain map almost always says "right hand". The contrast leaves only where the drop is bigger for this hand. Left contrast = −(right contrast), so the two maps of a person are mirror colours.

## interpolation.py

| Name | What it is |
| --- | --- |
| `AXIS`, `GX`, `GY` | Pixel coordinates from −1 to 1 (head units), nose up |
| `HEAD` | Mask of the head: radius `MASK_RADIUS` (0.9), the area the electrodes cover |
| `flatten(channels)` | 3D electrode positions (colin27 montage) → 2D, by angle from the top of the head |
| `XY` | 2D position of the 19 channels |
| `ELECTRODES` | 2D position of C3, Cz, C4 (used to measure and predict) |
| `make_map(values)` | 19 values → 128 × 128 map with a thin-plate spline. Pixel value = the value itself, not rescaled |
| `to_head(pixel)` | Pixel coordinates → head units |

Making a map is a weighted sum of the 19 values, so the map of a contrast equals the contrast of the maps. That is why `lr_contrast.py` works on the 19 values before the map is made.
