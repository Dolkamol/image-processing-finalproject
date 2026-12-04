# image_formation/: 19 values → scalp map

## interpolation.py

| Name | What it is |
| --- | --- |
| `AXIS`, `GX`, `GY` | Pixel coordinates from −1 to 1 (head units), nose up |
| `HEAD` | Mask of the head: radius `MASK_RADIUS` (0.8), the area the electrodes cover |
| `flatten(channels)` | 3D electrode positions (colin27 montage), centred on the Fpz–T7–Oz–T8 ring → 2D, by angle from the top of the head |
| `XY` | 2D position of the 19 channels |
| `ELECTRODES` | 2D position of C3, Cz, C4 (used to measure and predict) |
| `make_map(values)` | 19 values → 128 × 128 map with a thin-plate spline. Pixel value = the value itself, not rescaled |
| `to_head(pixel)` | Pixel coordinates → head units |

## lr_contrast.py

`contrast(maps, hand)`: `maps` holds the left and right map of one person and condition → this hand's map minus the mean map of both hands, pixel by pixel. Many people drop at C3 for **both** hands, so a plain map almost always says "right hand". The contrast leaves only where the drop is bigger for this hand. Left contrast = −(right contrast), so the two maps of a person are mirror colours. Making a map is a weighted sum of the 19 values, so contrasting the maps gives the same image as contrasting the 19 values first.
