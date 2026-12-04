# Hotspot Detection: Threshold, Morphology and Measurement

Find the beta-drop hotspot on the scalp maps in `data/` (`real_left`, `real_right`, `im_left`, `im_right`; values −1 to 1, blue = drop).

**Decision:** global percentile (p-tile) threshold, strongest 10%, binary mask.
**Result:** a usable mask on all four maps (10.1–11.6% of the head mask). Mean − 1.5 SD was tried and rejected: it gave an empty mask on three of the four.

Code: [threshold_demo01.py](threshold_demo01.py) (top 10%), [threshold-compare_test.py](../../hotspot_tests/threshold-compare_test.py) (fixed, percentile, Otsu)

## Method

1. **Find the head:** take the largest coloured region, which leaves out the colour bar.
2. **Head mask:** fit a circle around it and keep 90% of the radius.
3. **Remove marks:** inpaint the electrode dots and the "C3" text.
4. **Recover values:** match each pixel to the nearest `RdBu_r` colour and rescale to −1…1.
5. **Threshold:** keep pixels inside the head where `value <= T`, with T = the 10th percentile of the values inside the head mask.

### Threshold types

| Type | How T is chosen | Used | Reason |
| --- | --- | --- | --- |
| Percentile (p-tile) | Value at the strongest 10% of the drop | **Main** | Keeps a similar area on every map (10.1–11.6%), where mean − 1.5 SD is empty on three and fixed and Otsu cover 35–64% |
| Mean − k·SD | Mean minus 1.5 standard deviations of the map | Rejected | Empty mask on three of the four maps |
| Fixed | Set by hand (−0.5) | Comparison | Simple, but depends on the chosen level |
| Otsu | Best split of the histogram into two classes | Comparison | Automatic, but the mask is too large here |
| Adaptive | Different T per pixel, from its neighbours | No | Made for uneven lighting; marks local lows, not the strongest drop |

### OpenCV equivalent

| Part | OpenCV |
| --- | --- |
| Fixed, binary | `THRESH_BINARY` |
| Keep values below T (inverse) | `THRESH_BINARY_INV`, same idea as `values <= T` |
| Otsu | `THRESH_OTSU` |
| Percentile, mean − k·SD | No built-in flag; T comes from NumPy |

## Decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Grayscale first? | No | −0.5 and +0.5 both become gray 157, so drop and increase look the same |
| Threshold | Top 10% | Works on wide drops, where mean − 1.5 SD fails |
| Percentage | 10% | Starting choice, not optimised: keeps a small region on all four maps, while 15% merges regions on two. The side on real_left depends on it (see sensitivity) |
| Head shrink | 0.9 | The outer rim is unreliable |
| Colour tolerance | 6 | Larger RGB distances are dots or text |

## Results

### Four maps: T and area of the head mask

| Map | **Top 10% (used)** | Mean − 1.5 SD | Fixed −0.5 | Otsu |
| --- | --- | --- | --- | --- |
| real_left | **−0.91, 10.1%** | −1.00, 0% | 53.7% | −0.50, 53.7% |
| real_right | **−0.75, 10.5%** | −0.81, 6.9% | 38.7% | −0.44, 46.0% |
| im_left | **−0.64, 11.6%** | −0.79, 0% | 35.1% | −0.31, 63.6% |
| im_right | **−0.95, 10.8%** | −1.01, 0% | 54.8% | −0.55, 47.8% |

- **Top 10%:** the area is above 10% because pixels with equal values tie at T.
- **Mean − 1.5 SD:** the drops are wide (large SD) and the minimum is limited (three maps at −1, im_left at −0.76), so T lands at or below the minimum. These empty masks are a threshold failure, not "no hotspot".
- **Fixed and Otsu:** masks cover 35–64% of the head, too large to locate a hotspot.

### Top 10% regions and sensitivity

Region sizes are in pixels, before morphology. The images differ in size, so compare areas and positions only within a map.

| Map | 5% | **10%** | 15% |
| --- | --- | --- | --- |
| real_left | 1814, 983, 23 | **2863, 1680, 609, 135** | 8188 (merged) |
| real_right | 2686 | **4818, 690** | 6391, 1776 |
| im_left | 2415, 366 | **4713, 1338, 1** | 8356 (merged) |
| im_right | 2845 | **5665** | 7913 |

- **real_right:** largest region at C3 (centre (99.7, 139.8), C3 at about (105, 154)); the small one is at F4.
- **real_left:** largest region is on the C3 side, the second on the C4 side. The left hand should give C4.
- **im_left:** largest region is left frontal, not C4.
- **im_right:** one region, on the C3 side.

At 15%, regions merge on real_left and im_left, so 10% is close to the upper limit. The result on real_left is not stable: its largest region is on the C3 side at 5–10% but on the C4 side at 12% and 15%. real_right and im_right stay nearest to C3 at all five percentages tested (5, 8, 10, 12, 15); im_left is nearest to C3 up to 12% and to Cz at 15%. Keep 10% fixed and report 5% and 15% as a check; do not tune the percentage to get the expected side, as that biases the result.

### Simulated maps

Overlap with the known hotspot (mean Dice, 1 = perfect), 200 maps per case, shown as low / high noise. The true hotspot is the area above half of its peak.

| Method | Small | Medium | Large |
| --- | --- | --- | --- |
| Top 10% | 0.53 / 0.31 | 0.83 / 0.51 | 0.75 / 0.52 |
| Mean − 1.5 SD | 0.73 / 0.36 | 0.87 / 0.49 | 0.76 / 0.45 |
| 50% of peak | 0.90 / 0.37 | 0.88 / 0.51 | 0.84 / 0.60 |
| Otsu | 0.56 / 0.20 | 0.73 / 0.42 | 0.77 / 0.59 |

- **Mean − 1.5 SD vs top 10%:** better for small hotspots, similar or better in low noise, slightly worse for medium and large hotspots in high noise.
- **50% of peak:** favoured by the definition of the true hotspot; on `data/real_right.png` it keeps 38.7% and merges C3 with the frontal region.
- **No hotspot (200 maps of noise):** mean − 1.5 SD still found a region in 199, top 10% in 200. The strength check is required.

The simulation used one round hotspot on a flat noisy background. It favoured mean − 1.5 SD for small hotspots but did not represent the wide drops in `data/`, so the real maps decided. It was a one-off check and its script is not saved in the project.

## Morphology

**Decision:** close, then open, with an elliptical kernel 6% of the head-mask diameter (15 px here, diameter 258 px).
**Result:** it removes the two specks and fills the only hole. Every largest region keeps its position. The threshold masks were already smooth, so the change is small.

Code: [morphology_demo01.py](morphology_demo01.py) (open, close and both orders), [morphology-compare_test.py](../../hotspot_tests/morphology-compare_test.py) (all six types, including erode and dilate). Both start from the top 10% mask; results are kept inside the head mask.

### Types compared

| Type | What it does | Used | Reason |
| --- | --- | --- | --- |
| Close-open | Fills gaps, then removes specks | **Main** | Best under smooth noise; keeps area and position |
| Open-close | Removes specks, then fills gaps | Comparison | Better for isolated noisy pixels, but can delete a broken-up hotspot before it is filled |
| Open | Erode, then dilate | Comparison | Almost the same result on these maps, but does not fill holes |
| Close | Dilate, then erode | Comparison | Fills holes, but keeps the specks |
| Erode | Shrinks regions | No | Removes 40–58% of the area |
| Dilate | Grows regions | No | Adds 48–84% to the area and joins two regions on real_left |

Gradient, top-hat and black-hat were not run: they extract edges or small details and do not clean a mask.

### Four maps

Area of the head mask (%), with the number of regions in brackets.

| Map | Threshold | Erode | Dilate | Open | Close | Open-close | **Close-open** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| real_left | 10.1 (4) | 4.3 (3) | 18.5 (3) | 9.5 (3) | 10.2 (4) | 9.5 (3) | **9.7 (3)** |
| real_right | 10.5 (2) | 6.3 (2) | 16.0 (2) | 10.5 (2) | 10.6 (2) | 10.5 (2) | **10.5 (2)** |
| im_left | 11.6 (3) | 6.6 (2) | 17.8 (2) | 11.4 (2) | 11.6 (2) | 11.4 (2) | **11.5 (2)** |
| im_right | 10.8 (1) | 6.2 (1) | 16.1 (1) | 10.8 (1) | 10.9 (1) | 10.8 (1) | **10.8 (1)** |

- **Removed by close-open:** the 135 px speck on real_left and the 1 px speck on im_left. The only hole (3 px, real_left) is filled.
- **Position:** the centre of the largest region moves by at most about 0.1 px.
- **Not removed:** F4 on real_right (684 px) and the second regions on real_left (C4 side) and im_left. Choosing the region is the next step, not the job of morphology.

### Kernel size

Close-open region sizes in pixels.

| Kernel | real_left | real_right | im_left | im_right |
| --- | --- | --- | --- | --- |
| 3% (7 px) | 2872, 1680, 615, 135 | 4820, 691 | 4736, 1346 | 5674 |
| **6% (15 px)** | **2854, 1635, 563** | **4818, 684** | **4706, 1325** | **5664** |
| 9% (23 px) | 2780, 1556 | 4805, 646 | 4679, 1265 | 5594 |
| 12% (31 px) | 2697, 1328 | 4807 | 4571, 1178 | 5114 |
| 15% (39 px) | 2311 | 4780 | 4383 | 4322 |

6% is the smallest size tested that removes the 135 px speck. Larger kernels start to delete whole regions; at 15% the C4-side region on real_left is lost and im_right loses 24% of its area. Keep 6% fixed for all maps; do not raise it to remove an unwanted region, as that decides the hotspot by kernel size.

### Noise test

Mean Dice with the noise-free threshold mask (1 = same), 6% kernel, 25 repeats on each of the 4 maps.

| Noise | Threshold | Open | Close | Open-close | Close-open |
| --- | --- | --- | --- | --- | --- |
| Smooth, sigma 2 px, SD 0.1 | 0.63 | 0.22 | 0.70 | 0.22 | **0.74** |
| Smooth, sigma 4 px, SD 0.1 | 0.64 | 0.57 | 0.72 | 0.59 | **0.76** |
| Smooth, sigma 4 px, SD 0.2 | 0.47 | 0.32 | 0.56 | 0.34 | **0.59** |
| 2% of mask pixels flipped | **0.91** | 0.38 | 0.29 | 0.41 | 0.34 |

- **Smooth noise:** the threshold breaks a hotspot into pieces. Closing first rejoins them; opening first deletes them.
- **Flipped pixels:** the 15 px kernel makes every type worse than no morphology. With a 7 px kernel, open-close and close-open both reach 0.97 at 2%, and open-close is better at 5% (0.86 against 0.70).
- **Why close-open:** the pipeline interpolates and blurs before the threshold, so smooth noise is the closer match. If single-pixel noise appears, check the blur first, then use a smaller kernel.

This was a one-off check on recovered pictures with added noise; its script is not saved in the project.

## Measurement

**Decision:** outline of the largest region, its centroid, and the distance from the centroid to C3, Cz and C4.
**Result:** C3 is the nearest of the three on all four maps. This is the expected side for the right hand, but not for the left hand (C4).

Code: [region_demo01.py](region_demo01.py) (largest region), [measurement_demo01.py](../measurement_demo01.py) (outline, centroid, distances)

### Steps

1. **Region:** keep the largest region of the close-open mask.
2. **Outline:** trace its outer boundary (`cv2.findContours`) and draw it on the original map.
3. **Centroid:** centre of the area inside the outline (`cv2.moments`), not weighted by the values.
4. **Electrodes:** read from the marks on each picture. C3 is the cross; Cz and C4 are the two dots to its right in the same row.
5. **Distance:** straight line in the picture, in steps (C3 to Cz = 1 step, about 65 px).

### Four maps

Positions are (x, y) in pixels of each picture, with y pointing down. Distances are in steps.

| Map | Centroid | C3 | Cz | C4 | To C3 | To Cz | To C4 | Nearest of the three | Expected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_left | (80.9, 130.2) | (87, 154) | (152, 150) | (218, 154) | **0.38** | 1.13 | 2.14 | C3 | C4 |
| real_right | (99.7, 139.8) | (105, 154) | (170, 150) | (236, 154) | **0.23** | 1.09 | 2.10 | C3 | C3 |
| im_left | (101.6, 72.6) | (83, 157) | (148, 153) | (214, 157) | **1.33** | 1.43 | 2.16 | C3 | C4 |
| im_right | (113.7, 128.7) | (97, 158) | (162, 154) | (228, 158) | **0.52** | 0.84 | 1.81 | C3 | C3 |

- **Right hand:** both centroids are on the C3 side. Real movement is closer to C3 (0.23) than imagery (0.52).
- **Left hand:** both centroids are on the C3 side instead of C4. On real_left the second region (1635 px, C4 side) is dropped because only the largest is kept.
- **im_left:** "nearest C3" is misleading. The hotspot is left frontal, more than one step from all three electrodes.
- **im_right:** the region is curved, so its centroid is near the inner edge, not at the strongest drop. All four centroids are inside their outline.
- **Direction:** all four centroids are in front of C3 (toward the forehead).

## Limits

- Only four maps, so this does not show that 10% is best in general.
- Values are recovered from a picture (RMSE about 0.013 against maps rebuilt from `values.csv`, subject 1). Final results should use the numeric grid.
- The maps are scaled to −1…1, so T is not ERD% and the −10% ERD strength check cannot be applied.
- All four maps are Laplacian-sharpened (strength 0.3) and clipped to −1…1; three reach −1, which hides the true peak.
- The percentile does not check the sign: if fewer than 10% of the pixels are below 0, T is 0 or above and the mask includes increases, not only drops.
- The largest region is chosen by area, not by strength, so a wide weak drop can win over a small strong one.
- The 0.9 shrink assumes a full-head picture. On maps already masked at 0.9 it leaves 0.81 of the head radius.
- Top 10% always finds a region, even in noise, so the strength check is required.
- The 6% kernel was chosen on the same four maps. Recheck it on the numeric grid.
- Nearest electrode is chosen from C3, Cz and C4 only, so a frontal hotspot is still assigned to one of them.
- Positions come from interpolated maps, so read distances at electrode level, not as exact points.

## Next steps

1. Strength check on real ERD%.
2. Side of the head, with the dead zone around Cz.
3. Dice overlap between real and imagery hotspots.

## References

- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1), 62–66. [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
- Sezgin, M. & Sankur, B. (2004). Survey over image thresholding techniques and quantitative performance evaluation. *J. Electronic Imaging*, 13(1), 146–168. [doi:10.1117/1.1631315](https://doi.org/10.1117/1.1631315) (check p-tile and mean − k·SD coverage before citing)
- Bradley, D. & Roth, G. [Adaptive thresholding using the integral image](https://people.scs.carleton.ca/~roth/iit-publications-iti/docs/gerh-50002.pdf). *J. Graphics Tools*, 12(2) (2007 per MathWorks; check the year)
- OpenCV. [Image Thresholding using OpenCV](https://opencv.org/image-thresholding-using-opencv/) (full page not read)
- OpenCV. [Image Thresholding tutorial](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html) (full page not read)
- Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press (not checked)
- OpenCV. [Morphological Transformations](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html) (not read)
- Gonzalez & Woods. *Digital Image Processing* (not checked)
