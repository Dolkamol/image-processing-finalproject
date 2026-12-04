# predict_hand/: which hand

## nearest.py

`nearest(dist)`: the electrode nearer the centroid decides.

| Nearer to | Brain side | Predicted hand |
| --- | --- | --- |
| C3 | left | right |
| C4 | right | left |
| no hotspot (`dist` is `None`) | — | `"none"` (counts as wrong) |

Each side of the brain moves the opposite hand, so C3 points to the right hand. With the percentile threshold and no strength check, almost every map gets a hotspot. On subjects 1–50, `"none"` happens once (S010 imagery R): the lowest 10% of its strip is split into thin pieces that the opening removes.
