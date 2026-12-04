# measurement/: where the hotspot is

## centroid.py

| Name | Input → output |
| --- | --- |
| `centroid(region)` | Hotspot → centre of mass (x, y) in head units (image moments), or `None` if the hotspot is empty |

## distance.py

| Name | Input → output |
| --- | --- |
| `STEP` | Distance C3 to Cz in head units, used as the unit "1 electrode step" |
| `distances(point)` | Centroid → distance to C3, Cz and C4 in electrode steps |

The distances are printed in the terminal and saved in `output/results.csv`.
