# evaluate/: accuracy and results

## compare.py: numbers

| Name | What it does |
| --- | --- |
| `COLUMNS` | The groups scored: left, right, real L, real R, imag L, imag R, real, imagery, overall |
| `score(rows, condition, hand)` | → (correct, total) for the maps of that group |
| `print_results(rows)` | Terminal: one line per map (true hand → predicted, OK/WRONG, distance to C3/C4), then the accuracy table |
| `save_csv(rows, path)` | `output/results.csv`, one row per map |

## figures.py: pictures

| Name | Output |
| --- | --- |
| `draw(ax, row, title)` | One map: contrast map (minus head mean, blurred), strip, hotspot, centroid, C3/Cz/C4. Red title = wrong |
| `plot_person(rows, subject, path)` | `output/people/SXXX.png`: the 4 maps of one person, with colour bars |
| `plot_all(rows, path)` | `output/all_people.png`: every person side by side, one row per group, score per row |
| `plot_accuracy(rows, path)` | `output/accuracy.png`: % and count correct per column of `COLUMNS` |

Each map has its own colour scale, centred on 0 (blue = drops more for this hand), because the size of the contrast differs a lot between people. Read the colour bar in the per-person figures for the actual % ERD.
