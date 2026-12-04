import matplotlib

matplotlib.use("Agg")
import numpy as np

from config_demo05 import MAIN, OUT, SETTINGS
from detection.morphology_demo05 import close_open
from detection.preprocess_demo05 import preprocess
from detection.region_demo05 import largest_region, strong_enough
from detection.threshold_demo05 import threshold
from eeg.load_erd_demo05 import load_values
from evaluation.compare_demo05 import by_method, plot_accuracy, plot_maps, print_tables
from imaging.make_maps_demo05 import make_map
from imaging.png_io_demo05 import read_png, save_png
from measurement.measure_demo05 import centroid, distances
from prediction import rules_demo05 as rules


def detect(erd_map, laplacian):
    img = preprocess(erd_map, laplacian)
    region = largest_region(close_open(threshold(img)))
    return img, region, centroid(region) if strong_enough(region, erd_map) else None


def predict(source, setting, erd_map, key):
    img, region, point = detect(erd_map, SETTINGS[setting])
    subject, condition, hand = key
    return [dict(subject=subject, condition=condition, hand=hand, img=img, region=region, point=point,
                 method=f"{source} | {setting} | nearest C3/C4",
                 pred=rules.nearest(None if point is None else distances(point)))]


def main():
    values = load_values()
    print(f"{len(values)} maps: subjects {sorted({k[0] for k in values})}")
    (OUT / "pic").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    rows, maps = [], {}
    for key, erd in values.items():
        name = "S{:03d}_{}_{}".format(*key)
        maps[name] = make_map(erd)
        save_png(OUT / "pic" / f"{name}.png", maps[name])
        rows.append(dict(subject=key[0], condition=key[1], hand=key[2], method="baseline | C3 vs C4 ERD, no image",
                         pred=rules.baseline(erd)))
        for setting in SETTINGS:
            rows += predict("grid", setting, maps[name], key)
        rows += predict("png ", MAIN, read_png(OUT / "pic" / f"{name}.png"), key)
    np.savez(OUT / "maps.npz", **maps)

    print_tables(rows)
    plot_accuracy(rows, OUT / "figures" / "accuracy.png")
    for i, (method, mine) in enumerate(by_method(rows).items()):
        if "baseline" not in method:
            plot_maps(mine, OUT / "figures" / f"maps_{i:02d}_{method.split(' | ')[0].strip()}_"
                                              f"{method.split(' | ')[1].replace(' ', '').replace(',', '_')}.png")
    print(f"\nFigures in {OUT / 'figures'}")


if __name__ == "__main__":
    main()
