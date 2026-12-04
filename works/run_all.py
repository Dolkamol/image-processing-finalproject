import shutil

import matplotlib

matplotlib.use("Agg")

from config import OUT
from signal_processing.beta_erd import load_values
from image_formation.lr_contrast import contrast
from image_formation.interpolation import make_map
from preprocessing.gaussian_blur import blur
from hotspot_detection.threshold import threshold
from hotspot_detection.morphology import close_open
from hotspot_detection.region import largest_region
from measurement.centroid import centroid
from measurement.distance import distances
from predict_hand.nearest import nearest
from evaluate.compare import print_results, save_csv
from evaluate.figures import plot_accuracy, plot_all, plot_person


def detect(erd_map):
    img = blur(erd_map)
    region = largest_region(close_open(threshold(img)))
    return img, region, centroid(region)


def main():
    values = load_values()
    maps = {key: make_map(erd) for key, erd in values.items()}
    rows = []
    for key in values:
        img, region, point = detect(contrast({h: maps[(key[0], key[1], h)] for h in ("left", "right")}, key[2]))
        dist = None if point is None else distances(point)
        rows.append(dict(subject=key[0], condition=key[1], hand=key[2], img=img, region=region, point=point,
                         dist=dist, pred=nearest(dist)))

    print_results(rows)
    shutil.rmtree(OUT / "people", ignore_errors=True)
    (OUT / "people").mkdir(parents=True)
    save_csv(rows, OUT / "results.csv")
    for subject in sorted({r["subject"] for r in rows}):
        plot_person(rows, subject, OUT / "people" / f"S{subject:03d}.png")
    plot_all(rows, OUT / "all_people.png")
    plot_accuracy(rows, OUT / "accuracy.png")
    print(f"\nResults in {OUT}")


if __name__ == "__main__":
    main()
