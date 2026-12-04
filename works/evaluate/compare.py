import csv

COLUMNS = {"left": (None, "left"), "right": (None, "right"),
           "real L": ("real", "left"), "real R": ("real", "right"),
           "imag L": ("imagery", "left"), "imag R": ("imagery", "right"),
           "real": ("real", None), "imagery": ("imagery", None), "overall": (None, None)}


def score(rows, condition, hand):
    mine = [r for r in rows if condition in (None, r["condition"]) and hand in (None, r["hand"])]
    return sum(r["pred"] == r["hand"] for r in mine), len(mine)


def print_results(rows):
    print("\nEACH MAP: true hand -> predicted (distance to C3 / C4 in electrode steps)")
    for r in rows:
        d = r["dist"] or {"C3": float("nan"), "C4": float("nan")}
        mark = "OK" if r["pred"] == r["hand"] else "WRONG"
        print(f"S{r['subject']:03d} {r['condition']:8} {r['hand']:5} -> {r['pred']:5} {mark:5} "
              f"(C3 {d['C3']:.2f}, C4 {d['C4']:.2f})")
    print("\nACCURACY: correct / total")
    print("".join(c.rjust(12) for c in COLUMNS))
    print("".join(f"{ok:>4}/{n:<3}{ok / n:>5.0%}" for ok, n in (score(rows, *w) for w in COLUMNS.values())))


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["subject", "condition", "hand", "predicted", "correct",
                      "centroid_x", "centroid_y", "dist_C3", "dist_Cz", "dist_C4"])
        for r in rows:
            point = [] if r["point"] is None else [round(v, 3) for v in r["point"]]
            dist = [] if r["dist"] is None else [round(r["dist"][e], 3) for e in ("C3", "Cz", "C4")]
            out.writerow([r["subject"], r["condition"], r["hand"], r["pred"], r["pred"] == r["hand"],
                          *(point or ["", ""]), *(dist or ["", "", ""])])
