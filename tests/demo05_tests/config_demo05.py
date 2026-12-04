from pathlib import Path

OUT = Path(__file__).resolve().parent / "output"

SUBJECTS = range(1, 10)
RUNS = {"real": [3, 7, 11], "imagery": [4, 8, 12]}
BAND = (13, 30)
EPOCH = (0.5, 4.0)
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

SIZE = 128
MASK_RADIUS = 0.9
PNG_RANGE = 50
CMAP = "RdBu_r"

BLUR = 7
SHARPEN = 0.3
LAPLACIAN_KSIZE = 15
TOP_PERCENT = 10
KERNEL_FRACTION = 0.06
MIN_DROP = -10

SETTINGS = {
    "lap off, top10%": False,
    "lap on,  top10%": True,
}
MAIN = "lap off, top10%"
