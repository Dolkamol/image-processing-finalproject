from pathlib import Path

OUT = Path(__file__).resolve().parent / "output"

SUBJECTS = range(1, 41)
RUNS = {"real": [3, 7, 11], "imagery": [4, 8, 12]}
BAND = (13, 30)
EPOCH = (0.5, 4.0)
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

SIZE = 128
MASK_RADIUS = 0.8
HEAD_RADIUS = 0.8

BLUR = 7
STRIP = 0.30
TOP_PERCENT = 10
KERNEL_FRACTION = 0.06
