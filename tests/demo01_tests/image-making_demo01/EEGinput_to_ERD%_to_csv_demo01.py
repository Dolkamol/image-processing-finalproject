"""Step 0b - EEG -> beta ERD% per electrode -> values.csv (one row per person, condition, hand, electrode)."""
import mne
import pandas as pd
from mne.datasets import eegbci
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # save values.csv in this script's folder (tests)

SUBJECTS = range(1, 11)                             # start with 2 people; later range(1, 31)
RUNS = {"real": [3, 7, 11], "imagery": [4, 8, 12]}
BETA = (13, 30)                                # Hz
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]   # the 19 BrainMaster positions

rows = []
for subject in SUBJECTS:
    for condition, runs in RUNS.items():
        raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in eegbci.load_data(subject, runs)])
        eegbci.standardize(raw)
        raw.pick(CHANNELS)                                              # keep only the 19 electrodes
        raw.set_eeg_reference("average")                                # common average reference
        events, ids = mne.events_from_annotations(raw)                  # T0 rest, T1 left, T2 right
        epochs = mne.Epochs(raw, events, ids, tmin=0.5, tmax=4.0, baseline=None, preload=True)
        power = epochs.compute_psd(fmin=BETA[0], fmax=BETA[1]).get_data().mean(axis=2)   # beta power: trials x electrodes
        rest = power[epochs.events[:, 2] == ids["T0"]].mean(axis=0)
        for hand, code in (("left", "T1"), ("right", "T2")):
            task = power[epochs.events[:, 2] == ids[code]].mean(axis=0)
            erd = (task - rest) / rest * 100                            # ERD%: negative = beta dropped
            for ch, value in zip(CHANNELS, erd):
                rows.append({"subject": subject, "condition": condition, "hand": hand,
                             "channel": ch, "erd_percent": round(value, 2)})

pd.DataFrame(rows).to_csv("values_demo01.csv", index=False)
print(pd.DataFrame(rows).pivot_table(index="channel", columns=["condition", "hand"], values="erd_percent").round(1))