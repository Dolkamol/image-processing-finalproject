"""Step 0a - Look at one PhysioNet EEGBCI person."""
import mne
from mne.datasets import eegbci

files = eegbci.load_data(1, [3, 4])          # person 1: one real run (3), one imagery run (4); downloads once
raw = mne.io.read_raw_edf(files[0], preload=True)
eegbci.standardize(raw)                      # names like 'C3', 'T7'
raw.set_montage("standard_1005")

print(raw)                                    # 64 channels, 160 Hz, about 2 minutes
print(raw.annotations.count())                # T0 = rest, T1 = left fist, T2 = right fist
raw.compute_psd(fmax=40).plot()               # power per frequency (look for alpha/beta bumps)
raw.plot(duration=20, n_channels=20, block=True)