import mne
from mne.datasets import eegbci

from config import CHANNELS


def read_raw(subject, runs):
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True, verbose=False)
                                for f in eegbci.load_data(subject, runs)])
    eegbci.standardize(raw)
    raw.pick(CHANNELS).reorder_channels(CHANNELS).set_eeg_reference("average", verbose=False)
    return raw
