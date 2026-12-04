# signal_processing/: EEG → beta ERD%

## eeg_input.py

`read_raw(subject, runs)`: downloads the PhysioNet runs with `mne.datasets.eegbci` (the first time only; mne keeps them on disk), keeps the 19 BrainMaster channels and applies a common average reference.

## beta_erd.py

| Function | Input → output |
| --- | --- |
| `erd(subject, runs)` | One subject's runs → beta ERD% of the 19 channels for the left hand (T1) and right hand (T2) |
| `load_values()` | → `{(subject, condition, hand): 19 values}` for every subject in `SUBJECTS` |

What `erd` does:
1. Reads the EEG with `read_raw`.
2. Cuts epochs from 0.5 to 4 s after each cue (T0 rest, T1 left fist, T2 right fist).
3. Computes beta power (13–30 Hz) per epoch and channel.
4. Computes ERD% = (mean task power − mean rest power) / mean rest power × 100. Negative = beta drop.

`load_values` keeps the result in `output/values.csv` and only recomputes when the subjects in the file differ from `SUBJECTS`. **After changing `BAND`, `EPOCH`, `RUNS` or `CHANNELS`, delete `output/values.csv`.**
