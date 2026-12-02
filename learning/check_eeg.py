import mne
import matplotlib.pyplot as plt
from mne.datasets import eegbci

# 1. Fetch the raw PhysioNet Motor Imagery files for Subject 1:
#    Run 1 = baseline (eyes open), Run 2 = baseline (eyes closed).
#    Returns a list of local file paths (downloaded to ~/mne_data on first run).
files = eegbci.load_data(1, [1, 2])

# 2. Load Run 2 (index 1, eyes closed) into memory as an MNE Raw object.
#    preload=True pulls the binary EDF data into RAM so we can filter/transform it.
raw = mne.io.read_raw_edf(files[1], preload=True)

# 3. Clean up legacy PhysioNet channel labels (e.g., removing trailing dots like "Fc5.")
#    so they match standard 10-20 / 10-10 montage naming.
eegbci.standardize(raw)

# 4. Inspect metadata: sampling rate (160 Hz), channel count (64 EEG), and high/lowpass filters.
print(raw.info)

# 5. Compute the Power Spectral Density (PSD) using Welch's method up to 40 Hz
#    and plot power (dB) across frequency for all 64 channels.
raw.compute_psd(fmax=40).plot()
plt.show()