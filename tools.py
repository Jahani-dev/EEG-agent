import mne
from mne.datasets import eegbci

RUNS = {"eyes_open": 1, "eyes_closed": 2}
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (13, 30)}


def compute_band_power(subject, condition, band="alpha", channels=None):
    """Return band power for one subject and one condition."""
    # 1. Check inputs, return clear messages
    if not isinstance(subject, int) or not 1 <= subject <= 109:
        return {"error": "subject must be an integer from 1 to 109",
                "needs_user": True}
    if condition not in RUNS:
        return {"error": f"condition must be one of {list(RUNS)}"}
    if band not in BANDS:
        return {"error": f"band must be one of {list(BANDS)}"}

    try:
        # 2. Load the recording
        path = eegbci.load_data(subject, [RUNS[condition]])[0]
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        eegbci.standardize(raw)
        raw.set_montage("colin27_1005")

        # 3. Check channel names before using them
        if channels:
            missing = [ch for ch in channels if ch not in raw.ch_names]
            if missing:
                return {"error": f"unknown channels {missing}. "
                                 f"Valid names: {raw.ch_names}",
                        "needs_user": True,
                        "instruction": "Do not try other channels. "
                                       "Ask the user which channel to use."}
            raw.pick(channels)

        # 4. Power spectrum and band power
        psd = raw.compute_psd(fmin=1, fmax=40, verbose=False)
        data, freqs = psd.get_data(return_freqs=True)
        lo, hi = BANDS[band]
        mask = (freqs >= lo) & (freqs <= hi)
        abs_power = data[:, mask].mean() * 1e12
        rel_power = data[:, mask].sum() / data.sum()

        n = len(raw.ch_names)
        return {
            "subject": subject,
            "condition": condition,
            "band": f"{band} ({lo}-{hi} Hz)",
            "channels": raw.ch_names if n <= 10 else f"all {n}",
            "abs_power_uV2_per_Hz": round(float(abs_power), 3),
            "relative_power": round(float(rel_power), 3),
        }
    except Exception as e:
        # 5. Anything unexpected: report it, don't crash
        return {"error": f"{type(e).__name__}: {e}"}


TOOLS = [{
    "name": "compute_band_power",
    "description": (
        "Compute EEG band power for one subject and one condition from the "
        "PhysioNet EEG Motor Imagery dataset (subjects 1-109). "
        "eyes_open = baseline run 1, eyes_closed = baseline run 2. "
        "Bands: delta 1-4 Hz, theta 4-8, alpha 8-12, beta 13-30. "
        "Returns absolute power (uV^2/Hz) and relative power (share of "
        "1-40 Hz power). If the result has an 'error' field because of a typo or format "
        "problem, fix it and try again. If the user asked for something that "
        "does not exist in the dataset (a channel or subject), do NOT "
        "substitute another one. Tell the user and suggest options."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "subject": {"type": "integer", "minimum": 1, "maximum": 109,
                        "description": "Subject number, 1 to 109."},
            "condition": {"type": "string",
                          "enum": ["eyes_open", "eyes_closed"]},
            "band": {"type": "string",
                     "enum": ["delta", "theta", "alpha", "beta"],
                     "description": "Frequency band. Default is alpha."},
            "channels": {"type": "array", "items": {"type": "string"},
                         "description": "Channel names, e.g. ['O1','Oz','O2']. "
                                        "Leave out to use all 64."},
        },
        "required": ["subject", "condition"],
    },
}]


if __name__ == "__main__":
    occ = ["O1", "Oz", "O2"]
    print(compute_band_power(1, "eyes_closed", "alpha", occ))  # should match Lesson 3
    print(compute_band_power(1, "eyes_closed", channels=["O9"]))  # error
    print(compute_band_power(200, "eyes_open"))                   # error