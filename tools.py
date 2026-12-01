import mne
from mne.datasets import eegbci

# Subject 1: run 1 = eyes open, run 2 = eyes closed
RUNS = {"eyes_open": 1, "eyes_closed": 2}

TOOLS = [
    {
        "name": "compute_alpha_power",
        "description": (
            "Compute EEG alpha power (8-12 Hz) for one recording condition "
            "of subject 1 in the PhysioNet EEG Motor Imagery dataset. "
            "Returns absolute alpha power in uV^2/Hz and relative alpha "
            "(alpha share of 1-40 Hz power). Call once per condition."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "condition": {
                    "type": "string",
                    "enum": ["eyes_open", "eyes_closed"],
                    "description": "Which recording to analyze.",
                },
                "channels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "EEG channel names, e.g. ['O1','Oz','O2']. "
                    "Leave out to use all 64 channels.",
                },
            },
            "required": ["condition"],
        },
    }
]


def compute_alpha_power(condition, channels=None):
    """Return alpha power (8-12 Hz) for one condition."""
    if condition not in RUNS:
        return {"error": f"condition must be one of {list(RUNS)}"}

    # 1. Load raw EEG
    path = eegbci.load_data(1, [RUNS[condition]])[0]
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    eegbci.standardize(raw)
    raw.set_montage("colin27_1005")   # fixes the warning
    if channels:
        raw.pick(channels)

    # 2. Power spectrum from 1 to 40 Hz
    psd = raw.compute_psd(fmin=1, fmax=40, verbose=False)
    data, freqs = psd.get_data(return_freqs=True)   # (channels, freqs)

    # 3. Keep 8 to 12 Hz
    alpha = (freqs >= 8) & (freqs <= 12)
    abs_alpha = data[:, alpha].mean() * 1e12             # V²/Hz -> µV²/Hz
    rel_alpha = data[:, alpha].sum() / data.sum()        # share of 1-40 Hz

    # 4. Return a small, readable summary
    return {
        "condition": condition,
        "channels": raw.ch_names,
        "alpha_power_uV2_per_Hz": round(float(abs_alpha), 3),
        "relative_alpha": round(float(rel_alpha), 3),
    }

# The "menu entry" for your tool
TOOLS = [
    {
        "name": "compute_alpha_power",
        "description": (
            "Compute EEG alpha power (8-12 Hz) for one recording condition "
            "of subject 1 in the PhysioNet EEG Motor Imagery dataset. "
            "Returns absolute alpha power in uV^2/Hz and relative alpha "
            "(alpha share of 1-40 Hz power). Call once per condition."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "condition": {
                    "type": "string",
                    "enum": ["eyes_open", "eyes_closed"],
                    "description": "Which recording to analyze.",
                },
                "channels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "EEG channel names, e.g. ['O1','Oz','O2']. "
                    "Leave out to use all 64 channels.",
                },
            },
            "required": ["condition"],
        },
    }
] 

if __name__ == "__main__":
    for c in ["eyes_open", "eyes_closed"]:
        print(compute_alpha_power(c, ["O1", "Oz", "O2"]))