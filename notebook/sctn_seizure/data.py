"""Loading the CHB-MIT recordings: seizure times, channels, filtering, minute selection."""
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from . import config as C


def seizure_times(data_dir, patient):
    """{recording name: [(start_s, end_s), ...]} from the patient's summary file."""
    out, current, start = {}, None, None
    path = Path(data_dir) / patient / f"{patient}-summary.txt"
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if "File Name:" in ln and ".edf" in ln.lower():
            current = Path(ln.split(":", 1)[1].strip()).stem
        try:
            if "Start Time:" in ln and "seconds" in ln.lower() and current:
                start = int(ln.split("seconds")[0].split(":")[-1].strip())
            if "End Time:" in ln and "seconds" in ln.lower() and current and start is not None:
                out.setdefault(current, []).append((start, int(ln.split("seconds")[0].split(":")[-1].strip())))
                start = None
        except (ValueError, IndexError):
            pass
    return out


def bandpass(x, lo=C.FILTER_BAND[0], hi=C.FILTER_BAND[1], fs=C.FS):
    """6th-order Butterworth low-pass and high-pass, applied forward and backward."""
    b1, a1 = butter(6, hi / (fs / 2), btype="lowpass")
    b2, a2 = butter(6, lo / (fs / 2), btype="highpass")
    return filtfilt(b2, a2, filtfilt(b1, a1, x, axis=0), axis=0)


def load_recording(data_dir, patient, recording, channels=C.CHANNELS, filtered=True):
    """{channel: signal in volts} for one recording. Channels that are missing are skipped."""
    import mne
    raw = mne.io.read_raw_edf(str(Path(data_dir) / patient / f"{recording}.edf"), preload=True, verbose="ERROR")
    names = [c.strip() for c in raw.ch_names]
    picks, mapping = [], {}
    for want in channels:
        w = want.upper().replace(" ", "")
        for have in names:
            h = have.upper().replace(" ", "")
            if (h == w or h.startswith(w)) and have not in picks:        # "T8-P8-0" is T8-P8
                picks.append(have); mapping[have] = want
                break
    if not picks:
        raise ValueError(f"{recording}: none of the channels were found")
    x = raw.get_data(picks=picks).T
    if filtered:
        x = bandpass(x)
    out = {}
    for i, p in enumerate(picks):
        out.setdefault(mapping[p], x[:, i])
    return out


def select_minutes(n_samples, seizures, fs=C.FS):
    """Minutes that are used from a seizure recording.

    seizure: every minute that includes a part of a seizure.
    non_seizure: the same number of minutes, chosen randomly, at least 5 minutes from any seizure.
    """
    seiz, far = [], []
    for m in range(n_samples // (fs * 60)):
        a, b = m * 60, (m + 1) * 60
        if any(b > s and a < e for s, e in seizures):
            seiz.append(m)
        elif not any(b > s - C.GUARD_S and a < e + C.GUARD_S for s, e in seizures):
            far.append(m)
    non = []
    if seiz and far:
        rng = np.random.default_rng(C.SAMPLING_SEED)
        non = sorted(int(m) for m in rng.choice(far, size=min(len(seiz), len(far)), replace=False))
    return {"seizure": seiz, "non_seizure": non}


def seizure_recordings(data_dir, patient):
    """Recordings of the patient that include a seizure, sorted by name."""
    times = seizure_times(data_dir, patient)
    have = {p.stem for p in (Path(data_dir) / patient).glob("*.edf")}
    return sorted(r for r, t in times.items() if t and r in have)
