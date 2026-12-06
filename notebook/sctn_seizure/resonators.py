"""SCTN resonators: input scaling, fast simulation, spike counts and spikegrams.

The resonator is a fixed circuit of five SCTN neurons: an input neuron and a chain
of four neurons with feedback. The parameters (resonator_params.json) were exported
from the SCTN library. The simulation below gives the same spikes as the library.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.signal import resample_poly

from . import config as C

_PARAMS = json.loads((Path(__file__).parent / "resonator_params.json").read_text())


@njit(cache=True, nogil=True)
def _neuron(m, rgv, timer, ws, theta, LF, LP, ident, minclip, maxclip, reset_flag, reset_to):
    """One clock step of an SCTN neuron with identity activation."""
    if LF < 3:                                   # integrate
        m = m + ws + theta
    else:
        lf = 2.0 ** (LF - 3)
        m = m + ws * lf + theta * lf
    if m < minclip:
        m = minclip
    elif m > maxclip:
        m = maxclip
    c = m + ident                                # identity activation: spike density follows m
    if m > ident:
        emit = 1
        rgv = float(ident)
    elif m < -ident:
        emit = 0
        rgv = float(ident)
    else:
        rgv = float(int(rgv + c + 1.0))
        if rgv >= 65536.0:
            rgv = rgv - 65536.0
            emit = 1
        else:
            emit = 0
    if timer >= LP:                              # leak every LP + 1 steps
        if m < 0.0:
            m = m + (-m) / (2.0 ** LF)
        else:
            m = m - (m / (2.0 ** LF))
        timer = 0
    else:
        timer = timer + 1
    if reset_flag == 1 and emit > 0:
        m = reset_to
    return m, rgv, timer, emit


@njit(cache=True, nogil=True)
def _run(signal, amplitude, LF, LP, theta, ident, minclip, maxclip, reset_flag, reset_to,
         w1_fwd, w1_fb, w2, w3, w4, m, rgv, timer, s4_prev):
    """Run the five neurons over a signal. Returns the spikes of the last neuron."""
    n = signal.shape[0]
    out = np.empty(n, dtype=np.int8)
    for t in range(n):
        m0 = float(np.int16(signal[t] * amplitude))                  # input neuron
        m0, rgv[0], timer[0], s0 = _neuron(m0, rgv[0], timer[0], 0.0, theta[0], LF[0], LP[0],
                                           ident[0], minclip[0], maxclip[0], reset_flag[0], reset_to[0])
        ws1 = s0 * w1_fwd + s4_prev * w1_fb                          # input + feedback
        m[1], rgv[1], timer[1], s1 = _neuron(m[1], rgv[1], timer[1], ws1, theta[1], LF[1], LP[1],
                                             ident[1], minclip[1], maxclip[1], reset_flag[1], reset_to[1])
        m[2], rgv[2], timer[2], s2 = _neuron(m[2], rgv[2], timer[2], s1 * w2, theta[2], LF[2], LP[2],
                                             ident[2], minclip[2], maxclip[2], reset_flag[2], reset_to[2])
        m[3], rgv[3], timer[3], s3 = _neuron(m[3], rgv[3], timer[3], s2 * w3, theta[3], LF[3], LP[3],
                                             ident[3], minclip[3], maxclip[3], reset_flag[3], reset_to[3])
        m[4], rgv[4], timer[4], s4 = _neuron(m[4], rgv[4], timer[4], s3 * w4, theta[4], LF[4], LP[4],
                                             ident[4], minclip[4], maxclip[4], reset_flag[4], reset_to[4])
        out[t] = s4
        s4_prev = s4
    return out, s4_prev


def resonate(f0, signals):
    """Spike trains of the resonator f0 for a list of signals (already at the resonator clock).

    The resonator first gets 5 seconds of zeros, then the signals in order, keeping its state.
    """
    p = _PARAMS[str(f0)]
    arr = lambda k, t: np.array(p[k], dtype=t)
    args = (p["amp"], arr("LF", np.int64), arr("LP", np.int64), arr("theta", np.float64),
            arr("ident", np.float64), arr("minclip", np.float64), arr("maxclip", np.float64),
            arr("reset_flag", np.int64), arr("reset_to", np.float64),
            p["w1_fwd"], p["w1_fb"], p["w2"], p["w3"], p["w4"])
    m, rgv, timer = np.zeros(5), np.zeros(5), np.zeros(5, dtype=np.int64)
    _, s4 = _run(np.zeros(p["clk"] * C.WARMUP_S), *args, m, rgv, timer, 0)
    outs = []
    for sig in signals:
        out, s4 = _run(np.ascontiguousarray(sig, dtype=np.float64), *args, m, rgv, timer, s4)
        outs.append(out)
    return outs


def scale_and_clip(x_volts, full_scale_uv=C.FULL_SCALE_UV):
    """Divide by the fixed full scale and clip to [-1, 1]."""
    return np.clip(x_volts / (full_scale_uv * 1e-6), -1.0, 1.0)


def to_clock(x, clk, fs=C.FS):
    """Upsample a signal from the EEG sampling rate to the resonator clock."""
    return resample_poly(x, up=clk // fs, down=1)


def encode_channel(x_volts, minutes, resonators=C.RESONATORS, workers=None):
    """{f0: [spike train of each minute]} for one filtered channel.

    minutes: minute indices in the order in which they are given to the resonators.
    """
    segs = [scale_and_clip(x_volts[C.FS * 60 * m: C.FS * 60 * (m + 1)]) for m in minutes]
    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for clk in (C.SLOW_CLK, C.FAST_CLK):
            fs_clk = [f for f in resonators if C.clk_of(f) == clk]
            if not fs_clk:
                continue
            sig = [to_clock(s, clk) for s in segs]
            for f0, spikes in zip(fs_clk, ex.map(lambda f: resonate(f, sig), fs_clk)):
                out[f0] = spikes
    return out


def bin_counts(spikes, clk, start_s=0.0, seconds=C.WINDOW_S):
    """Spike counts in 10 ms bins for `seconds` of a spike train, starting at start_s."""
    size = max(1, int(clk * C.BIN_MS / 1000.0))
    a = int(round(start_s * clk))
    seg = spikes[a: a + int(round(seconds * clk))]
    n = len(seg) // size
    return seg[: n * size].reshape(n, size).sum(axis=1)


def minute_windows(minute_spikes):
    """Classifier input for one minute: [59 windows, 200 bins, n resonators] int16.

    minute_spikes: {f0: 60-second spike train}, in the column order of the resonators.
    """
    starts = np.arange(0, 60 - C.WINDOW_S + 1e-9, C.STEP_S)
    X = np.zeros((len(starts), C.N_BINS, len(minute_spikes)), np.int16)
    for j, (f0, sp) in enumerate(minute_spikes.items()):
        if sp is None:
            continue
        for i, s in enumerate(starts):
            b = bin_counts(sp, C.clk_of(f0), s)[: C.N_BINS]
            X[i, : len(b), j] = b
    return X, starts


def counts_10ms(spikes, clk):
    """Spike counts of a spike train in 10 ms bins (for the figures)."""
    size = clk / 1000 * C.BIN_MS
    if size == int(size):                        # fast clock: 1536 samples in a bin
        size = int(size)
        return spikes[: len(spikes) // size * size].reshape(-1, size).sum(axis=1).astype(np.int16)
    n = int(np.ceil(len(spikes) / size))
    idx = (np.flatnonzero(spikes) // size).astype(int)
    return np.bincount(idx[idx < n], minlength=n).astype(np.int16)


def spikegram(counts_by_f0, bin_s=1.0, by_band=True):
    """Spikegram of one channel, as in the Situational Awareness work.

    counts_by_f0: {f0: spike counts in 10 ms bins}.
    For each resonator: the maximum count inside each time bin, minus the mean of the
    resonator (its steady firing rate), negative values set to zero.
    by_band sums the resonators of each band. Returns (rows, labels).
    """
    rows = []
    group = int(round(bin_s * 1000 / C.BIN_MS))
    for f0, c in counts_by_f0.items():
        n = len(c) // group
        r = c[: n * group].reshape(n, group).max(axis=1) * (C.FAST_CLK / C.clk_of(f0))
        r = r - r.mean()
        r[r < 0] = 0
        rows.append(r)
    rows = np.array(rows)
    f = np.array(list(counts_by_f0))
    if not by_band:
        return rows, [str(x) for x in f]
    out = np.array([rows[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in C.BANDS.values()])
    return out, [f"{lo:g}-{hi:g} ({b})" for b, (lo, hi) in C.BANDS.items()]


def encode_recording(data_dir, patient, recording, workers=None, verbose=True):
    """Encode the selected minutes of one recording into classifier windows.

    Returns a dict with:
      X [n, 200, 280] spike counts, start_s [n], minute [n],
      label [n]: 1 seizure, 0 non-seizure, -1 window of a seizure minute outside the seizure (not used),
      seizures, minutes, eeg, and counts[channel][minute][f0]: spike counts in 10 ms bins for the figures.
    """
    from . import data as D
    seizures = D.seizure_times(data_dir, patient).get(recording, [])
    eeg = D.load_recording(data_dir, patient, recording)
    n = len(next(iter(eeg.values())))
    minutes = D.select_minutes(n, seizures)
    order = minutes["seizure"] + minutes["non_seizure"]         # order in which the resonators get the minutes
    X = np.zeros((len(order) * 59, C.N_BINS, len(C.CHANNELS) * len(C.RESONATORS)), np.int16)
    kept = {}
    for c, ch in enumerate(C.CHANNELS):
        if ch not in eeg:
            continue
        if verbose:
            print(f"  {recording}: channel {c + 1}/{len(C.CHANNELS)} ({ch})", end="\r")
        enc = encode_channel(eeg[ch], order, workers=workers)
        for i, m in enumerate(order):
            Xm, starts = minute_windows({f0: enc[f0][i] for f0 in C.RESONATORS})
            X[i * 59:(i + 1) * 59, :, c * len(C.RESONATORS):(c + 1) * len(C.RESONATORS)] = Xm
            kept.setdefault(ch, {})[m] = {f0: counts_10ms(enc[f0][i], C.clk_of(f0)) for f0 in C.RESONATORS}
    start = np.concatenate([m * 60 + np.arange(59, dtype=float) for m in order])
    minute = np.repeat(order, 59)
    in_seizure = np.array([any(a + C.WINDOW_S > s and a < e for s, e in seizures) for a in start])
    label = np.where(in_seizure, 1, np.where(np.isin(minute, minutes["non_seizure"]), 0, -1))
    if verbose:
        print(f"  {recording}: {len(order)} minutes, {len(X)} windows" + " " * 30)
    return {"X": X, "start_s": start, "minute": minute, "label": label, "seizures": seizures,
            "minutes": minutes, "eeg": eeg, "counts": kept}


def patient_windows(data_dir, cache_dir, patient, workers=None):
    """Labeled windows of all the seizure recordings of a patient: (X, y, recording, start_s).

    The result is kept in cache_dir/<patient>.npz. If the file is missing, all the
    recordings are encoded, which takes a while, and the file is written.
    """
    from . import data as D
    path = Path(cache_dir) / f"{patient}.npz"
    if path.is_file():
        z = np.load(path)
        return z["X_bins"], z["y"].astype(int), z["groups"], z["start_s"].astype(float)
    X, y, g, st = [], [], [], []
    for rec in D.seizure_recordings(data_dir, patient):
        try:
            e = encode_recording(data_dir, patient, rec, workers=workers)
        except ValueError as err:                                # recording with a different channel setup
            print("  skipped:", err)
            continue
        ok = e["label"] >= 0
        X.append(e["X"][ok]); y.append(e["label"][ok]); st.append(e["start_s"][ok]); g += [rec] * int(ok.sum())
    order = np.lexsort((np.concatenate(st), np.array(g)))
    X, y, g, st = np.concatenate(X)[order], np.concatenate(y)[order], np.array(g)[order], np.concatenate(st)[order]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X_bins=X, y=y.astype(np.int8), groups=g, start_s=st.astype(np.float32))
    return X, y.astype(int), g, st
