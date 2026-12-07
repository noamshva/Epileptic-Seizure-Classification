"""Figures of the notebook and of the thesis."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.signal import spectrogram

from . import config as C

FIG_DIR = None                   # set to a folder to save every figure as PNG
GREY, GREEN = "#eef0f5", "#dde9c7"


def _done(fig, name):
    fig.tight_layout()
    if FIG_DIR is not None:
        Path(FIG_DIR).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(FIG_DIR) / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.show()


def _seizure_lines(ax, seizures, t0=0.0):
    for i, (s, e) in enumerate(seizures):
        ax.axvline(s - t0, color="red", linestyle="--", label="Seizure Start" if i == 0 else None)
        ax.axvline(e - t0, color="red", linestyle="--", label="Seizure End" if i == 0 else None)


# ----------------------------------------------------------------------------- diagrams
def _box(ax, x, y, w, h, text, color=GREY, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="#3b4a59", linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color="#3b4a59", linewidth=1.3, **kw))


def pipeline_diagram():
    """Block diagram of the seizure detection pipeline."""
    fig, ax = plt.subplots(figsize=(13, 4.2))
    top = [("CHB-MIT EEG (EDF)\n+ seizure labels", GREY), ("Band-pass 0.5-62 Hz\n10 bipolar channels", GREY),
           ("Fixed scale 100 µV\n+ clipping", GREY), ("SCTN resonator bank\n28 resonators per channel\n→ 280 spike trains", GREEN)]
    bot = [("Seizure detection", GREY), ("Detection rule\n5 windows in a row", GREY),
           ("SCTN classifier\n280 → 64 → 2 neurons", GREEN), ("Windows of 2 s\nspike counts in 10 ms bins", GREY)]
    w, h, gap = 2.6, 1.2, 0.6
    for i, (t, c) in enumerate(top):
        _box(ax, i * (w + gap), 2.2, w, h, t, c)
        if i:
            _arrow(ax, ((i - 1) * (w + gap) + w + 0.05, 2.8), (i * (w + gap) - 0.05, 2.8))
    for i, (t, c) in enumerate(bot):
        _box(ax, i * (w + gap), 0.2, w, h, t, c)
        if i:
            _arrow(ax, (i * (w + gap) - 0.05, 0.8), ((i - 1) * (w + gap) + w + 0.05, 0.8))
    x_last = 3 * (w + gap) + w / 2
    _arrow(ax, (x_last, 2.15), (x_last, 1.45))
    ax.set_xlim(-0.2, 4 * w + 3 * gap + 0.2); ax.set_ylim(0, 3.6); ax.axis("off")
    _done(fig, "fig_pipeline")


def resonator_diagram():
    """Structure of the SCTN resonator: input neuron and a chain of four neurons with feedback."""
    fig, ax = plt.subplots(figsize=(11, 3.0))
    xs = [1.2, 3.4, 5.2, 7.0, 8.8]
    names = ["Input\nneuron", "N1", "N2", "N3", "N4"]
    for i, (x, n) in enumerate(zip(xs, names)):
        ax.add_patch(Circle((x, 1.5), 0.55, facecolor=GREY if i == 0 else GREEN, edgecolor="#3b4a59", linewidth=1.2))
        ax.text(x, 1.5, n, ha="center", va="center", fontsize=10)
    ax.text(0.0, 1.5, "EEG\nsample", ha="center", va="center", fontsize=10)
    _arrow(ax, (0.3, 1.5), (0.62, 1.5))
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a + 0.58, 1.5), (b - 0.58, 1.5))
    _arrow(ax, (xs[-1] + 0.58, 1.5), (10.4, 1.5))
    ax.text(10.5, 1.5, "output\nspikes", ha="left", va="center", fontsize=10)
    _arrow(ax, (xs[-1], 0.93), (xs[1], 0.93), connectionstyle="arc3,rad=-0.3")
    ax.text((xs[1] + xs[-1]) / 2, 0.45, "feedback (negative weight)", ha="center", fontsize=10)
    ax.text((xs[1] + xs[-1]) / 2, 2.35, "chain of four neurons, each one delays the phase", ha="center", fontsize=10)
    ax.set_xlim(-0.5, 11.6); ax.set_ylim(-0.6, 2.7); ax.set_aspect("equal"); ax.axis("off")
    _done(fig, "fig_resonator")


def classifier_diagram():
    """The three layers of the SCTN classifier."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    _box(ax, 0.0, 0.9, 2.4, 1.6, "Spike counts\n200 time steps\n× 280 resonators")
    _box(ax, 3.2, 0.6, 2.2, 2.2, "Input layer\n280 SCTN neurons\n(gain and bias)", GREEN)
    _box(ax, 6.2, 0.6, 2.2, 2.2, "Hidden layer\n64 SCTN neurons", GREEN)
    _box(ax, 9.2, 0.6, 2.2, 2.2, "Output layer\n2 SCTN neurons\n(mean membrane)", GREEN)
    for a, b, t in ((2.45, 3.15, ""), (5.45, 6.15, "spikes"), (8.45, 9.15, "spikes")):
        _arrow(ax, (a, 1.7), (b, 1.7)); ax.text((a + b) / 2, 1.85, t, ha="center", fontsize=9)
    _arrow(ax, (11.45, 1.7), (12.1, 1.7))
    ax.text(12.2, 1.7, "seizure /\nnon-seizure", ha="left", va="center", fontsize=10)
    ax.set_xlim(-0.2, 13.8); ax.set_ylim(0.3, 3.1); ax.axis("off")
    _done(fig, "fig_classifier")


# ----------------------------------------------------------------------------- EEG and FFT
def raw_channels(eeg, t0, t1, seizures, channels=C.CHANNELS, fs=C.FS):
    """The EEG channels between t0 and t1 (s), with the seizure marked."""
    fig, axs = plt.subplots(len(channels), 1, figsize=(14, 1.1 * len(channels) + 1), sharex=True)
    t = np.arange(int(t0 * fs), int(t1 * fs)) / fs
    for ax, ch in zip(axs, channels):
        ax.plot(t, eeg[ch][int(t0 * fs): int(t1 * fs)] * 1e6, linewidth=0.6)
        _seizure_lines(ax, seizures)
        ax.set_ylabel(ch, rotation=0, ha="right", va="center", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].set_title("EEG (µV) - 10 Bipolar Channels")
    axs[0].legend(loc="upper right", ncol=2, fontsize=8)
    axs[-1].set_xlabel("Time (s)")
    _done(fig, "fig_raw_channels")


def channel_overview(x, t0, t1, seizures, channel, fs=C.FS):
    """Raw signal, spectrogram and FFT of one channel around a seizure."""
    seg = x[int(t0 * fs): int(t1 * fs)] * 1e6
    t = np.arange(len(seg)) / fs + t0
    fig, axs = plt.subplots(1, 3, figsize=(18, 4.5))
    axs[0].plot(t, seg, linewidth=0.7); _seizure_lines(axs[0], seizures)
    axs[0].set_title(f"EEG - Channel {channel}"); axs[0].set_xlabel("Time (s)"); axs[0].set_ylabel("Amplitude (µV)")
    axs[0].legend(loc="upper right")
    f, tt, S = spectrogram(seg, fs, nperseg=fs, noverlap=fs // 2)
    im = axs[1].pcolormesh(tt + t0, f, 10 * np.log10(S + 1e-12), shading="auto", cmap="viridis")
    _seizure_lines(axs[1], seizures)
    axs[1].set_ylim(0, 62); axs[1].set_title("Spectrogram"); axs[1].set_xlabel("Time (s)"); axs[1].set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=axs[1], label="Power (dB)")
    freq = np.fft.rfftfreq(len(seg), 1 / fs)
    axs[2].plot(freq, np.abs(np.fft.rfft(seg)), label="Full")
    for s, e in seizures:
        z = x[int(s * fs): int(e * fs)] * 1e6
        axs[2].plot(np.fft.rfftfreq(len(z), 1 / fs), np.abs(np.fft.rfft(z)), color="red", label="Seizure")
    axs[2].set_xlim(0, 62); axs[2].set_title("FFT"); axs[2].set_xlabel("Frequency (Hz)"); axs[2].set_ylabel("Magnitude")
    axs[2].legend()
    _done(fig, "fig_channel_overview")


def fft_bands(x_minute, fs=C.FS):
    """FFT band spectrogram of a segment: power of each band in 1-second bins."""
    _, _, S = spectrogram(x_minute, fs, noverlap=0, nperseg=fs)
    return np.array([S[int(np.floor(lo)): int(np.ceil(hi))].sum(axis=0) for lo, hi in C.BANDS.values()])


# ----------------------------------------------------------------------------- resonators
def scaling(x_volts, t0, channel, seizures=(), fs=C.FS):
    """A segment before and after the fixed scale and clipping."""
    t = np.arange(len(x_volts)) / fs + t0
    fig, axs = plt.subplots(2, 1, figsize=(14, 5.5), sharex=True)
    axs[0].plot(t, x_volts * 1e6, linewidth=0.7)
    for v in (C.FULL_SCALE_UV, -C.FULL_SCALE_UV):
        axs[0].axhline(v, color="red", linestyle="--", label="Full scale (±100 µV)" if v > 0 else None)
    axs[0].set_title(f"Filtered EEG - Channel {channel}"); axs[0].set_ylabel("Amplitude (µV)")
    axs[1].plot(t, np.clip(x_volts / (C.FULL_SCALE_UV * 1e-6), -1, 1), linewidth=0.7)
    axs[1].set_title("Input of the Resonators - Scaled and Clipped"); axs[1].set_ylabel("Amplitude (normalized)")
    axs[1].set_xlabel("Time (s)"); axs[1].set_ylim(-1.1, 1.1)
    for ax in axs:
        ax.grid(alpha=0.3); _seizure_lines(ax, seizures)
    axs[0].legend(loc="upper left")
    _done(fig, "fig_scaling")


def resonator_output(x_volts, count, f0, t0, channel, seizures=(), fs=C.FS):
    """Input signal and the spike count of one resonator (10 ms bins)."""
    n = len(count)
    fig, axs = plt.subplots(2, 1, figsize=(14, 5.5), sharex=True)
    axs[0].plot(np.arange(len(x_volts)) / fs + t0, np.clip(x_volts / (C.FULL_SCALE_UV * 1e-6), -1, 1), linewidth=0.7)
    axs[0].set_title(f"Signal on Time Domain - Channel {channel}"); axs[0].set_ylabel("Amplitude (normalized)")
    axs[1].plot(np.arange(n) * C.BIN_MS / 1000 + t0, count, linewidth=0.7)
    axs[1].set_title(f"Signal on Spikes Domain - Resonator of {f0} Hz"); axs[1].set_ylabel("Spikes per 10 ms")
    axs[1].set_xlabel("Time (s)")
    for ax in axs:
        ax.grid(alpha=0.3); _seizure_lines(ax, seizures)
    axs[0].legend(loc="upper left")
    _done(fig, "fig_resonator_output")


def _bands_image(ax, img, labels, t0, title, fontsize=9):
    ax.imshow(img, aspect="auto", cmap="jet", origin="lower", extent=[t0, t0 + img.shape[1], 0, len(img)], vmin=0)
    ax.set_yticks(np.arange(0.5, len(img) + 0.5), labels=labels, fontsize=fontsize)
    ax.set_yticks(np.arange(0, len(labels)), minor=True)
    ax.grid(which="minor", color="grey", linestyle="-", linewidth=1)
    ax.set_title(title)


def fft_vs_sctn(fft_img, sctn_img, labels, t0, channel, seizures=()):
    """FFT band spectrogram (top) and SCTN spikegram (bottom) of one channel and one minute."""
    fig, axs = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    _bands_image(axs[0], fft_img, labels, t0, f"(a) FFT band spectrogram (1-s bins) - Channel {channel}")
    _bands_image(axs[1], sctn_img, labels, t0, f"(b) SCTN spikegram (1-s bins) - Channel {channel}")
    for ax in axs:
        ax.set_ylabel("Band")
        for s, e in seizures:
            ax.axvline(s, color="white", linestyle="--", linewidth=1.5)
            ax.axvline(e, color="white", linestyle="--", linewidth=1.5)
    axs[1].set_xlabel("Time (s)")
    _done(fig, "fig_fft_vs_sctn")


def fft_vs_sctn_grid(images, labels, t0, seizures=()):
    """FFT band spectrogram and SCTN spikegram for several channels. images: {channel: (fft, sctn)}."""
    fig, axs = plt.subplots(len(images), 2, figsize=(14, 2.6 * len(images)), sharex=True, squeeze=False)
    for r, (ch, (a, b)) in enumerate(images.items()):
        _bands_image(axs[r, 0], a, labels, t0, f"FFT band spectrogram - {ch}", 8)
        _bands_image(axs[r, 1], b, labels, t0, f"SCTN spikegram - {ch}", 8)
        axs[r, 1].set_yticklabels([])
        for ax in axs[r]:
            for s, e in seizures:
                ax.axvline(s, color="white", linestyle="--", linewidth=1.2)
                ax.axvline(e, color="white", linestyle="--", linewidth=1.2)
    for ax in axs[-1]:
        ax.set_xlabel("Time (s)")
    _done(fig, "fig_fft_vs_sctn_channels")


# ----------------------------------------------------------------------------- classifier
def window_examples(x_seizure, x_non):
    """Classifier input of a seizure window and of a non-seizure window (spike counts minus the mean)."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    v = max(np.abs(x_seizure).max(), np.abs(x_non).max())
    for ax, x, name in zip(axs, (x_non, x_seizure), ("Non-Seizure Window", "Seizure Window")):
        im = ax.imshow(x.T, aspect="auto", cmap="jet", origin="lower", extent=[0, C.WINDOW_S, 0, x.shape[1]], vmin=-v, vmax=v)
        for c in range(len(C.RESONATORS), x.shape[1], len(C.RESONATORS)):
            ax.axhline(c, color="white", linewidth=0.5)
        ax.set_title(f"Classifier Input - {name}"); ax.set_xlabel("Time (s)")
    n = len(C.RESONATORS)
    axs[0].set_yticks(np.arange(n / 2, x_non.shape[1], n), labels=C.CHANNELS, fontsize=8)
    axs[0].set_ylabel("Channel (28 resonators each)")
    fig.colorbar(im, ax=axs, label="Standardized spike count", fraction=0.03, pad=0.02)
    if FIG_DIR is not None:
        fig.savefig(Path(FIG_DIR) / "fig_window_examples.png", dpi=200, bbox_inches="tight")
    plt.show()


def training_curve(history):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(history) + 1), history, marker="o", markersize=3)
    ax.set_title("Training Loss of the SCTN Classifier"); ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss")
    ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
    _done(fig, "fig_training_curve")


def network_activity(rec, i_non, i_seizure):
    """Hidden-layer spikes and output membranes for a non-seizure window and a seizure window."""
    fig, axs = plt.subplots(2, 2, figsize=(14, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    t = np.arange(C.N_BINS) * C.BIN_MS / 1000
    for col, (i, name) in enumerate(((i_non, "Non-Seizure Window"), (i_seizure, "Seizure Window"))):
        tt, nn = np.nonzero(rec["hidden"][i])
        axs[0, col].scatter(t[tt], nn, s=3, color="black")
        axs[0, col].set_title(f"Hidden Layer Spikes - {name}"); axs[0, col].set_ylim(-1, rec["hidden"].shape[2])
        axs[1, col].plot(t, rec["output"][i][:, 0], label="Non-seizure neuron")
        axs[1, col].plot(t, rec["output"][i][:, 1], color="red", label="Seizure neuron")
        axs[1, col].set_title("Membrane Potential of the Output Neurons"); axs[1, col].set_xlabel("Time (s)")
        axs[1, col].grid(alpha=0.3); axs[1, col].legend(loc="upper left", fontsize=8)
    axs[0, 0].set_ylabel("Hidden neuron"); axs[1, 0].set_ylabel("Membrane potential")
    _done(fig, "fig_network_activity")


def detection_timeline(start_s, prob, pred, seizures, detections, title):
    """Classifier output over time for the windows of one recording, in continuous segments."""
    order = np.argsort(start_s)
    t, p, f = np.asarray(start_s)[order], np.asarray(prob)[order], np.asarray(pred)[order]
    cuts = np.flatnonzero(np.diff(t) > 2.5) + 1
    segs = np.split(np.arange(len(t)), cuts)
    fig, axs = plt.subplots(1, len(segs), figsize=(14, 4), sharey=True, squeeze=False,
                            gridspec_kw={"width_ratios": [len(s) for s in segs]})
    for ax, s in zip(axs[0], segs):
        tc = t[s] + C.WINDOW_S / 2
        ax.plot(tc, p[s], marker="o", markersize=3, label="P(seizure)")
        ax.scatter(tc[f[s] == 1], np.full(int((f[s] == 1).sum()), 1.06), marker="s", s=12, color="orange",
                   label="Window classified as seizure")
        for i, (a, b) in enumerate(seizures):
            if a < t[s][-1] + C.WINDOW_S and b > t[s][0]:
                ax.axvspan(a, b, color="red", alpha=0.15, label="Seizure (expert labels)" if i == 0 else None)
        for i, d in enumerate(d for d in detections if t[s][0] <= d <= t[s][-1] + C.WINDOW_S):
            ax.axvline(d, color="green", linewidth=2, label="Detection" if i == 0 else None)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
        ax.set_xlabel("Time (s)"); ax.set_ylim(-0.05, 1.12); ax.grid(alpha=0.3)
        ax.set_title(f"{t[s][0] / 60:.0f} min")
    axs[0, 0].set_ylabel("Classifier output")
    h, l = [], []
    for ax in axs[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=1.08)
    _done(fig, "fig_detection_timeline")


# ----------------------------------------------------------------------------- results
def auc_per_patient(tbl):
    """tbl: DataFrame indexed by patient with one column per method."""
    d = tbl.sort_values(tbl.columns[0], ascending=False)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    x = np.arange(len(d))
    for (name, col), mk in zip(d.items(), ("o", "s", "^", "D")):
        ax.plot(x, col.values, marker=mk, linestyle="none", label=f"{name} (mean {col.mean():.3f})")
    ax.set_xticks(x, [p.replace("chb", "") for p in d.index])
    ax.set_title("AUC per Patient - Leave One Recording Out"); ax.set_xlabel("Patient (chb)"); ax.set_ylabel("AUC")
    ax.set_ylim(0.7, 1.005); ax.grid(alpha=0.3); ax.legend(loc="lower left")
    _done(fig, "fig_auc_per_patient")


def false_detections(tbl):
    """tbl: DataFrame indexed by patient with the false detections per hour of each method."""
    fig, ax = plt.subplots(figsize=(14, 4.5))
    x = np.arange(len(tbl)); w = 0.8 / len(tbl.columns)
    for i, (name, col) in enumerate(tbl.items()):
        ax.bar(x + (i - (len(tbl.columns) - 1) / 2) * w, col.values, w, label=name)
    ax.set_xticks(x, [p.replace("chb", "") for p in tbl.index])
    ax.set_title("False Detections per Hour - Held-Out Data"); ax.set_xlabel("Patient (chb)"); ax.set_ylabel("False detections per hour")
    ax.grid(alpha=0.3, axis="y"); ax.legend()
    _done(fig, "fig_false_detections")


def near_seizures(profiles):
    """profiles: {method: DataFrame with zone, from_s, alarms_per_h}, in steps of one minute around the seizures."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for name, d in profiles.items():
        for ax, zone, sign in zip(axes, ("pre", "post"), (-1, 1)):
            z = d[(d.zone == zone) & (d.from_s < 300)].sort_values("from_s")
            ax.plot(sign * (z.from_s / 60 + 0.5), z.alarms_per_h, marker="o", label=name)
    axes[0].set_title("Before the Seizure Start"); axes[0].set_xlabel("Minutes before the seizure start")
    axes[1].set_title("After the Seizure End"); axes[1].set_xlabel("Minutes after the seizure end")
    axes[0].set_xticks(range(-5, 1), [str(-v) for v in range(-5, 1)]); axes[1].set_xticks(range(0, 6))
    axes[0].set_ylabel("Detections per hour")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend()
    _done(fig, "fig_near_seizures")


def weight_precision(means):
    """means: Series of the mean AUC for 'float', 'bits8', ..., 'bits2'."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(means)), means.values, marker="o")
    ax.set_xticks(range(len(means)), ["Full"] + [k.replace("bits", "") for k in means.index[1:]])
    ax.set_title("SCTN Classifier with Rounded Weights"); ax.set_xlabel("Weight precision (bits)"); ax.set_ylabel("Mean AUC, 24 patients")
    ax.set_ylim(0.75, 1.0); ax.grid(alpha=0.3)
    _done(fig, "fig_weight_precision")
