"""Constants of the seizure detection pipeline."""

FS = 256                         # EEG sampling rate (Hz)
FULL_SCALE_UV = 100.0            # fixed input scale of the resonators (microvolts)
FILTER_BAND = (0.5, 62.0)        # band-pass filter (Hz)

# The 10 bipolar channels
CHANNELS = ["FT9-FT10", "T7-P7", "T8-P8", "P7-O1", "F7-T7",
            "P8-O2", "CZ-PZ", "P3-O1", "FP1-F7", "C4-P4"]

# EEG bands and the resonance frequencies of the resonators (Hz)
BANDS = {"Delta": (0.5, 4.0), "Theta": (4.0, 8.0), "Alpha": (8.0, 14.0), "Beta": (14.0, 32.0)}
BAND_RESONATORS = {
    "Delta": [1.1, 1.3, 1.6, 1.9, 2.2, 2.5, 2.88, 3.05, 3.39, 3.7],
    "Theta": [4.12, 4.62, 5.09, 5.45, 5.87, 6.36, 6.8, 7.6],
    "Alpha": [8.6, 10.5, 11.5, 12.8],
    "Beta": [16.6, 19.4, 22.0, 24.8, 28.4, 30.5],
}
RESONATORS = [f for b in BANDS for f in BAND_RESONATORS[b]]      # 28 per channel
SLOW_CLK, FAST_CLK = 15_360, 153_600                             # resonator clocks (Hz)


def clk_of(f0):
    """Resonators below 10 Hz use the slow clock, the rest use the fast clock."""
    return SLOW_CLK if f0 < 10 else FAST_CLK


WARMUP_S = 5                     # zeros given to a resonator before the data
WINDOW_S = 2.0                   # window length (s)
STEP_S = 1.0                     # 50% overlap
BIN_MS = 10.0                    # spike-count bin
N_BINS = int(WINDOW_S * 1000 / BIN_MS)                           # 200 time steps per window
GUARD_S = 5 * 60                 # guard band around a seizure
SAMPLING_SEED = 42               # random choice of the non-seizure minutes
DETECTION_RUN = 5                # consecutive seizure windows for a detection
