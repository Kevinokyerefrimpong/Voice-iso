"""
Step 1: Record from the microphone, remove low-frequency rumble with a
high-pass filter, save both versions and plot spectrograms before/after.

Usage:
    python step1_record_and_highpass.py              # record 5 s from the mic
    python step1_record_and_highpass.py --seconds 8  # record 8 s
    python step1_record_and_highpass.py --file in.wav  # use an existing file
"""

import argparse
import os

import numpy as np
import soundfile as sf
from scipy import signal
import matplotlib.pyplot as plt

FS = 48000          # sample rate [Hz]
CUTOFF_HZ = 80      # high-pass cutoff [Hz]
FILTER_ORDER = 2    # Butterworth order
OUT_DIR = "output"


def record(seconds: float, fs: int) -> np.ndarray:
    """Record mono audio from the default microphone."""
    import sounddevice as sd  # imported here so --file works without a mic

    print(f"Recording {seconds} s ... start talking (stay quiet the first 2 s)")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    print("Done.")
    return audio[:, 0]


def highpass(x: np.ndarray, fs: int, cutoff: float, order: int) -> np.ndarray:
    """Butterworth high-pass filter.

    Second-order sections (sos) are numerically more stable than (b, a).
    sosfiltfilt runs the filter forwards and backwards -> zero phase shift.
    (For real-time use we will switch to sosfilt later, which is causal.)
    """
    sos = signal.butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def plot_spectrograms(x: np.ndarray, y: np.ndarray, fs: int, path: str) -> None:
    """Plot spectrograms of the original and filtered signal on top of each other."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, data, title in zip(axes, (x, y), ("Original", f"High-pass {CUTOFF_HZ} Hz")):
        f, t, Sxx = signal.spectrogram(data, fs=fs, window="hann",
                                       nperseg=1024, noverlap=512)
        Sxx_db = 10 * np.log10(Sxx + 1e-12)      # power in dB, avoid log(0)
        vmax = Sxx_db.max()
        im = ax.pcolormesh(t, f, Sxx_db, shading="auto",
                           vmin=vmax - 80, vmax=vmax, cmap="magma")
        ax.set_yscale("symlog", linthresh=100)    # see the low frequencies clearly
        ax.set_ylim(20, fs / 2)
        ax.set_ylabel("Frequency [Hz]")
        ax.set_title(title)
    axes[-1].set_xlabel("Time [s]")
    fig.colorbar(im, ax=axes, label="Power [dB]")
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--file", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.file:
        x, fs = sf.read(args.file, dtype="float32")
        if x.ndim > 1:            # stereo -> mono
            x = x.mean(axis=1)
    else:
        fs = FS
        x = record(args.seconds, fs)

    y = highpass(x, fs, CUTOFF_HZ, FILTER_ORDER)

    sf.write(os.path.join(OUT_DIR, "original.wav"), x, fs)
    sf.write(os.path.join(OUT_DIR, "highpass.wav"), y, fs)
    plot_spectrograms(x, y, fs, os.path.join(OUT_DIR, "step1_spectrogram.png"))


if __name__ == "__main__":
    main()
