# Step 1: record from the mic, remove low rumble, save and compare.

import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal

fs = 48000      # samples per second
seconds = 5

# 1. Record (stay quiet for the first 2 seconds, then talk)
print("Recording...")
x = sd.rec(seconds * fs, samplerate=fs, channels=1)
sd.wait()
x = x[:, 0]     # make it a simple 1D array
print("Done")

# 2. High-pass filter: remove everything below 80 Hz
sos = signal.butter(4, 80, btype="highpass", fs=fs, output="sos")
y = signal.sosfiltfilt(sos, x)

# 3. Save both versions so you can listen to them
sf.write("original.wav", x, fs)
sf.write("highpass.wav", y, fs)

# 4. Show spectrograms before and after
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
ax1.specgram(x, Fs=fs, NFFT=1024, noverlap=512)
ax1.set_title("Original")
ax2.specgram(y, Fs=fs, NFFT=1024, noverlap=512)
ax2.set_title("High-pass 80 Hz")
ax2.set_xlabel("Time [s]")
for ax in (ax1, ax2):
    ax.set_ylabel("Frequency [Hz]")
    ax.set_ylim(0, 4000)    # zoom in on where the voice is
plt.show()
