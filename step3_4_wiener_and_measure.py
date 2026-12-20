# Step 3 + 4: a smoother noise filter (Wiener), and a fair measurement.
#
# How to record (8 seconds):
#   0.0 - 1.5 s  stay quiet   (used to measure the noise)
#   1.5 - 5.5 s  talk
#   5.5 - 8.0 s  stay quiet   (used to check the result - NOT used for the noise estimate)
# Keep the noise source (fan, TV...) on the whole time.

import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal

fs = 48000
seconds = 8
noise_seconds = 1.0
nper, nover = 1024, 512

# 1. Record
print("Recording 8 s: quiet - talk - quiet")
x = sd.rec(seconds * fs, samplerate=fs, channels=1)
sd.wait()
x = x[:, 0]
print("Done")

# 2. High-pass filter (step 1)
sos = signal.butter(4, 80, btype="highpass", fs=fs, output="sos")
x = signal.sosfiltfilt(sos, x)

# 3. STFT and noise estimate (step 2)
f, t, X = signal.stft(x, fs=fs, nperseg=nper, noverlap=nover)
power = np.abs(X) ** 2
noise_power = np.mean(power[:, t < noise_seconds], axis=1)

# 4a. Method from step 2: spectral subtraction
alpha, beta = 2.0, 0.02
clean_power = np.maximum(power - alpha * noise_power[:, None], beta * power)
gain_ss = np.sqrt(clean_power / (power + 1e-12))

# 4b. Step 3: Wiener filter with "decision-directed" smoothing
#     snr  = how much louder the voice is than the noise, at each frequency
#     gain = snr / (1 + snr)   -> close to 1 for voice, close to 0 for noise
#     The snr is smoothed over time using the previous frame,
#     so single random noise peaks can't pop up as "bubbles".
a = 0.98          # how much we trust the previous frame (0.9 - 0.99)
g_min = 0.1       # never turn down more than 20 dB
gain_w = np.zeros_like(power)
prev_clean = noise_power.copy()
for m in range(power.shape[1]):
    snr_now = np.maximum(power[:, m] / noise_power - 1, 0)
    snr = a * prev_clean / noise_power + (1 - a) * snr_now
    g = np.maximum(snr / (1 + snr), g_min)
    gain_w[:, m] = g
    prev_clean = (g ** 2) * power[:, m]

# 5. Back to sound
def apply(gain):
    _, y = signal.istft(gain * X, fs=fs, nperseg=nper, noverlap=nover)
    return y[:len(x)]

y_ss = apply(gain_ss)
y_w = apply(gain_w)

# 6. Step 4: measure fairly
def level_change(a_sig, b_sig, start, end):
    i, j = int(start * fs), int(end * fs)
    return 10 * np.log10(np.mean(a_sig[i:j] ** 2) / np.mean(b_sig[i:j] ** 2))

print()
print("                        Spectral sub.   Wiener")
print(f"Noise removed (6.8-7.9 s)    {level_change(x, y_ss, 6.8, 7.9):5.1f} dB     {level_change(x, y_w, 6.8, 7.9):5.1f} dB")
print(f"Voice change  (2-5 s)      {level_change(x, y_ss, 2.0, 5.0):5.1f} dB     {level_change(x, y_w, 2.0, 5.0):5.1f} dB")
print("(Noise removed: higher is better. Voice change: close to 0 is best.)")

# 7. Save all three at the same volume so you can compare by ear
peak = np.max(np.abs(x))
sf.write("original.wav", 0.9 * x / peak, fs)
sf.write("spectral_subtraction.wav", 0.9 * y_ss / peak, fs)
sf.write("wiener.wav", 0.9 * y_w / peak, fs)

# 8. Spectrograms
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
for ax, data, title in zip(axes, (x, y_ss, y_w), ("Original", "Spectral subtraction (step 2)", "Wiener filter (step 3)")):
    Pxx, freqs, bins, im = ax.specgram(data, Fs=fs, NFFT=4096, noverlap=3072, cmap="jet")
    top = 10 * np.log10(Pxx.max())
    im.set_clim(top - 80, top)
    ax.set_title(title)
    ax.set_ylabel("Frequency [Hz]")
    ax.set_ylim(0, 4000)
axes[-1].set_xlabel("Time [s]")
plt.tight_layout()
plt.show()
