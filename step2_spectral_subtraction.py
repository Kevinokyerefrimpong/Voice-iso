# Step 2: remove background noise with spectral subtraction.
# Stay quiet for the first second, then talk.

import numpy as np
import sounddevice as sd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal

fs = 48000            # samples per second
seconds = 6
noise_seconds = 1.0   # the quiet part we use to measure the noise
alpha = 2.0           # how hard we subtract (1 = exactly the measured noise)
beta = 0.02           # floor, so nothing goes completely silent

# 1. Record
print("Recording... stay quiet for 1 second, then talk")
x = sd.rec(seconds * fs, samplerate=fs, channels=1)
sd.wait()
x = x[:, 0]
print("Done")

# 2. High-pass filter from step 1 (removes rumble below 80 Hz)
sos = signal.butter(4, 80, btype="highpass", fs=fs, output="sos")
x = signal.sosfiltfilt(sos, x)

# 3. STFT: cut into frames of 1024 samples and FFT each one
#    X has one row per frequency and one column per frame
f, t, X = signal.stft(x, fs=fs, nperseg=1024, noverlap=512)
power = np.abs(X) ** 2

# 4. Measure the noise: average power of the frames in the quiet second
quiet = t < noise_seconds
noise_power = np.mean(power[:, quiet], axis=1, keepdims=True)

# 5. Subtract the noise from every frame, but never go below the floor
clean_power = np.maximum(power - alpha * noise_power, beta * power)

# Turn that into a gain between 0 and 1 for each frequency and frame,
# and apply it. The phase stays the same.
gain = np.sqrt(clean_power / (power + 1e-12))
S = gain * X

# 6. Inverse STFT: back to sound
_, y = signal.istft(S, fs=fs, nperseg=1024, noverlap=512)
y = y[:len(x)]

# 7. Save so you can listen
sf.write("original.wav", x, fs)
sf.write("cleaned.wav", y, fs)

# 8. How much quieter did the noise get? (measured in the quiet second)
a,b =int(0.2 * fs),int(0.9 * fs)     # skip the start-up click and the en
reduction_db = 10 * np.log10(np.mean(x[a:b] ** 2) / np.mean(y[a:b] ** 2))
print(f"Noise reduced by about {reduction_db:.1f} dB")

# 9. Spectrograms before and after
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
for ax, data, title in ((ax1, x, "Original"), (ax2, y, "After spectral subtraction")):
    Pxx, freqs, bins, im = ax.specgram(data, Fs=fs, NFFT=4096, noverlap=3072, cmap="jet")
    top = 10 * np.log10(Pxx.max())
    im.set_clim(top - 100, top)
    ax.set_title(title)
    ax.set_ylabel("Frequency [Hz]")
    ax.set_ylim(0, 4000)
ax2.set_xlabel("Time [s]")
plt.show()
