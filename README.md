# voice-isolation

Removing background noise from my laptop mic with Python, using classic signal processing (no machine learning). I built it in steps to actually understand what's going on, from recording sound to filtering it in the frequency domain.

## How it works

The mic gives 48 000 numbers per second. I cut the recording into short frames (1024 samples, about 21 ms), FFT each frame to see how much of each frequency is in it, turn down the frequencies that are mostly noise, and put the frames back together.

The noise is measured in the first second of the recording, where I stay quiet. That only works well for steady noise (fans, hum), which turned out to be the main limitation (see results).

## Step 1 – recording and high-pass filter

`step1_simple.py` records 5 s from the mic and removes rumble below 80 Hz with a 4th-order Butterworth filter.

![step 1](Step1_specto.png)

The red parallel lines are the harmonics of my voice. The filter only changes the very bottom of the spectrum. The background noise sits at the same frequencies as the voice, so a normal filter can't remove it.

## Step 2 – spectral subtraction

`step2_spectral_subtraction.py` estimates the noise spectrum from the first quiet second and subtracts it from every frame:

```
clean = max(|X|² − α · noise, β · |X|²)
```

α = 2 (subtract a bit extra since the noise fluctuates) and β = 0.02 (a floor so nothing goes negative).

With a fan on it removed about 10 dB of noise (measured on the same quiet second it learned the noise from, so that number is optimistic, see results):

![fan](Step_2_spectro.png)

With the TV on it removed the steady hum but not the TV voices or music, because those change all the time and the method only knows the average noise.

The downside is "musical noise": small random peaks of noise survive and sound like faint bubbling. You can see them as dots in the background.

## Step 3 – Wiener filter

`step3_4_wiener_and_measure.py` uses a Wiener gain instead:

```
gain = SNR / (1 + SNR)
```

where SNR is how much stronger the voice is than the noise at each frequency. The SNR is smoothed over time using the previous frame ("decision-directed" estimation), so single noise peaks can't pop up as bubbles. The gain never goes below 0.1, so it turns down at most 20 dB.

![comparison](Step_2_spectro_noisered_wein.png)

## Results

To measure fairly, I estimate the noise from the start of the recording and check the result at the end, where I'm quiet again. That part isn't used for the estimate.

| Noise source | Method | Noise removed | Voice change |
|---|---|---|---|
| Fan | Spectral subtraction | 4.9 dB | 0.0 dB |
| Fan | Wiener | 13.1 dB | 0.0 dB |
| TV | Spectral subtraction | only the steady hum | – |

Voice change close to 0 dB means the voice wasn't turned down. The Wiener filter removes almost three times as much noise in dB without touching the voice, and without the bubbling.

One thing I noticed: the noise level drops during the first couple of seconds of a recording and comes back later. I think Windows' own mic processing is adjusting itself, which makes the noise estimate a bit less accurate.

## What doesn't work

- Noise that changes (TV, music, other people talking, keyboard clicks) mostly gets through.
- It needs a quiet second at the start to learn the noise.
- It only processes recordings, not live audio.

Modern noise suppression (like RNNoise) uses the same structure (STFT, a gain per frequency, inverse STFT), but a neural network predicts the gain, which lets it handle changing noise too.

## Next

- Run it in real time on the mic
- Compare with RNNoise on the same recordings

## Run it

```
pip install -r requirements.txt
python step1_simple.py
python step2_spectral_subtraction.py
python step3_4_wiener_and_measure.py
```
