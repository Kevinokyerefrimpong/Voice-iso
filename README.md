# Voice-iso (WIP)


Trying to remove background noise from my laptop mic with Python. No machine learning (yet), just filters and FFTs. Still working on it.

## Step 1

Records 5 s from the mic, high-passes it at 80 Hz to get rid of rumble, and plots a spectrogram before and after.

![spectrogram](step1_spectrogram.png)

You can see the harmonics of my voice as the red lines, and they go up when I raised my pitch around 2 s. The filter only does something at the very bottom. The yellow background is mostly fan noise and that's still there, so that's the next thing to deal with.

## Next

Spectral subtraction. I stay quiet for the first second of the recording, use that to estimate what the noise looks like, and subtract it from the rest.

## Running it

pip install -r requirements.txt
python step1_simple.py
