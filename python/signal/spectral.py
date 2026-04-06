"""Spectral analysis with pyscivex."""
import pyscivex as sv
import math

# Generate a signal: sum of two sinusoids
sample_rate = 44100
duration = 0.1  # 100ms
n = int(sample_rate * duration)

signal_data = []
for i in range(n):
    t = i / sample_rate
    # 440 Hz (A4) + 880 Hz (A5)
    sample = 0.5 * math.sin(2 * math.pi * 440 * t) + 0.3 * math.sin(2 * math.pi * 880 * t)
    signal_data.append(sample)

sig = sv.Tensor(signal_data)
print(f"Signal: {n} samples at {sample_rate} Hz")

# STFT (Short-Time Fourier Transform)
try:
    result = sv.signal.stft(sig, 256, 128)
    print(f"STFT complete (window=256, hop=128)")
except Exception as e:
    print(f"STFT: {e}")

# Welch PSD estimate (x, segment_size, overlap)
try:
    freqs, psd = sv.signal.welch(sig, 256, 128)
    print(f"Welch PSD: {len(psd)} frequency bins")
except Exception as e:
    print(f"Welch: {e}")

# Periodogram (just x)
try:
    freqs, power = sv.signal.periodogram(sig)
    print(f"Periodogram: {len(power)} frequency bins")
except Exception as e:
    print(f"Periodogram: {e}")

# MFCC features
try:
    mfcc = sv.signal.mfcc(sig, sample_rate, 13, 128, 1024, 512)
    print(f"MFCC: 13 coefficients extracted")
except Exception as e:
    print(f"MFCC: {e}")
