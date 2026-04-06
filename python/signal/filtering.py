"""Signal Filtering — FIR design, filtering, and spectral analysis with pyscivex."""
import math
import pyscivex as sv


def main():
    print("=== Signal Filtering ===\n")

    # --- Generate Noisy Signal ---
    print("--- Generating Noisy Signal ---")
    fs = 1000.0              # Sampling frequency (Hz)
    duration = 1.0           # Duration (seconds)
    n_samples = int(fs * duration)

    # Build time array and signal manually (no sv.linspace)
    clean_data = []
    for i in range(n_samples):
        t = i / fs
        val = math.sin(2 * math.pi * 5 * t) + 0.5 * math.sin(2 * math.pi * 50 * t)
        clean_data.append(val)

    # Add noise using LCG
    rng_state = 42
    noisy_data = []
    for i in range(n_samples):
        rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        noise = ((rng_state >> 33) / 2147483647.0 - 0.5) * 0.6
        noisy_data.append(clean_data[i] + noise)
    noisy = sv.Tensor(noisy_data)

    print(f"Sample rate:     {fs:.0f} Hz")
    print(f"Duration:        {duration:.1f} s")
    print(f"Samples:         {n_samples}")
    print(f"Signal freqs:    5 Hz (amp 1.0) + 50 Hz (amp 0.5)")
    print(f"Noise std:       ~0.3")
    print()

    # --- Design FIR Low-Pass Filter ---
    print("--- FIR Low-Pass Filter Design ---")
    # firwin_lowpass takes (cutoff_normalized, num_taps)
    # cutoff_normalized = cutoff_freq / (fs/2) = 20/500 = 0.04
    cutoff_norm = 20.0 / (fs / 2.0)
    num_taps = 61
    fir_coeffs = sv.signal.firwin_lowpass(cutoff_norm, num_taps)
    fir_list = fir_coeffs.tolist()
    print(f"Filter type:     FIR low-pass")
    print(f"Cutoff:          20 Hz (normalized: {cutoff_norm:.4f})")
    print(f"Number of taps:  {num_taps}")
    print(f"First 5 coeffs:  {fir_list[:5]}")
    print()

    # --- Apply Filters ---
    print("--- Applying Filters ---")
    a_coeffs = sv.Tensor([1.0])
    filtered_lfilter = sv.signal.lfilter(fir_coeffs, a_coeffs, noisy)
    filtered_filtfilt = sv.signal.filtfilt(fir_coeffs, a_coeffs, noisy)
    print(f"lfilter output length:   {len(filtered_lfilter.tolist())}")
    print(f"filtfilt output length:  {len(filtered_filtfilt.tolist())}")
    print()

    # --- Spectral Analysis ---
    print("--- Spectral Analysis (Periodogram) ---")
    freqs_noisy, psd_noisy = sv.signal.periodogram(noisy)
    freqs_filt, psd_filt = sv.signal.periodogram(filtered_filtfilt)
    print(f"Noisy signal freq bins:    {len(freqs_noisy.tolist())}")
    print(f"Filtered signal freq bins: {len(freqs_filt.tolist())}")
    print()

    # --- Summary ---
    print("--- Summary ---")
    print(f"Original signal: {n_samples} samples at {fs:.0f} Hz")
    print(f"FIR filter: {num_taps} taps, cutoff {cutoff_norm:.4f}")
    print(f"Filtering methods: lfilter (causal), filtfilt (zero-phase)")


if __name__ == "__main__":
    main()
