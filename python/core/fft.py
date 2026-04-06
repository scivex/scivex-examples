"""FFT (Fast Fourier Transform) with pyscivex."""
import math
import pyscivex as sv


def main():
    print("=== FFT (Fast Fourier Transform) ===\n")

    # 1. Create a signal: 5 Hz + 20 Hz sine waves
    n = 128
    sample_rate = 128.0
    signal_data = []
    for i in range(n):
        t = i / sample_rate
        val = math.sin(2 * math.pi * 5 * t) + 0.5 * math.sin(2 * math.pi * 20 * t)
        signal_data.append(val)
    print(f"Signal: {n} samples at {sample_rate} Hz")
    print(f"  Components: 5 Hz (amp=1.0) + 20 Hz (amp=0.5)")

    # 2. Forward FFT — fft_1d expects [N, 2] (real, imag interleaved)
    print("\n--- Forward FFT ---")
    complex_input = []
    for v in signal_data:
        complex_input.append([v, 0.0])  # real + 0j
    signal_complex = sv.Tensor(complex_input)  # shape [N, 2]
    spectrum = sv.fft.fft_1d(signal_complex)
    print(f"  Spectrum shape: {spectrum.shape()}")

    # 3. Find dominant frequencies
    print("\n--- Dominant Frequencies ---")
    spec_list = spectrum.tolist()
    n_freqs = n // 2
    magnitudes = []
    for i in range(n_freqs):
        re = spec_list[i][0]
        im = spec_list[i][1]
        mag = math.sqrt(re * re + im * im) / n
        magnitudes.append(mag)
    peaks = sorted(range(n_freqs), key=lambda i: magnitudes[i], reverse=True)[:5]
    for idx in peaks:
        freq = idx * sample_rate / n
        if magnitudes[idx] > 0.01:
            print(f"  Freq={freq:.1f} Hz, magnitude={magnitudes[idx]:.4f}")

    # 4. Inverse FFT
    print("\n--- Inverse FFT ---")
    reconstructed = sv.fft.ifft_1d(spectrum)
    rec_list = reconstructed.tolist()
    max_err = max(abs(rec_list[i][0] - signal_data[i]) for i in range(n))
    print(f"  Max reconstruction error: {max_err:.2e}")


if __name__ == "__main__":
    main()
