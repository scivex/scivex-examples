//! Basic FFT operations: forward/inverse transforms for complex and real data.
//!
//! Run with: `cargo run --bin fft_basics`

use scivex::core::fft;
use scivex::core::tensor::Tensor;

fn main() {
    println!("=== FFT Basics ===\n");

    // ------------------------------------------------------------------
    // 1. Complex-to-complex FFT / IFFT round-trip
    // ------------------------------------------------------------------
    println!("--- Complex FFT round-trip ---\n");

    // Complex input: [(1,0), (0,1), (-1,0), (0,-1)]
    let complex_signal =
        Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0], vec![4, 2]).unwrap();
    println!("Input (complex): {complex_signal}");

    let spectrum = fft::fft(&complex_signal).unwrap();
    println!("FFT spectrum:    {spectrum}");

    let recovered = fft::ifft(&spectrum).unwrap();
    println!("IFFT recovered:  {recovered}\n");

    // ------------------------------------------------------------------
    // 2. Real-to-complex FFT (rfft) / IRFFT round-trip
    // ------------------------------------------------------------------
    println!("--- Real FFT round-trip ---\n");

    let real_signal = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![8]).unwrap();
    println!("Input (real): {real_signal}");

    let rspectrum = fft::rfft(&real_signal).unwrap();
    println!("RFFT spectrum (N/2+1 bins): {rspectrum}");

    let rrecovered = fft::irfft(&rspectrum, 8).unwrap();
    println!("IRFFT recovered: {rrecovered}\n");

    // ------------------------------------------------------------------
    // 3. FFT of known signals
    // ------------------------------------------------------------------
    println!("--- Known signals ---\n");

    // DC signal (all ones) -> only bin 0 is non-zero
    let dc = Tensor::from_vec(vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], vec![4, 2]).unwrap();
    let dc_fft = fft::fft(&dc).unwrap();
    println!("DC signal FFT:  {dc_fft}");
    println!("  (expect bin 0 = (4, 0), rest = (0, 0))\n");

    // Impulse -> flat spectrum
    let mut impulse_data = vec![0.0; 16];
    impulse_data[0] = 1.0;
    let impulse = Tensor::from_vec(impulse_data, vec![8, 2]).unwrap();
    let impulse_fft = fft::fft(&impulse).unwrap();
    println!("Impulse FFT:    {impulse_fft}");
    println!("  (expect all bins = (1, 0))\n");

    // ------------------------------------------------------------------
    // 4. 2D FFT
    // ------------------------------------------------------------------
    println!("--- 2D FFT ---\n");

    // 4x4 complex matrix (real part 1..16, imag 0)
    let mut data_2d = Vec::with_capacity(4 * 4 * 2);
    for i in 1..=16 {
        data_2d.push(i as f64);
        data_2d.push(0.0);
    }
    let input_2d = Tensor::from_vec(data_2d, vec![4, 4, 2]).unwrap();
    println!("2D input:\n{input_2d}");

    let spectrum_2d = fft::fft2(&input_2d).unwrap();
    println!("FFT2 spectrum:\n{spectrum_2d}");

    let recovered_2d = fft::ifft2(&spectrum_2d).unwrap();
    println!("IFFT2 recovered:\n{recovered_2d}");

    // ------------------------------------------------------------------
    // 5. 2D Real FFT
    // ------------------------------------------------------------------
    println!("--- 2D Real FFT ---\n");

    let real_2d: Vec<f64> = (0..16).map(f64::from).collect();
    let input_r2d = Tensor::from_vec(real_2d, vec![4, 4]).unwrap();
    println!("2D real input:\n{input_r2d}");

    let spectrum_r2d = fft::rfft2(&input_r2d).unwrap();
    println!("RFFT2 spectrum:\n{spectrum_r2d}");

    println!("\n=== Done ===");
}
