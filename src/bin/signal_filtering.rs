use scivex::prelude::*;
use scivex::signal::filter::{FirFilter, lfilter};

fn main() {
    println!("=== Digital Filtering ===\n");

    // Design a low-pass FIR filter
    let num_taps = 51;
    let cutoff = 0.3; // Normalized frequency
    let coeffs = FirFilter::low_pass(cutoff, num_taps).unwrap();
    println!("FIR Low-pass filter:");
    println!("  Taps:   {}", num_taps);
    println!("  Cutoff: {} (normalized)", cutoff);
    println!("  First 5 coefficients: {:?}\n", &coeffs.as_slice()[..5]);

    // Create a signal: 5 Hz + 50 Hz components
    let fs = 1000.0_f64;
    let n = 1000;
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            (2.0 * std::f64::consts::PI * 5.0 * t).sin()
                + 0.5 * (2.0 * std::f64::consts::PI * 50.0 * t).sin()
        })
        .collect();
    let signal_tensor = Tensor::from_vec(signal, vec![n]).unwrap();

    println!("Input signal: 5 Hz + 50 Hz, {} samples at {} Hz", n, fs);

    // Apply the filter (FIR: b = coeffs, a = [1.0])
    let a = Tensor::from_vec(vec![1.0_f64], vec![1]).unwrap();
    let filtered = lfilter(&coeffs, &a, &signal_tensor).unwrap();
    println!("Filtered signal: {} samples", filtered.shape()[0]);

    let input_rms = rms(&signal_tensor);
    let output_rms = rms(&filtered);
    println!("  Input  RMS: {:.4}", input_rms);
    println!("  Output RMS: {:.4} (50 Hz component attenuated)", output_rms);
}

fn rms(t: &Tensor<f64>) -> f64 {
    let s = t.as_slice();
    let sum_sq: f64 = s.iter().map(|x| x * x).sum();
    (sum_sq / s.len() as f64).sqrt()
}
