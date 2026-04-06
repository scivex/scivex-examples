use scivex::prelude::*;
use scivex::signal::wavelet::{dwt, idwt, Wavelet};

fn main() {
    println!("=== Discrete Wavelet Transform ===\n");

    // Create a synthetic signal: step function + small noise
    let n = 64;
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let step = if i < n / 2 { 0.0 } else { 1.0 };
            let noise = ((i * 7 + 3) % 11) as f64 * 0.01 - 0.05;
            step + noise
        })
        .collect();
    let signal_tensor = Tensor::from_vec(signal, vec![n]).unwrap();
    println!("Signal: {} samples (step function + noise)", n);
    println!("  First 8:  {:?}", &signal_tensor.as_slice()[..8]);
    println!("  Last  8:  {:?}", &signal_tensor.as_slice()[n - 8..]);

    // --- Single-level DWT with Haar wavelet ---
    println!("\n--- DWT (Haar) ---");
    let wavelet = Wavelet::Haar;
    let (approx, detail) = dwt(&signal_tensor, wavelet).unwrap();
    println!("Approximation coefficients: shape {:?}", approx.shape());
    println!("  First 5: {:?}", &approx.as_slice()[..5]);
    println!("Detail coefficients:        shape {:?}", detail.shape());
    println!("  First 5: {:?}", &detail.as_slice()[..5]);

    // --- Reconstruction via IDWT ---
    println!("\n--- Reconstruction (IDWT) ---");
    let reconstructed = idwt(&approx, &detail, wavelet).unwrap();
    let max_err = signal_tensor
        .as_slice()
        .iter()
        .zip(reconstructed.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("Reconstructed: {} samples", reconstructed.shape()[0]);
    println!("Max reconstruction error: {:.2e}", max_err);
    assert!(max_err < 1e-10, "Reconstruction should be near-perfect");
    println!("Reconstruction verified!");

    // --- Denoising via coefficient thresholding ---
    println!("\n--- Wavelet Denoising ---");
    let threshold = 0.04;
    let denoised_detail: Vec<f64> = detail
        .as_slice()
        .iter()
        .map(|&v| if v.abs() < threshold { 0.0 } else { v })
        .collect();
    let detail_thresh =
        Tensor::from_vec(denoised_detail, detail.shape().to_vec()).unwrap();
    let zeroed = detail.as_slice().iter().filter(|v| v.abs() < threshold).count();
    println!("Threshold: {}", threshold);
    println!("Zeroed {}/{} detail coefficients", zeroed, detail.shape()[0]);

    let denoised = idwt(&approx, &detail_thresh, wavelet).unwrap();
    let noise_before = noise_energy(&signal_tensor);
    let noise_after = noise_energy(&denoised);
    println!("Signal noise (RMS of diff from ideal step):");
    println!("  Before: {:.6}", noise_before);
    println!("  After:  {:.6}", noise_after);
    println!("\nDone.");
}

fn noise_energy(t: &Tensor<f64>) -> f64 {
    let s = t.as_slice();
    let n = s.len();
    let sum_sq: f64 = s
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let ideal = if i < n / 2 { 0.0 } else { 1.0 };
            (v - ideal) * (v - ideal)
        })
        .sum();
    (sum_sq / n as f64).sqrt()
}
