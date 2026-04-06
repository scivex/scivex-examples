use scivex::prelude::*;
use scivex::signal::convolution::{convolve, correlate, ConvolveMode};
use scivex::signal::peak::{find_peaks, peak_prominences};

/// Generate a Gaussian bump centered at `center` with given `amplitude` and `width`.
fn gaussian(n: usize, center: f64, amplitude: f64, width: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let x = i as f64;
            amplitude * (-(x - center).powi(2) / (2.0 * width * width)).exp()
        })
        .collect()
}

fn main() {
    println!("=== Peak Detection & Convolution ===\n");

    // --- Build a synthetic signal with known peaks ---
    let n = 200;
    let mut signal = vec![0.0_f64; n];
    let peaks_spec = [(30.0, 5.0, 4.0), (80.0, 8.0, 6.0), (140.0, 3.0, 5.0)];
    for &(center, amp, width) in &peaks_spec {
        let g = gaussian(n, center, amp, width);
        for (s, v) in signal.iter_mut().zip(g.iter()) {
            *s += v;
        }
    }
    let signal_t = Tensor::from_vec(signal.clone(), vec![n]).unwrap();
    println!("Synthetic signal: {} samples, 3 Gaussian peaks", n);

    // --- Find peaks ---
    println!("\n--- Peak Detection ---");
    let peak_indices = find_peaks(&signal_t, Some(2.0), Some(10)).unwrap();
    println!("Peaks (min_height=2.0, min_distance=10):");
    for &idx in &peak_indices {
        println!("  index={:>3}, value={:.4}", idx, signal[idx]);
    }

    // --- Peak prominences ---
    println!("\n--- Peak Prominences ---");
    let proms = peak_prominences(&signal_t, &peak_indices).unwrap();
    for (&idx, prom) in peak_indices.iter().zip(proms.iter()) {
        println!("  peak @ {}: prominence = {:.4}", idx, prom);
    }

    // --- Convolution ---
    println!("\n--- Convolution ---");
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5]).unwrap();
    let kernel = Tensor::from_vec(vec![1.0, 0.0, -1.0], vec![3]).unwrap();
    println!("Signal:  {:?}", a.as_slice());
    println!("Kernel:  {:?}", kernel.as_slice());

    let full = convolve(&a, &kernel, ConvolveMode::Full).unwrap();
    let same = convolve(&a, &kernel, ConvolveMode::Same).unwrap();
    println!("Convolve (Full):  {:?}", full.as_slice());
    println!("Convolve (Same):  {:?}", same.as_slice());

    // --- Cross-correlation ---
    println!("\n--- Cross-Correlation ---");
    let x = Tensor::from_vec(vec![0.0, 0.0, 1.0, 2.0, 1.0, 0.0], vec![6]).unwrap();
    let y = Tensor::from_vec(vec![1.0, 2.0, 1.0], vec![3]).unwrap();
    println!("x: {:?}", x.as_slice());
    println!("y: {:?}", y.as_slice());

    let corr = correlate(&x, &y, ConvolveMode::Full).unwrap();
    let corr_s = corr.as_slice();
    println!("Correlate (Full): {:?}", corr_s);

    let max_idx = corr_s
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    println!("Max correlation at index {} (value={:.4})", max_idx, corr_s[max_idx]);
}
