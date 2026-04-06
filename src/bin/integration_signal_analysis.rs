use scivex::prelude::*;
use scivex::signal::filter::{FirFilter, lfilter};
use scivex::signal::spectral::welch;
use scivex::signal::window::hann;
use scivex::stats::descriptive::{mean, variance};

fn main() {
    println!("=== Integration: Signal Analysis Pipeline ===\n");

    // 1. Generate a noisy signal: 10 Hz sine + 50 Hz sine + noise
    let sample_rate = 1000.0;
    let duration = 1.0;
    let n = (sample_rate * duration) as usize;

    let signal: Vec<f64> = (0..n).map(|i| {
        let t = i as f64 / sample_rate;
        let clean = (2.0 * std::f64::consts::PI * 10.0 * t).sin()
            + 0.5 * (2.0 * std::f64::consts::PI * 50.0 * t).sin();
        let noise = ((i * 7 + 3) % 100) as f64 / 100.0 * 0.3 - 0.15;
        clean + noise
    }).collect();

    println!("--- Raw Signal Statistics ---");
    println!("  Samples: {}", n);
    println!("  Mean:     {:.6}", mean(&signal).unwrap());
    println!("  Variance: {:.6}", variance(&signal).unwrap());

    // 2. Apply window function
    let window: Tensor<f64> = hann(256).unwrap();
    println!("\n--- Hann Window ---");
    println!("  Length: {}", window.as_slice().len());
    println!("  First 5: {:?}", &window.as_slice()[..5]);

    // 3. Low-pass filter to remove the 50 Hz component
    let signal_tensor = Tensor::from_vec(signal.clone(), vec![n]).unwrap();
    let coeffs = FirFilter::low_pass(0.03, 64).unwrap();
    let a = Tensor::from_vec(vec![1.0_f64], vec![1]).unwrap();
    let filtered = lfilter(&coeffs, &a, &signal_tensor).unwrap();

    let filtered_slice = filtered.as_slice();
    println!("\n--- After Low-Pass Filter (cutoff=30Hz) ---");
    println!("  Samples: {}", filtered_slice.len());
    println!("  Mean:     {:.6}", mean(filtered_slice).unwrap());
    println!("  Variance: {:.6}", variance(filtered_slice).unwrap());

    // 4. Power spectral density of original and filtered signals
    let segment = 256;
    let overlap = 128;
    let (_, psd_original) = welch(&signal_tensor, segment, overlap).unwrap();
    let (_, psd_filtered) = welch(&filtered, segment, overlap).unwrap();

    println!("\n--- Power Spectral Density ---");
    println!("  Original PSD bins: {}", psd_original.as_slice().len());
    println!("  Filtered PSD bins: {}", psd_filtered.as_slice().len());

    // Show energy comparison
    let orig_energy: f64 = psd_original.as_slice().iter().sum();
    let filt_energy: f64 = psd_filtered.as_slice().iter().sum();
    println!("  Original total energy: {:.4}", orig_energy);
    println!("  Filtered total energy: {:.4}", filt_energy);
    println!("  Energy ratio: {:.4}", filt_energy / orig_energy);
}
