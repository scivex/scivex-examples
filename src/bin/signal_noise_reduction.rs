use scivex::prelude::*;
use scivex::core::random::{Rng, normal};
use scivex::signal::filter::{FirFilter, filtfilt, lfilter};

fn main() {
    println!("=== Signal Noise Reduction ===\n");

    // 1. Create a clean sine wave (10 Hz, sampled at 1000 Hz)
    let fs = 1000.0_f64;
    let n = 1000;
    let clean: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            (2.0 * std::f64::consts::PI * 10.0 * t).sin()
        })
        .collect();
    let clean_t = Tensor::from_vec(clean, vec![n]).unwrap();
    println!("Clean signal: 10 Hz sine, {} samples at {} Hz", n, fs);

    // 2. Add random noise
    let mut rng = Rng::new(42);
    let noise = normal::<f64>(&mut rng, vec![n], 0.0, 0.5);
    let noisy_data: Vec<f64> = clean_t
        .as_slice()
        .iter()
        .zip(noise.as_slice().iter())
        .map(|(c, n)| c + n)
        .collect();
    let noisy_t = Tensor::from_vec(noisy_data, vec![n]).unwrap();
    println!("Added Gaussian noise (std=0.5), noisy RMS: {:.4}\n", rms(&noisy_t));

    // 3. Design a low-pass FIR filter (cutoff = 0.04 normalized, i.e. 20 Hz)
    let num_taps = 61;
    let cutoff = 0.04; // 20 Hz / 500 Hz Nyquist = 0.04
    let coeffs = FirFilter::low_pass(cutoff, num_taps).unwrap();
    println!("Low-pass FIR filter: {} taps, cutoff={} (normalized)", num_taps, cutoff);

    // 4. Apply causal filter (lfilter)
    let a = Tensor::from_vec(vec![1.0_f64], vec![1]).unwrap();
    let causal = lfilter(&coeffs, &a, &noisy_t).unwrap();
    let causal_err = max_error(&clean_t, &causal);
    let causal_snr = snr(&clean_t, &causal);
    println!("\nlfilter (causal):");
    println!("  Max error vs clean: {:.4}", causal_err);
    println!("  SNR:                {:.2} dB", causal_snr);

    // 5. Apply zero-phase filter (filtfilt)
    let zerophase = filtfilt(&coeffs, &a, &noisy_t).unwrap();
    let zp_err = max_error(&clean_t, &zerophase);
    let zp_snr = snr(&clean_t, &zerophase);
    println!("\nfiltfilt (zero-phase):");
    println!("  Max error vs clean: {:.4}", zp_err);
    println!("  SNR:                {:.2} dB", zp_snr);

    // 6. Compare
    let noisy_snr = snr(&clean_t, &noisy_t);
    println!("\n--- Comparison ---");
    println!("  Noisy signal SNR:      {:.2} dB", noisy_snr);
    println!("  Causal filtered SNR:   {:.2} dB", causal_snr);
    println!("  Zero-phase filtered SNR: {:.2} dB", zp_snr);

    // 7. Band-pass filter design
    println!("\n=== Band-pass Filter ===\n");
    let bp = FirFilter::band_pass::<f64>(0.1, 0.3, 51).unwrap();
    println!("Band-pass FIR: 51 taps, passband [0.1, 0.3] normalized");
    println!("  First 5 coefficients: {:?}", &bp.as_slice()[..5]);
}

fn rms(t: &Tensor<f64>) -> f64 {
    let s = t.as_slice();
    let sum_sq: f64 = s.iter().map(|x| x * x).sum();
    (sum_sq / s.len() as f64).sqrt()
}

fn max_error(a: &Tensor<f64>, b: &Tensor<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice().iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn snr(clean: &Tensor<f64>, signal: &Tensor<f64>) -> f64 {
    let s = clean.as_slice();
    let n: Vec<f64> = s.iter().zip(signal.as_slice().iter()).map(|(c, x)| c - x).collect();
    let sig_pow: f64 = s.iter().map(|x| x * x).sum::<f64>() / s.len() as f64;
    let noise_pow: f64 = n.iter().map(|x| x * x).sum::<f64>() / n.len() as f64;
    10.0 * (sig_pow / noise_pow).log10()
}
