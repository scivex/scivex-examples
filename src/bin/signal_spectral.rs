use scivex::prelude::*;
use scivex::core::fft::rfft;

fn main() {
    println!("=== Spectral Analysis ===\n");

    let fs = 1024.0_f64;
    let n = 1024;

    // Signal: 100 Hz + 250 Hz
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            (2.0 * std::f64::consts::PI * 100.0 * t).sin()
                + 0.5 * (2.0 * std::f64::consts::PI * 250.0 * t).sin()
        })
        .collect();
    let signal_tensor = Tensor::from_vec(signal, vec![n]).unwrap();

    println!("Signal: sin(2π·100t) + 0.5·sin(2π·250t)");
    println!("Sample rate: {} Hz, {} samples\n", fs, n);

    // Compute real FFT
    let spectrum = rfft(&signal_tensor).unwrap();
    let spec_data = spectrum.as_slice();
    let half = spectrum.shape()[0];

    println!("FFT computed: {} complex coefficients", half);

    // Find peak frequencies by magnitude
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for i in 1..half - 1 {
        let mag = (spec_data[i * 2].powi(2) + spec_data[i * 2 + 1].powi(2)).sqrt();
        let prev_mag = (spec_data[(i - 1) * 2].powi(2) + spec_data[(i - 1) * 2 + 1].powi(2)).sqrt();
        let next_mag = (spec_data[(i + 1) * 2].powi(2) + spec_data[(i + 1) * 2 + 1].powi(2)).sqrt();
        if mag > prev_mag && mag > next_mag && mag > 10.0 {
            let freq = i as f64 * fs / n as f64;
            peaks.push((freq, mag));
        }
    }

    println!("Detected peaks:");
    for (freq, mag) in &peaks {
        println!("  {:.1} Hz (magnitude: {:.2})", freq, mag);
    }
}
