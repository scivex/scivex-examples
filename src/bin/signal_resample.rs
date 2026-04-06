use scivex::prelude::*;
use scivex::signal::resample::resample;

fn main() {
    println!("=== Signal Resampling ===\n");

    // Create a simple signal: 1 Hz sine at 10 Hz sample rate
    let fs = 10.0;
    let duration = 1.0;
    let n = (fs * duration) as usize;
    let signal_data: Vec<f64> = (0..n).map(|i| {
        let t = i as f64 / fs;
        (2.0 * std::f64::consts::PI * t).sin()
    }).collect();
    let signal = Tensor::from_vec(signal_data, vec![n]).unwrap();

    println!("Original: {} samples at {} Hz", n, fs);
    let orig = signal.as_slice();
    println!("  First 5: [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]",
        orig[0], orig[1], orig[2], orig[3], orig[4]);

    // Upsample to 30 samples (3x)
    let upsampled = resample(&signal, 30).unwrap();
    let up = upsampled.as_slice();
    println!("\nUpsampled to 30 samples (3x):");
    println!("  Length: {}", up.len());
    println!("  First 5: [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]",
        up[0], up[1], up[2], up[3], up[4]);

    // Downsample to 5 samples (0.5x)
    let downsampled = resample(&signal, 5).unwrap();
    let down = downsampled.as_slice();
    println!("\nDownsampled to 5 samples (0.5x):");
    println!("  Length: {}", down.len());
    println!("  Values: [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]",
        down[0], down[1], down[2], down[3], down[4]);
}
