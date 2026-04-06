use scivex::core::tensor::Tensor;
use scivex::signal::features::{mel_spectrogram, mfcc};

fn main() {
    println!("=== Signal Processing: MFCC & Mel Spectrogram ===\n");

    // Generate a synthetic audio signal (440 Hz tone at 16000 Hz sample rate)
    let sample_rate = 16000.0;
    let duration = 0.5; // 500ms
    let n_samples = (sample_rate * duration) as usize;
    let signal_data: Vec<f64> = (0..n_samples).map(|i| {
        let t = i as f64 / sample_rate;
        (2.0 * std::f64::consts::PI * 440.0 * t).sin()
    }).collect();
    let signal = Tensor::from_vec(signal_data, vec![n_samples]).unwrap();
    println!("Signal: {} samples at {} Hz ({:.0}ms)", n_samples, sample_rate, duration * 1000.0);

    // Mel spectrogram
    let n_fft = 512;
    let hop_size = 160;
    let n_mels = 40;
    let mel_spec = mel_spectrogram(&signal, sample_rate, n_fft, hop_size, n_mels).unwrap();
    println!("\nMel spectrogram shape: {:?}", mel_spec.shape());
    println!("  ({} mel bands x {} time frames)", n_mels, mel_spec.shape()[1]);

    // MFCC
    let n_mfcc = 13;
    let mfcc_result = mfcc(&signal, sample_rate, n_mfcc, n_mels, n_fft, hop_size).unwrap();
    println!("\nMFCC shape: {:?}", mfcc_result.shape());
    println!("  ({} coefficients x {} time frames)", n_mfcc, mfcc_result.shape()[1]);

    // Show first frame of MFCCs
    let first_frame: Vec<f64> = mfcc_result.as_slice()[..n_mfcc].to_vec();
    print!("  First frame: [");
    for (i, v) in first_frame.iter().enumerate() {
        if i > 0 { print!(", "); }
        print!("{:.2}", v);
    }
    println!("]");
}
