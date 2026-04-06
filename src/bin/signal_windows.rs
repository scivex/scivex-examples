use scivex::signal::window;
use scivex::core::tensor::Tensor;

fn main() {
    println!("=== Signal Processing: Window Functions ===\n");

    let n = 64;

    // Generate different windows
    let hann: Tensor<f64> = window::hann(n).unwrap();
    let hamming: Tensor<f64> = window::hamming(n).unwrap();
    let blackman: Tensor<f64> = window::blackman(n).unwrap();

    println!("Window functions (n={}):", n);
    println!("  Hann:     first={:.4}, mid={:.4}, last={:.4}",
        hann.as_slice()[0], hann.as_slice()[n/2], hann.as_slice()[n-1]);
    println!("  Hamming:  first={:.4}, mid={:.4}, last={:.4}",
        hamming.as_slice()[0], hamming.as_slice()[n/2], hamming.as_slice()[n-1]);
    println!("  Blackman: first={:.4}, mid={:.4}, last={:.4}",
        blackman.as_slice()[0], blackman.as_slice()[n/2], blackman.as_slice()[n-1]);

    // Sum of window (useful for overlap-add)
    let hann_sum: f64 = hann.as_slice().iter().sum();
    let hamming_sum: f64 = hamming.as_slice().iter().sum();
    println!("\nWindow sums (n={}):", n);
    println!("  Hann:    {:.2}", hann_sum);
    println!("  Hamming: {:.2}", hamming_sum);
}
