use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::nn::init::{xavier_uniform, xavier_normal, kaiming_uniform, kaiming_normal};

fn main() {
    println!("=== Weight Initialization ===\n");

    let mut rng = Rng::new(42);
    let shape = &[128, 64];

    // 1. Xavier Uniform
    println!("--- Xavier Uniform [{} x {}] ---", shape[0], shape[1]);
    let w1: Tensor<f64> = xavier_uniform(shape, &mut rng);
    print_stats("Xavier Uniform", &w1);

    // 2. Xavier Normal
    println!("\n--- Xavier Normal [{} x {}] ---", shape[0], shape[1]);
    let w2: Tensor<f64> = xavier_normal(shape, &mut rng);
    print_stats("Xavier Normal", &w2);

    // 3. Kaiming Uniform (for ReLU)
    println!("\n--- Kaiming Uniform [{} x {}] ---", shape[0], shape[1]);
    let w3: Tensor<f64> = kaiming_uniform(shape, &mut rng);
    print_stats("Kaiming Uniform", &w3);

    // 4. Kaiming Normal (for ReLU)
    println!("\n--- Kaiming Normal [{} x {}] ---", shape[0], shape[1]);
    let w4: Tensor<f64> = kaiming_normal(shape, &mut rng);
    print_stats("Kaiming Normal", &w4);

    // 5. Compare ranges
    println!("\n--- Expected Ranges ---");
    let fan_in = shape[0] as f64;
    let fan_out = shape[1] as f64;
    let xavier_limit = (6.0 / (fan_in + fan_out)).sqrt();
    let kaiming_limit = (6.0 / fan_in).sqrt();
    println!("  Xavier Uniform:  [-{:.4}, {:.4}]", xavier_limit, xavier_limit);
    println!("  Kaiming Uniform: [-{:.4}, {:.4}]", kaiming_limit, kaiming_limit);
}

fn print_stats(name: &str, t: &Tensor<f64>) {
    let data = t.as_slice();
    let mean: f64 = data.iter().sum::<f64>() / data.len() as f64;
    let var: f64 = data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / data.len() as f64;
    let min = data.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    println!("  {}: mean={:.6}, std={:.6}, min={:.4}, max={:.4}",
        name, mean, var.sqrt(), min, max);
}
