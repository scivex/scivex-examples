use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::ml::preprocessing::{StandardScaler, MinMaxScaler};
use scivex::prelude::Transformer;
use scivex::ml::feature_engineering::PolynomialFeatures;

fn main() {
    println!("=== ML Preprocessing ===\n");

    let mut rng = Rng::new(42);

    // Create sample data with different scales
    let n = 20;
    let x_data: Vec<f64> = (0..n * 3).map(|i| {
        match i % 3 {
            0 => rng.next_f64() * 1000.0,       // feature 1: [0, 1000]
            1 => rng.next_f64() * 0.01,          // feature 2: [0, 0.01]
            _ => rng.next_f64() * 50.0 - 25.0,   // feature 3: [-25, 25]
        }
    }).collect();

    let x = Tensor::from_vec(x_data, vec![n, 3]).unwrap();

    // Print original stats
    println!("--- Original Data ---");
    for col in 0..3 {
        let vals: Vec<f64> = (0..n).map(|i| x.as_slice()[i * 3 + col]).collect();
        let mean: f64 = vals.iter().sum::<f64>() / n as f64;
        let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        println!("  Feature {}: mean={:.2}, min={:.2}, max={:.2}", col, mean, min, max);
    }

    // 1. StandardScaler: zero mean, unit variance
    println!("\n--- StandardScaler ---");
    let mut scaler = StandardScaler::new();
    scaler.fit(&x).unwrap();
    let x_scaled = scaler.transform(&x).unwrap();

    for col in 0..3 {
        let vals: Vec<f64> = (0..n).map(|i| x_scaled.as_slice()[i * 3 + col]).collect();
        let mean: f64 = vals.iter().sum::<f64>() / n as f64;
        let var: f64 = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        println!("  Feature {}: mean={:.4}, var={:.4}", col, mean, var);
    }

    // 2. MinMaxScaler: scale to [0, 1]
    println!("\n--- MinMaxScaler ---");
    let mut minmax = MinMaxScaler::new();
    minmax.fit(&x).unwrap();
    let x_minmax = minmax.transform(&x).unwrap();

    for col in 0..3 {
        let vals: Vec<f64> = (0..n).map(|i| x_minmax.as_slice()[i * 3 + col]).collect();
        let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        println!("  Feature {}: min={:.4}, max={:.4}", col, min, max);
    }

    // 3. Polynomial features
    println!("\n--- Polynomial Features (degree=2) ---");
    let x_small = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![2, 2],
    ).unwrap();

    let mut poly = PolynomialFeatures::new(2, true, false).unwrap();
    poly.fit(&x_small).unwrap();
    let x_poly = poly.transform(&x_small).unwrap();

    println!("  Input:  {:?} (shape {:?})", x_small.as_slice(), x_small.shape());
    println!("  Output: {:?} (shape {:?})", x_poly.as_slice(), x_poly.shape());
    println!("  Features: 1, x1, x2, x1², x1·x2, x2²");
}
