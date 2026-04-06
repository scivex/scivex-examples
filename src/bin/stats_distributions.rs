use scivex::stats::distributions::{Normal, Distribution};

fn main() {
    println!("=== Probability Distributions ===\n");

    // Normal distribution
    let normal = Normal::new(0.0, 1.0).unwrap();
    println!("Standard Normal N(0,1):");
    println!("  PDF(0.0) = {:.6}", normal.pdf(0.0));
    println!("  PDF(1.0) = {:.6}", normal.pdf(1.0));
    println!("  CDF(0.0) = {:.6}", normal.cdf(0.0));
    println!("  CDF(1.96) = {:.6}", normal.cdf(1.96));

    // Sampling
    let mut rng = scivex::core::random::Rng::new(42);
    let samples = normal.sample_n(&mut rng, 1000);
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let variance = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
    let std_dev = variance.sqrt();
    println!("\n  1000 samples - mean: {:.4}, std: {:.4}", mean, std_dev);

    // Custom normal
    let custom = Normal::new(100.0, 15.0).unwrap();
    println!("\nIQ Distribution N(100, 15):");
    println!("  P(IQ < 130) = {:.4}", custom.cdf(130.0));
    println!("  P(IQ < 85)  = {:.4}", custom.cdf(85.0));
}
