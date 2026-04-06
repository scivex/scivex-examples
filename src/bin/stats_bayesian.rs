use scivex::stats::bayesian::{MetropolisHastings, McmcConfig, McmcResult};

fn main() {
    println!("=== Bayesian MCMC Sampling ===\n");

    // Sample from a normal distribution: log_prob(x) = -x^2/2
    println!("--- Metropolis-Hastings: Standard Normal ---");
    let mh = MetropolisHastings::new(vec![1.0]);
    let config = McmcConfig::new(5000, 1000, 42, 1);

    let result: McmcResult<f64> = mh.sample(
        |x: &[f64]| -0.5 * x[0] * x[0],
        &[0.0],
        &config,
    ).unwrap();

    // samples shape: [chain][sample][param] — single chain
    let chain = &result.samples[0];
    let n = chain.len();
    let mean: f64 = chain.iter().map(|s| s[0]).sum::<f64>() / n as f64;
    let var: f64 = chain.iter().map(|s| (s[0] - mean).powi(2)).sum::<f64>() / (n - 1) as f64;

    println!("  Samples: {}", n);
    println!("  Acceptance rate: {:.4}", result.acceptance_rate[0]);
    println!("  Mean:     {:.4} (expected: 0.0)", mean);
    println!("  Variance: {:.4} (expected: 1.0)", var);

    // Sample from a 2D distribution
    println!("\n--- Metropolis-Hastings: 2D Gaussian ---");
    let mh2 = MetropolisHastings::new(vec![0.5, 0.5]);

    let result2: McmcResult<f64> = mh2.sample(
        |x: &[f64]| -0.5 * ((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2)),
        &[0.0, 0.0],
        &config,
    ).unwrap();

    let chain2 = &result2.samples[0];
    let n2 = chain2.len();
    let mean_x: f64 = chain2.iter().map(|s| s[0]).sum::<f64>() / n2 as f64;
    let mean_y: f64 = chain2.iter().map(|s| s[1]).sum::<f64>() / n2 as f64;

    println!("  Samples: {}", n2);
    println!("  Acceptance rate: {:.4}", result2.acceptance_rate[0]);
    println!("  Mean X: {:.4} (expected: 1.0)", mean_x);
    println!("  Mean Y: {:.4} (expected: 2.0)", mean_y);
}
