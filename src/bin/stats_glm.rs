use scivex::prelude::*;
use scivex::stats::glm::{glm, Family, LinkFunction};

fn main() {
    println!("=== Generalized Linear Models ===\n");

    // 1. Gaussian GLM (equivalent to OLS)
    println!("--- Gaussian GLM (identity link) ---");
    let n = 50;
    let x_data: Vec<f64> = (0..n * 2).map(|i| (i as f64 * 0.37).sin() * 5.0 + 3.0).collect();
    let y_data: Vec<f64> = (0..n).map(|i| {
        2.0 * x_data[i * 2] - 1.0 * x_data[i * 2 + 1] + 5.0
            + ((i * 7 + 3) % 20) as f64 / 20.0 - 0.5
    }).collect();

    let x = Tensor::from_vec(x_data, vec![n, 2]).unwrap();
    let result = glm(&x, &y_data, Family::Gaussian, LinkFunction::Identity).unwrap();

    println!("  Coefficients: {:?}", result.coefficients.iter().map(|c| format!("{:.4}", c)).collect::<Vec<_>>());
    println!("  Deviance: {:.4}", result.deviance);
    println!("  AIC:      {:.4}", result.aic);
    println!("  Iterations: {}", result.n_iter);

    // 2. Poisson GLM (count data)
    println!("\n--- Poisson GLM (log link) ---");
    let n2 = 40;
    let x2_data: Vec<f64> = (0..n2).map(|i| i as f64 * 0.1).collect();
    // Generate Poisson-like counts: lambda = exp(0.5 + 0.3*x)
    let y2_data: Vec<f64> = x2_data.iter().map(|&x| {
        let lambda = (0.5 + 0.3 * x).exp();
        lambda.round().max(0.0)
    }).collect();

    let x2 = Tensor::from_vec(x2_data, vec![n2, 1]).unwrap();
    let result2 = glm(&x2, &y2_data, Family::Poisson, LinkFunction::Log).unwrap();

    println!("  True: intercept=0.5, slope=0.3");
    println!("  Fit coefficients: {:?}", result2.coefficients.iter().map(|c| format!("{:.4}", c)).collect::<Vec<_>>());
    println!("  Deviance: {:.4}", result2.deviance);
    println!("  Log-likelihood: {:.4}", result2.log_likelihood);

    // 3. Binomial GLM (logistic regression)
    println!("\n--- Binomial GLM (logit link) ---");
    let n3 = 60;
    let x3_data: Vec<f64> = (0..n3).map(|i| i as f64 * 0.15 - 4.5).collect();
    let y3_data: Vec<f64> = x3_data.iter().map(|&x| {
        let p = 1.0 / (1.0 + (-1.5 * x).exp());
        if p > 0.5 { 1.0 } else { 0.0 }
    }).collect();

    let x3 = Tensor::from_vec(x3_data, vec![n3, 1]).unwrap();
    let result3 = glm(&x3, &y3_data, Family::Binomial, LinkFunction::Logit).unwrap();

    println!("  Coefficients: {:?}", result3.coefficients.iter().map(|c| format!("{:.4}", c)).collect::<Vec<_>>());
    println!("  Deviance: {:.4}", result3.deviance);
    println!("  AIC:      {:.4}", result3.aic);
}
