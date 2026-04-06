use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::stats::regression::{ols, OlsResult};

fn main() {
    println!("=== Ordinary Least Squares Regression ===\n");

    // Generate data: y = 3 + 2*x + noise
    let mut rng = Rng::new(42);
    let n = 50;
    let x_data: Vec<f64> = (0..n).map(|_| rng.next_f64() * 10.0).collect();
    let y_data: Vec<f64> = x_data.iter().map(|&x| {
        3.0 + 2.0 * x + (rng.next_f64() - 0.5) * 2.0
    }).collect();

    // OLS expects x as 2-D Tensor [n, p] (coefficients[0] = intercept, coefficients[1] = slope)
    let x_tensor = Tensor::from_vec(x_data.clone(), vec![n, 1]).unwrap();
    let result: OlsResult<f64> = ols(&x_tensor, &y_data).unwrap();

    println!("True model: y = 3.0 + 2.0*x");
    println!("OLS result:");
    println!("  Intercept (β₀): {:.4}", result.coefficients[0]);
    println!("  Slope (β₁):     {:.4}", result.coefficients[1]);
    println!("  R²:             {:.4}", result.r_squared);
    println!("  Adj R²:         {:.4}", result.r_squared_adj);
    println!("  F-statistic:    {:.4}", result.f_statistic);
    println!("  F p-value:      {:.6}", result.f_p_value);
    println!("  N observations: {}", result.n_obs);

    println!("\nCoefficient details:");
    for (i, (((&coef, &se), &t), &p)) in result.coefficients.iter()
        .zip(result.std_errors.iter())
        .zip(result.t_statistics.iter())
        .zip(result.p_values.iter())
        .enumerate()
    {
        let name = if i == 0 { "intercept" } else { "slope" };
        println!("  {}: coef={:.4}, se={:.4}, t={:.4}, p={:.4}", name, coef, se, t, p);
    }

    // Predictions
    println!("\nPredictions:");
    for &x in &[0.0, 5.0, 10.0] {
        let y_pred = result.coefficients[0] + result.coefficients[1] * x;
        let y_true = 3.0 + 2.0 * x;
        println!("  x={:.1}: predicted={:.2}, true={:.2}", x, y_pred, y_true);
    }

    // Residual summary
    let res_mean: f64 = result.residuals.iter().sum::<f64>() / result.residuals.len() as f64;
    let res_var: f64 = result.residuals.iter().map(|r| (r - res_mean).powi(2)).sum::<f64>()
        / (result.residuals.len() - 1) as f64;
    println!("\nResiduals: mean={:.6}, variance={:.4}", res_mean, res_var);
}
