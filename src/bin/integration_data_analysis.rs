use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::stats::descriptive::{mean, variance, skewness, kurtosis};
use scivex::stats::hypothesis::t_test_two_sample;
use scivex::ml::linear::LinearRegression;
use scivex::ml::metrics::r2_score;

fn main() {
    println!("=== Integration: End-to-End Data Analysis ===\n");

    // 1. Generate synthetic dataset
    let mut rng = Rng::new(42);
    let n = 200;

    // Two groups with different means
    let group_a: Vec<f64> = (0..n).map(|_| 50.0 + rng.next_f64() * 20.0).collect();
    let group_b: Vec<f64> = (0..n).map(|_| 55.0 + rng.next_f64() * 20.0).collect();

    // 2. Descriptive statistics
    println!("--- Descriptive Statistics ---");
    println!("Group A (n={}):", n);
    println!("  Mean:     {:.4}", mean(&group_a).unwrap());
    println!("  Variance: {:.4}", variance(&group_a).unwrap());
    println!("  Skewness: {:.4}", skewness(&group_a).unwrap());
    println!("  Kurtosis: {:.4}", kurtosis(&group_a).unwrap());

    println!("Group B (n={}):", n);
    println!("  Mean:     {:.4}", mean(&group_b).unwrap());
    println!("  Variance: {:.4}", variance(&group_b).unwrap());
    println!("  Skewness: {:.4}", skewness(&group_b).unwrap());
    println!("  Kurtosis: {:.4}", kurtosis(&group_b).unwrap());

    // 3. Hypothesis test: are the means different?
    println!("\n--- Hypothesis Test ---");
    let t_result = t_test_two_sample(&group_a, &group_b).unwrap();
    println!("Two-sample t-test:");
    println!("  t-statistic: {:.4}", t_result.statistic);
    println!("  p-value:     {:.4}", t_result.p_value);
    println!("  Significant at α=0.05: {}", t_result.p_value < 0.05);

    // 4. Build a regression model: y = f(x1, x2)
    println!("\n--- Linear Regression ---");
    let x_data: Vec<f64> = (0..n * 2).map(|i| {
        if i % 2 == 0 { group_a[i / 2] } else { group_b[i / 2] }
    }).collect();
    let y_data: Vec<f64> = (0..n).map(|i| {
        1.5 * group_a[i] + 0.8 * group_b[i] + (rng.next_f64() - 0.5) * 10.0
    }).collect();

    let x = Tensor::from_vec(x_data, vec![n, 2]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n]).unwrap();

    let mut model = LinearRegression::new();
    model.fit(&x, &y).unwrap();

    let preds = model.predict(&x).unwrap();
    let r2 = r2_score(y.as_slice(), preds.as_slice()).unwrap();

    println!("Coefficients: {:?}", model.weights().unwrap());
    println!("Intercept:    {:.4}", model.bias().unwrap());
    println!("R²:           {:.4}", r2);

    // 5. Tensor operations for residual analysis
    println!("\n--- Residual Analysis ---");
    let residuals: Vec<f64> = y.as_slice().iter()
        .zip(preds.as_slice().iter())
        .map(|(a, b)| a - b)
        .collect();
    println!("Residual mean:     {:.4}", mean(&residuals).unwrap());
    println!("Residual variance: {:.4}", variance(&residuals).unwrap());
    println!("Residual skewness: {:.4}", skewness(&residuals).unwrap());
}
