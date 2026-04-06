use scivex::optim::curve_fit::{curve_fit, levenberg_marquardt};

fn main() {
    println!("=== Curve Fitting ===\n");

    // 1. Fit exponential decay: y = a * exp(-b * x)
    println!("--- Exponential Decay: y = a·exp(-b·x) ---");
    let x_data: Vec<f64> = (0..20).map(|i| i as f64 * 0.5).collect();
    let y_data: Vec<f64> = x_data.iter().map(|&x| {
        let noise = ((x * 100.0) as i64 % 20) as f64 / 100.0 - 0.1;
        5.0 * (-0.3 * x).exp() + noise
    }).collect();

    let result = curve_fit(
        |x: f64, params: &[f64]| params[0] * (-params[1] * x).exp(),
        &x_data,
        &y_data,
        &[1.0, 0.1],  // initial guess
    ).unwrap();

    println!("  True:  a=5.0, b=0.3");
    println!("  Fit:   a={:.4}, b={:.4}", result.params[0], result.params[1]);
    println!("  Residual norm: {:.6}", result.cost);

    // 2. Fit sinusoidal: y = A * sin(ω * x + φ)
    println!("\n--- Sinusoidal: y = A·sin(ω·x + φ) ---");
    let x_sin: Vec<f64> = (0..50).map(|i| i as f64 * 0.2).collect();
    let y_sin: Vec<f64> = x_sin.iter().map(|&x| {
        let noise = ((x * 73.0) as i64 % 20) as f64 / 200.0 - 0.05;
        3.0 * (2.0 * x + 0.5).sin() + noise
    }).collect();

    let result2 = curve_fit(
        |x: f64, p: &[f64]| p[0] * (p[1] * x + p[2]).sin(),
        &x_sin,
        &y_sin,
        &[1.0, 1.0, 0.0],  // initial guess
    ).unwrap();

    println!("  True: A=3.0, ω=2.0, φ=0.5");
    println!("  Fit:  A={:.4}, ω={:.4}, φ={:.4}",
        result2.params[0], result2.params[1], result2.params[2]);

    // 3. Levenberg-Marquardt with more control
    println!("\n--- Levenberg-Marquardt: Polynomial y = a·x² + b·x + c ---");
    let x_poly: Vec<f64> = (0..30).map(|i| i as f64 * 0.3 - 4.5).collect();
    let y_poly: Vec<f64> = x_poly.iter().map(|&x| {
        2.0 * x * x - 3.0 * x + 1.0
    }).collect();

    let result3 = levenberg_marquardt(
        |x: f64, p: &[f64]| p[0] * x * x + p[1] * x + p[2],
        &x_poly,
        &y_poly,
        &[1.0, 1.0, 0.0],
        100,
        1e-10,
    ).unwrap();

    println!("  True: a=2.0, b=-3.0, c=1.0");
    println!("  Fit:  a={:.4}, b={:.4}, c={:.4}",
        result3.params[0], result3.params[1], result3.params[2]);
    println!("  Residual norm: {:.2e}", result3.cost);
}
