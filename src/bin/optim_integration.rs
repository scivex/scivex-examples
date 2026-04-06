use scivex::optim::integrate::{quad, simpson, QuadOptions};

fn main() {
    println!("=== Numerical Integration ===\n");

    let opts = QuadOptions::default();

    // ∫₀^π sin(x) dx = 2.0
    let result = quad(|x: f64| x.sin(), 0.0, std::f64::consts::PI, &opts).unwrap();
    println!("∫₀^π sin(x) dx = {:.10} (exact: 2.0)", result.value);

    // ∫₀^1 x² dx = 1/3
    let result2 = quad(|x: f64| x * x, 0.0, 1.0, &opts).unwrap();
    println!("∫₀^1 x² dx     = {:.10} (exact: {:.10})", result2.value, 1.0 / 3.0);

    // ∫ exp(-x²) dx ≈ sqrt(π)
    let result3 = quad(|x: f64| (-x * x).exp(), -10.0, 10.0, &opts).unwrap();
    println!("∫ exp(-x²) dx   = {:.10} (exact: {:.10})", result3.value, std::f64::consts::PI.sqrt());

    // Simpson's rule
    let result4 = simpson(|x: f64| x.sin(), 0.0, std::f64::consts::PI, 100).unwrap();
    println!("\nSimpson's rule (n=100): ∫₀^π sin(x) dx = {:.10}", result4.value);
}
