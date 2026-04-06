use scivex::sym::{var, constant, sin, cos, exp, integrate, definite_integral};

fn main() {
    println!("=== Symbolic Integration ===\n");

    let x = var("x");

    // Polynomial: ∫ 3x² dx = x³
    let poly = constant(3.0) * x.clone() * x.clone();
    let integral = integrate(&poly, "x").unwrap();
    println!("∫ 3x² dx = {}", integral);

    // Trig: ∫ cos(x) dx = sin(x)
    let trig = cos(x.clone());
    let trig_integral = integrate(&trig, "x").unwrap();
    println!("∫ cos(x) dx = {}", trig_integral);

    // Exponential: ∫ exp(x) dx = exp(x)
    let exp_expr = exp(x.clone());
    let exp_integral = integrate(&exp_expr, "x").unwrap();
    println!("∫ exp(x) dx = {}", exp_integral);

    // Definite integral: ∫₀^π sin(x) dx = 2
    let sin_x = sin(x.clone());
    let result = definite_integral(&sin_x, "x", 0.0, std::f64::consts::PI).unwrap();
    println!("\n∫₀^π sin(x) dx = {:.6} (exact: 2.0)", result);

    // Definite integral: ∫₀^1 x² dx = 1/3
    let x_sq = x.clone() * x.clone();
    let result2 = definite_integral(&x_sq, "x", 0.0, 1.0).unwrap();
    println!("∫₀^1 x² dx = {:.6} (exact: 0.333333)", result2);
}
