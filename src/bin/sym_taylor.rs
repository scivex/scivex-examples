use scivex::sym::{var, constant, sin, cos, exp, ln, maclaurin, taylor, simplify};
use std::collections::HashMap;

fn main() {
    println!("=== Taylor & Maclaurin Series ===\n");

    let x = var("x");

    // 1. Maclaurin series for sin(x) to order 5 and 7
    let sin_x = sin(x.clone());
    let sin5 = maclaurin(&sin_x, "x", 5).unwrap();
    let sin7 = maclaurin(&sin_x, "x", 7).unwrap();
    println!("sin(x) Maclaurin order 5: {}", simplify(&sin5));
    println!("sin(x) Maclaurin order 7: {}\n", simplify(&sin7));

    // 2. Maclaurin series for exp(x) to order 5
    let exp_x = exp(x.clone());
    let exp5 = maclaurin(&exp_x, "x", 5).unwrap();
    println!("exp(x) Maclaurin order 5: {}\n", simplify(&exp5));

    // 3. Taylor series for ln(1+x) around x=0 to order 4
    let ln_1px = ln(constant(1.0) + x.clone());
    let ln4 = taylor(&ln_1px, "x", 0.0, 4).unwrap();
    println!("ln(1+x) Taylor order 4:  {}\n", simplify(&ln4));

    // 4. Convergence: compare series vs actual values
    println!("--- Convergence comparison ---");
    let test_points: [f64; 3] = [0.1, 0.5, 1.0];
    println!("{:<6} {:>12} {:>12} {:>12}", "x", "sin(x)", "order 5", "order 7");
    for &pt in &test_points {
        let vars = HashMap::from([("x".to_string(), pt)]);
        let actual = pt.sin();
        let approx5 = sin5.eval(&vars).unwrap();
        let approx7 = sin7.eval(&vars).unwrap();
        println!("{:<6.1} {:>12.8} {:>12.8} {:>12.8}", pt, actual, approx5, approx7);
    }

    println!("\n{:<6} {:>12} {:>12}", "x", "exp(x)", "order 5");
    for &pt in &test_points {
        let vars = HashMap::from([("x".to_string(), pt)]);
        let actual = pt.exp();
        let approx = exp5.eval(&vars).unwrap();
        println!("{:<6.1} {:>12.8} {:>12.8}", pt, actual, approx);
    }

    println!("\n{:<6} {:>12} {:>12}", "x", "ln(1+x)", "order 4");
    for &pt in &test_points {
        let vars = HashMap::from([("x".to_string(), pt)]);
        let actual = (1.0 + pt).ln();
        let approx = ln4.eval(&vars).unwrap();
        println!("{:<6.1} {:>12.8} {:>12.8}", pt, actual, approx);
    }

    // 5. Taylor expansion of cos(x) around x = pi/4
    let cos_x = cos(x.clone());
    let center = std::f64::consts::FRAC_PI_4;
    let cos_taylor = taylor(&cos_x, "x", center, 4).unwrap();
    println!("\n--- cos(x) Taylor around pi/4 ---");
    println!("Series: {}", simplify(&cos_taylor));
    let vars = HashMap::from([("x".to_string(), center)]);
    println!(
        "At x=pi/4: series={:.8}, exact={:.8}",
        cos_taylor.eval(&vars).unwrap(),
        center.cos()
    );
}
