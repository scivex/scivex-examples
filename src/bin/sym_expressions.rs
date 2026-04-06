use scivex::sym::{var, constant, sin, simplify};
use std::collections::HashMap;

fn main() {
    println!("=== Symbolic Expressions ===\n");

    // Create symbols via free functions
    let x = var("x");
    let y = var("y");

    // Build expressions: x^2 + 2xy + y^2
    let expr = x.clone() * x.clone() + constant(2.0) * x.clone() * y.clone() + y.clone() * y.clone();
    println!("Expression: {}", expr);

    // Evaluate at a point
    let mut vars = HashMap::new();
    vars.insert("x".to_string(), 3.0);
    vars.insert("y".to_string(), 4.0);
    let val = expr.eval(&vars).unwrap();
    println!("At x=3, y=4: {} = {}", expr, val);
    println!("Expected: (3+4)² = 49.0\n");

    // Simplification
    let e2 = x.clone() + x.clone() + x.clone();
    println!("Before simplify: {}", e2);
    let simplified = simplify(&e2);
    println!("After simplify:  {}\n", simplified);

    // Trig
    let e3 = sin(x.clone());
    println!("sin(x) = {}", e3);
    let mut vars2 = HashMap::new();
    vars2.insert("x".to_string(), std::f64::consts::FRAC_PI_2);
    println!("sin(π/2) = {}", e3.eval(&vars2).unwrap());
}
