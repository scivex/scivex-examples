use scivex::sym::{var, constant, Polynomial, solve_linear, solve_quadratic, simplify};
use std::collections::HashMap;

fn main() {
    println!("=== Equation Solving ===\n");

    let x = var("x");

    // 1. Linear equations: solve f(x) = 0
    println!("--- Linear Equations ---");
    // 2x - 6 = 0
    let eq1 = constant(2.0) * x.clone() + constant(-6.0);
    match solve_linear(&eq1, "x") {
        Ok(solution) => {
            let s = simplify(&solution);
            println!("  2x - 6 = 0 → x = {}", s);
        }
        Err(e) => println!("  Error: {}", e),
    }

    // 5x + 10 = 0
    let eq2 = constant(5.0) * x.clone() + constant(10.0);
    match solve_linear(&eq2, "x") {
        Ok(solution) => println!("  5x + 10 = 0 → x = {}", simplify(&solution)),
        Err(e) => println!("  Error: {}", e),
    }

    // 2. Quadratic equations
    println!("\n--- Quadratic Equations ---");
    // x^2 - 5x + 6 = 0 → roots: 2, 3
    let eq3 = x.clone() * x.clone() + constant(-5.0) * x.clone() + constant(6.0);
    match solve_quadratic(&eq3, "x") {
        Ok(roots) => {
            let vars = HashMap::new();
            let root_strs: Vec<String> = roots.iter().map(|r| {
                let s = simplify(r);
                // Try to evaluate
                match s.eval(&vars) {
                    Ok(v) => format!("{:.4}", v),
                    Err(_) => format!("{}", s),
                }
            }).collect();
            println!("  x^2 - 5x + 6 = 0 → roots: {}", root_strs.join(", "));
        }
        Err(e) => println!("  Error: {}", e),
    }

    // x^2 - 4 = 0 → roots: -2, 2
    let eq4 = x.clone() * x.clone() + constant(-4.0);
    match solve_quadratic(&eq4, "x") {
        Ok(roots) => {
            let root_strs: Vec<String> = roots.iter().map(|r| format!("{}", simplify(r))).collect();
            println!("  x^2 - 4 = 0 → roots: {}", root_strs.join(", "));
        }
        Err(e) => println!("  Error: {}", e),
    }

    // 3. Polynomial root finding (numerical)
    println!("\n--- Polynomial Roots (numerical) ---");
    // x^2 - 3x + 2 = 0 → roots: 1, 2
    let p = Polynomial::new(vec![2.0, -3.0, 1.0]);
    match p.roots() {
        Ok(roots) => {
            let root_str: Vec<String> = roots.iter().map(|r| format!("{:.4}", r)).collect();
            println!("  x^2 - 3x + 2 = 0 → {}", root_str.join(", "));
        }
        Err(e) => println!("  Error: {}", e),
    }

    // x^3 - 6x^2 + 11x - 6 = 0 → roots: 1, 2, 3
    let p2 = Polynomial::new(vec![-6.0, 11.0, -6.0, 1.0]);
    match p2.roots() {
        Ok(roots) => {
            let root_str: Vec<String> = roots.iter().map(|r| format!("{:.4}", r)).collect();
            println!("  x^3 - 6x^2 + 11x - 6 = 0 → {}", root_str.join(", "));
        }
        Err(e) => println!("  Error: {}", e),
    }
}
