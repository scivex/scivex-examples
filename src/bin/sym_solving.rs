use scivex::sym::{var, constant, solve_linear, solve_quadratic, taylor};

fn main() {
    println!("=== Symbolic Equation Solving ===\n");

    let x = var("x");

    // Solve linear: 2x - 6 = 0  =>  x = 3
    let linear = constant(2.0) * x.clone() - constant(6.0);
    let solution = solve_linear(&linear, "x").unwrap();
    println!("2x - 6 = 0  =>  x = {}", solution);

    // Solve linear: 5x + 10 = 0  =>  x = -2
    let linear2 = constant(5.0) * x.clone() + constant(10.0);
    let solution2 = solve_linear(&linear2, "x").unwrap();
    println!("5x + 10 = 0 =>  x = {}", solution2);

    // Solve quadratic: x² - 5x + 6 = 0  =>  x = 2 or x = 3
    let quadratic = x.clone() * x.clone() - constant(5.0) * x.clone() + constant(6.0);
    let roots = solve_quadratic(&quadratic, "x").unwrap();
    println!("\nx² - 5x + 6 = 0:");
    for (i, root) in roots.iter().enumerate() {
        println!("  root {}: {}", i + 1, root);
    }

    // Taylor series: exp(x) around x=0, order 4
    let exp_x = scivex::sym::exp(x.clone());
    let taylor_exp = taylor(&exp_x, "x", 0.0, 4).unwrap();
    println!("\nTaylor(exp(x), x=0, n=4) = {}", taylor_exp);

    // Taylor series: sin(x) around x=0, order 5
    let sin_x = scivex::sym::sin(x.clone());
    let taylor_sin = taylor(&sin_x, "x", 0.0, 5).unwrap();
    println!("Taylor(sin(x), x=0, n=5) = {}", taylor_sin);
}
