use scivex::prelude::*;
use scivex::optim::minimize::{bfgs, nelder_mead, MinimizeOptions};

fn main() {
    println!("=== Optimization / Minimization ===\n");

    // Rosenbrock function
    let rosenbrock = |x: &Tensor<f64>| -> f64 {
        let s = x.as_slice();
        let a = 1.0 - s[0];
        let b = s[1] - s[0] * s[0];
        a * a + 100.0 * b * b
    };

    let rosenbrock_grad = |x: &Tensor<f64>| -> Tensor<f64> {
        let s = x.as_slice();
        let dx = -2.0 * (1.0 - s[0]) + 200.0 * (s[1] - s[0] * s[0]) * (-2.0 * s[0]);
        let dy = 200.0 * (s[1] - s[0] * s[0]);
        Tensor::from_vec(vec![dx, dy], vec![2]).unwrap()
    };

    let x0 = Tensor::from_vec(vec![-1.0_f64, 1.0], vec![2]).unwrap();
    let opts = MinimizeOptions::default();

    let result = bfgs(rosenbrock, rosenbrock_grad, &x0, &opts).unwrap();
    let rs = result.x.as_slice();
    println!("Rosenbrock (BFGS):");
    println!("  Start:    [-1.0, 1.0]");
    println!("  Solution: [{:.6}, {:.6}]", rs[0], rs[1]);
    println!("  f(x*):    {:.2e}", result.f_val);
    println!("  Iters:    {}\n", result.iterations);

    let result2 = nelder_mead(rosenbrock, &x0, &opts).unwrap();
    let rs2 = result2.x.as_slice();
    println!("Rosenbrock (Nelder-Mead):");
    println!("  Solution: [{:.6}, {:.6}]", rs2[0], rs2[1]);
    println!("  f(x*):    {:.2e}", result2.f_val);
    println!("  Iters:    {}", result2.iterations);
}
