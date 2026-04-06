use scivex::optim::linprog::linprog;
use scivex::optim::quadprog::quadprog;

fn main() {
    println!("=== Linear & Quadratic Programming ===\n");

    // 1. Linear Programming: Maximize 5x + 4y subject to constraints
    //    min -5x - 4y  (negate for minimization)
    //    s.t. x + y <= 5
    //         10x + 6y <= 45
    //         x, y >= 0 (implicitly via simplex)
    println!("--- Linear Programming ---");
    println!("  max 5x + 4y");
    println!("  s.t. x + y ≤ 5, 10x + 6y ≤ 45\n");

    let c = vec![-5.0, -4.0];  // negate for minimization
    let a_ub = vec![
        vec![1.0, 1.0],    // x + y <= 5
        vec![10.0, 6.0],   // 10x + 6y <= 45
    ];
    let b_ub = vec![5.0, 45.0];

    let result = linprog(&c, &a_ub, &b_ub).unwrap();
    println!("  Solution: x={:.4}, y={:.4}", result.x[0], result.x[1]);
    println!("  Optimal value: {:.4}", -result.fun);  // negate back
    println!("  Iterations: {}", result.iterations);

    // 2. Another LP: Resource allocation
    //    min -3x1 - 5x2
    //    s.t. x1 <= 4, 2*x2 <= 12, 3*x1 + 5*x2 <= 25
    println!("\n--- LP: Resource Allocation ---");
    let c2 = vec![-3.0, -5.0];
    let a_ub2 = vec![
        vec![1.0, 0.0],
        vec![0.0, 2.0],
        vec![3.0, 5.0],
    ];
    let b_ub2 = vec![4.0, 12.0, 25.0];

    let result2 = linprog(&c2, &a_ub2, &b_ub2).unwrap();
    println!("  Solution: x1={:.4}, x2={:.4}", result2.x[0], result2.x[1]);
    println!("  Max profit: {:.4}", -result2.fun);

    // 3. Quadratic Programming: min 0.5*(x1² + x2²) - x1 - x2
    //    s.t. x1 + x2 <= 1
    println!("\n--- Quadratic Programming ---");
    println!("  min 0.5(x₁² + x₂²) - x₁ - x₂");
    println!("  s.t. x₁ + x₂ ≤ 1\n");

    let h = vec![
        vec![1.0, 0.0],
        vec![0.0, 1.0],
    ];
    let c_qp = vec![-1.0, -1.0];
    let a_qp = vec![vec![1.0, 1.0]];
    let b_qp = vec![1.0];

    let qp_result = quadprog(&h, &c_qp, &a_qp, &b_qp, 100).unwrap();
    println!("  Solution: x1={:.4}, x2={:.4}", qp_result.x[0], qp_result.x[1]);
    println!("  Optimal value: {:.4}", qp_result.fun);
    println!("  Converged: {}", qp_result.converged);
}
