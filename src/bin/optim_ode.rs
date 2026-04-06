use scivex::optim::ode::{solve_ivp, OdeMethod, OdeOptions};

fn main() {
    println!("=== ODE Solvers ===\n");

    // Problem 1: dy/dt = -y, y(0) = 1  =>  y(t) = exp(-t)
    println!("--- Exponential Decay: dy/dt = -y ---");
    let result = solve_ivp(
        |_t: f64, y: &[f64]| vec![-y[0]],
        [0.0, 2.0],
        &[1.0],
        OdeMethod::RK45,
        &OdeOptions::default(),
    ).unwrap();

    println!("  Steps: {}, Evals: {}", result.n_steps, result.n_evals);
    let y_final = result.y.last().unwrap()[0];
    let y_exact = (-2.0_f64).exp();
    println!("  y(2) = {:.6} (exact: {:.6})", y_final, y_exact);
    println!("  Error: {:.2e}", (y_final - y_exact).abs());

    // Problem 2: Lotka-Volterra predator-prey
    println!("\n--- Lotka-Volterra Predator-Prey ---");
    let alpha = 1.0;
    let beta = 0.1;
    let delta = 0.075;
    let gamma = 1.5;

    let result = solve_ivp(
        move |_t: f64, y: &[f64]| {
            let prey = y[0];
            let pred = y[1];
            vec![
                alpha * prey - beta * prey * pred,
                delta * prey * pred - gamma * pred,
            ]
        },
        [0.0, 20.0],
        &[10.0, 5.0],  // initial: 10 prey, 5 predators
        OdeMethod::RK45,
        &OdeOptions::default(),
    ).unwrap();

    println!("  Steps: {}, Success: {}", result.n_steps, result.success);
    println!("  Initial: prey={:.1}, predators={:.1}", 10.0, 5.0);
    let final_state = result.y.last().unwrap();
    println!("  Final:   prey={:.4}, predators={:.4}", final_state[0], final_state[1]);

    // Show a few intermediate points
    println!("\n  Time series (sampled):");
    let step = result.t.len() / 5;
    for i in (0..result.t.len()).step_by(step.max(1)) {
        println!("    t={:5.2}: prey={:7.3}, pred={:7.3}",
            result.t[i], result.y[i][0], result.y[i][1]);
    }

    // Problem 3: Euler method (simple, for comparison)
    println!("\n--- Euler vs RK45 Comparison ---");
    let euler_result = solve_ivp(
        |_t: f64, y: &[f64]| vec![-y[0]],
        [0.0, 2.0],
        &[1.0],
        OdeMethod::Euler,
        &OdeOptions::default(),
    ).unwrap();
    let euler_final = euler_result.y.last().unwrap()[0];
    println!("  Euler: y(2)={:.6}, error={:.2e}", euler_final, (euler_final - y_exact).abs());
    println!("  RK45:  y(2)={:.6}, error={:.2e}", y_final, (y_final - y_exact).abs());
}
