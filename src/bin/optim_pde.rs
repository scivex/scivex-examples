use scivex::optim::pde::{heat_equation_1d, wave_equation_1d, laplace_2d, BoundaryCondition};

fn main() {
    println!("=== PDE Solvers ===\n");

    // 1. Heat equation: u_t = α * u_xx
    //    Initial condition: u(x,0) = sin(πx)
    //    Boundary: u(0,t) = u(1,t) = 0
    //    Exact: u(x,t) = sin(πx) * exp(-α*π²*t)
    println!("--- 1D Heat Equation ---");
    let alpha = 0.01;
    let result = heat_equation_1d(
        (0.0, 1.0),     // x range
        50,              // spatial points
        1.0,             // final time
        500,             // time steps
        alpha,           // diffusivity
        &|x: f64| (std::f64::consts::PI * x).sin(),  // initial condition
        BoundaryCondition::Dirichlet(0.0),
        BoundaryCondition::Dirichlet(0.0),
    ).unwrap();

    let n_t = result.u.len();
    let n_x = result.x.len();
    println!("  Grid: {} x {} (space × time)", n_x, n_t);
    println!("  Initial max: {:.4}", result.u[0].iter().cloned().fold(0.0_f64, f64::max));
    println!("  Final max:   {:.4}", result.u[n_t - 1].iter().cloned().fold(0.0_f64, f64::max));

    // Compare with exact at midpoint x=0.5
    let exact_final = (std::f64::consts::PI * 0.5).sin()
        * (-alpha * std::f64::consts::PI.powi(2) * 1.0).exp();
    let mid_idx = n_x / 2;
    println!("  u(0.5, 1.0) = {:.6} (exact: {:.6})", result.u[n_t - 1][mid_idx], exact_final);

    // 2. Wave equation: u_tt = c² * u_xx
    println!("\n--- 1D Wave Equation ---");
    let c = 1.0;
    let wave_result = wave_equation_1d(
        (0.0, 1.0),
        100,
        2.0,
        400,
        c,
        &|x: f64| (std::f64::consts::PI * x).sin(),  // initial displacement
        &|_x: f64| 0.0,                                // zero initial velocity
        BoundaryCondition::Dirichlet(0.0),
        BoundaryCondition::Dirichlet(0.0),
    ).unwrap();

    let wn_t = wave_result.u.len();
    let wn_x = wave_result.x.len();
    println!("  Grid: {} x {} (space × time)", wn_x, wn_t);
    println!("  t=0 max: {:.4}", wave_result.u[0].iter().cloned().fold(0.0_f64, f64::max));
    println!("  t=1 max: {:.4}", wave_result.u[wn_t / 2].iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    println!("  t=2 max: {:.4}", wave_result.u[wn_t - 1].iter().cloned().fold(0.0_f64, f64::max));

    // 3. Laplace equation: ∇²u = 0 on [0,1]×[0,1]
    println!("\n--- 2D Laplace Equation ---");
    let lap_result = laplace_2d(
        (0.0, 1.0),
        (0.0, 1.0),
        20,
        20,
        &|x: f64, y: f64| {
            // Boundary: u = sin(πx) on top (y=1), 0 elsewhere
            if (y - 1.0).abs() < 1e-10 {
                Some((std::f64::consts::PI * x).sin())
            } else if x.abs() < 1e-10 || (x - 1.0).abs() < 1e-10 || y.abs() < 1e-10 {
                Some(0.0)
            } else {
                None
            }
        },
        10000,
        1e-8,
    ).unwrap();

    let ln_y = lap_result.u.len();
    let ln_x = lap_result.u[0].len();
    println!("  Grid: {}x{}", ln_x, ln_y);
    println!("  Center value u(0.5, 0.5): {:.6}", lap_result.u[ln_y / 2][ln_x / 2]);
    println!("  Top center u(0.5, 1.0):   {:.6}", lap_result.u[ln_y - 1][ln_x / 2]);
}
