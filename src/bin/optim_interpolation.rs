use scivex::optim::interpolate::{interp1d, Interp1dMethod, CubicSpline, Linear1d, Extrapolate, SplineBoundary};

fn main() {
    println!("=== Interpolation ===\n");

    // Data points: f(x) = sin(x)
    let xs: Vec<f64> = (0..=10).map(|i| i as f64 * 0.5).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();

    println!("Known points:");
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        println!("  f({:.1}) = {:.6}", x, y);
    }

    // 1. Linear interpolation via convenience function
    println!("\n--- Linear Interpolation ---");
    let query = vec![0.25, 0.75, 1.5, 2.5, 3.75];
    let linear_vals = interp1d(&xs, &ys, &query, Interp1dMethod::Linear).unwrap();
    for (&q, &v) in query.iter().zip(linear_vals.iter()) {
        let exact = q.sin();
        println!("  f({:.2}) = {:.6} (exact: {:.6}, err: {:.2e})", q, v, exact, (v - exact).abs());
    }

    // 2. Cubic spline interpolation
    println!("\n--- Cubic Spline Interpolation ---");
    let spline_vals = interp1d(&xs, &ys, &query, Interp1dMethod::CubicSpline).unwrap();
    for (&q, &v) in query.iter().zip(spline_vals.iter()) {
        let exact = q.sin();
        println!("  f({:.2}) = {:.6} (exact: {:.6}, err: {:.2e})", q, v, exact, (v - exact).abs());
    }

    // 3. Object-oriented interface: Linear1d
    println!("\n--- Linear1d Object ---");
    let interp = Linear1d::new(&xs, &ys, Extrapolate::Error).unwrap();
    let val = interp.eval(1.25).unwrap();
    println!("  Linear1d at x=1.25: {:.6} (exact: {:.6})", val, 1.25_f64.sin());

    // 4. CubicSpline object
    println!("\n--- CubicSpline Object ---");
    let spline = CubicSpline::new(&xs, &ys, SplineBoundary::Natural, Extrapolate::Error).unwrap();
    let val = spline.eval(1.25).unwrap();
    println!("  CubicSpline at x=1.25: {:.6} (exact: {:.6})", val, 1.25_f64.sin());

    // Compare accuracy
    println!("\n--- Accuracy Comparison (max error) ---");
    let test_points: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
    let linear_test = interp1d(&xs, &ys, &test_points, Interp1dMethod::Linear).unwrap();
    let spline_test = interp1d(&xs, &ys, &test_points, Interp1dMethod::CubicSpline).unwrap();

    let linear_max_err: f64 = test_points.iter().zip(linear_test.iter())
        .map(|(&x, &y)| (y - x.sin()).abs())
        .fold(0.0_f64, |a, b| a.max(b));
    let spline_max_err: f64 = test_points.iter().zip(spline_test.iter())
        .map(|(&x, &y)| (y - x.sin()).abs())
        .fold(0.0_f64, |a, b| a.max(b));

    println!("  Linear max error: {:.6}", linear_max_err);
    println!("  Spline max error: {:.6}", spline_max_err);
}
