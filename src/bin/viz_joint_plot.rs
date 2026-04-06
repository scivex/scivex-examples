use scivex::core::random::Rng;
use scivex::viz::JointPlot;

fn main() {
    println!("=== Joint Plot ===\n");

    let mut rng = Rng::new(42);

    // Generate correlated data
    let n = 200;
    let x: Vec<f64> = (0..n).map(|_| rng.next_f64() * 10.0).collect();
    let y: Vec<f64> = x.iter().map(|&xi| {
        1.5 * xi + 2.0 + (rng.next_f64() - 0.5) * 4.0
    }).collect();

    // Compute stats
    let x_mean: f64 = x.iter().sum::<f64>() / n as f64;
    let y_mean: f64 = y.iter().sum::<f64>() / n as f64;
    let cov: f64 = x.iter().zip(y.iter())
        .map(|(xi, yi)| (xi - x_mean) * (yi - y_mean))
        .sum::<f64>() / n as f64;
    let x_std = (x.iter().map(|xi| (xi - x_mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let y_std = (y.iter().map(|yi| (yi - y_mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let corr = cov / (x_std * y_std);

    println!("  {} data points", n);
    println!("  x: mean={:.2}, std={:.2}", x_mean, x_std);
    println!("  y: mean={:.2}, std={:.2}", y_mean, y_std);
    println!("  Correlation: {:.4}", corr);

    // Create joint plot (scatter + marginal histograms)
    let joint = JointPlot::new(x, y)
        .x_label("X values")
        .y_label("Y = 1.5X + 2 + noise");

    // JointPlot has its own build() method that returns a Figure
    let fig = joint.build();
    fig.save_svg("/tmp/scivex_joint_plot.svg").unwrap();
    println!("\n  Saved joint plot to /tmp/scivex_joint_plot.svg");
}
