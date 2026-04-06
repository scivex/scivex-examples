use scivex::core::random::Rng;
use scivex::viz::{Figure, Axes, ScatterPlot, LinePlot};

fn main() {
    println!("=== Scatter Plots ===\n");

    let mut rng = Rng::new(42);

    // Generate correlated data
    let n = 50;
    let x: Vec<f64> = (0..n).map(|_| rng.next_f64() * 10.0).collect();
    let y: Vec<f64> = x.iter().map(|&xi| {
        2.0 * xi + 3.0 + (rng.next_f64() - 0.5) * 4.0
    }).collect();

    // 1. Basic scatter plot
    println!("--- Scatter Plot ---");
    let scatter = ScatterPlot::new(x.clone(), y.clone());
    let axes = Axes::new()
        .title("Scatter: y = 2x + 3 + noise")
        .x_label("X")
        .y_label("Y")
        .add_plot(scatter);

    let fig = Figure::new().plot(axes);
    fig.save_svg("/tmp/scivex_scatter_basic.svg").unwrap();
    println!("  Saved scatter plot to /tmp/scivex_scatter_basic.svg");

    // 2. Scatter + trend line
    println!("\n--- Scatter with Trend Line ---");
    let x_line = vec![0.0, 10.0];
    let y_line = vec![3.0, 23.0]; // y = 2x + 3

    let scatter2 = ScatterPlot::new(x.clone(), y.clone());
    let trend = LinePlot::new(x_line, y_line);

    let axes2 = Axes::new()
        .title("Data + Trend")
        .x_label("X")
        .y_label("Y")
        .add_plot(scatter2)
        .add_plot(trend);

    let fig2 = Figure::new().plot(axes2);
    fig2.save_svg("/tmp/scivex_scatter_trend.svg").unwrap();
    println!("  Saved scatter+trend to /tmp/scivex_scatter_trend.svg");

    // 3. Multiple groups
    println!("\n--- Multi-Group Scatter ---");
    let x_a: Vec<f64> = (0..30).map(|_| rng.next_f64() * 5.0 + 1.0).collect();
    let y_a: Vec<f64> = (0..30).map(|_| rng.next_f64() * 5.0 + 1.0).collect();
    let x_b: Vec<f64> = (0..30).map(|_| rng.next_f64() * 5.0 + 5.0).collect();
    let y_b: Vec<f64> = (0..30).map(|_| rng.next_f64() * 5.0 + 5.0).collect();

    let axes3 = Axes::new()
        .title("Two Groups")
        .add_plot(ScatterPlot::new(x_a, y_a))
        .add_plot(ScatterPlot::new(x_b, y_b));

    let fig3 = Figure::new().plot(axes3);
    fig3.save_svg("/tmp/scivex_scatter_groups.svg").unwrap();
    println!("  Saved multi-group scatter to /tmp/scivex_scatter_groups.svg");

    println!("\nAll plots generated successfully.");
}
