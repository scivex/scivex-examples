use scivex::viz::{Figure, Axes, LinePlot, ScatterPlot};

fn main() {
    println!("=== Visualization ===\n");

    // Create data for sin and cos
    let n = 100;
    let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
    let sin_y: Vec<f64> = x.iter().map(|&xi| xi.sin()).collect();
    let cos_y: Vec<f64> = x.iter().map(|&xi| xi.cos()).collect();

    // Build chart using Figure -> Axes -> Plots
    let axes = Axes::new()
        .title("Trigonometric Functions")
        .x_label("x")
        .y_label("y")
        .add_plot(LinePlot::new(x.clone(), sin_y).label("sin(x)"))
        .add_plot(LinePlot::new(x.clone(), cos_y).label("cos(x)"));

    let fig = Figure::new()
        .size(800.0, 400.0)
        .plot(axes);

    // Render to SVG
    let svg_path = "/tmp/scivex_trig.svg";
    fig.save_svg(svg_path).unwrap();
    println!("Line chart saved to {}", svg_path);

    // Scatter plot
    let scatter_x: Vec<f64> = (0..50).map(|i| i as f64 * 0.2).collect();
    let scatter_y: Vec<f64> = scatter_x.iter().map(|&xi| xi.sin() + 0.1 * xi).collect();

    let scatter_axes = Axes::new()
        .title("Scatter Plot")
        .add_plot(ScatterPlot::new(scatter_x, scatter_y).label("data"));

    let fig2 = Figure::new().plot(scatter_axes);
    let svg_path2 = "/tmp/scivex_scatter.svg";
    fig2.save_svg(svg_path2).unwrap();
    println!("Scatter plot saved to {}", svg_path2);

    println!("\nDone! Open the SVG files in a browser to view.");
}
