use scivex::viz::{Figure, Axes, HeatmapBuilder, ColorMap};

fn main() {
    println!("=== Heatmap Visualization ===\n");

    // 1. Basic heatmap: correlation-like matrix
    println!("--- Correlation Heatmap ---");
    let data = vec![
        vec![1.00, 0.85, 0.32, -0.12],
        vec![0.85, 1.00, 0.48, -0.05],
        vec![0.32, 0.48, 1.00,  0.67],
        vec![-0.12, -0.05, 0.67, 1.00],
    ];

    let labels = vec!["A".to_string(), "B".to_string(), "C".to_string(), "D".to_string()];

    let heatmap = HeatmapBuilder::new(data)
        .colormap(ColorMap::viridis())
        .show_values(true)
        .x_labels(labels.clone())
        .y_labels(labels);

    let axes = Axes::new()
        .title("Correlation Matrix")
        .add_plot(heatmap);

    let fig = Figure::new().plot(axes);
    fig.save_svg("/tmp/scivex_heatmap_correlation.svg").unwrap();
    println!("  Saved to /tmp/scivex_heatmap_correlation.svg");

    // 2. Larger heatmap: function values
    println!("\n--- Function Heatmap: f(x,y) = sin(x)*cos(y) ---");
    let n = 10;
    let mut grid: Vec<Vec<f64>> = Vec::new();
    for i in 0..n {
        let mut row = Vec::new();
        let x = i as f64 * 0.5;
        for j in 0..n {
            let y = j as f64 * 0.5;
            row.push(x.sin() * y.cos());
        }
        grid.push(row);
    }

    let heatmap2 = HeatmapBuilder::new(grid)
        .colormap(ColorMap::plasma());

    let axes2 = Axes::new()
        .title("sin(x) * cos(y)")
        .x_label("x")
        .y_label("y")
        .add_plot(heatmap2);

    let fig2 = Figure::new().plot(axes2);
    fig2.save_svg("/tmp/scivex_heatmap_function.svg").unwrap();
    println!("  Saved to /tmp/scivex_heatmap_function.svg");

    println!("\nAll heatmaps generated successfully.");
}
