use scivex::viz::{Figure, Axes, BarPlot, Histogram};

fn main() {
    println!("=== Bar Charts & Histograms ===\n");

    // Bar chart
    let categories = vec![
        "Rust".to_string(), "Python".to_string(), "Go".to_string(),
        "Java".to_string(), "C++".to_string(),
    ];
    let values = vec![95.0, 88.0, 82.0, 78.0, 85.0];

    let axes = Axes::new()
        .title("Language Performance Scores")
        .x_label("Language")
        .y_label("Score")
        .add_plot(BarPlot::new(categories, values).label("score"));

    let fig = Figure::new().size(800.0, 400.0).plot(axes);
    let path = "/tmp/scivex_bar.svg";
    fig.save_svg(path).unwrap();
    println!("Bar chart saved to {}", path);

    // Histogram
    let data: Vec<f64> = (0..500).map(|i| {
        let x = i as f64 * 0.01;
        (x * 3.0).sin() * 2.0 + x * 0.5
    }).collect();

    let hist_axes = Axes::new()
        .title("Data Distribution")
        .x_label("Value")
        .y_label("Frequency")
        .add_plot(Histogram::new(data, 30).label("samples"));

    let fig2 = Figure::new().size(800.0, 400.0).plot(hist_axes);
    let path2 = "/tmp/scivex_histogram.svg";
    fig2.save_svg(path2).unwrap();
    println!("Histogram saved to {}", path2);

    println!("\nDone! Open SVG files in a browser to view.");
}
