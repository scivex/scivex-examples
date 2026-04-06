use scivex::viz::{Figure, Axes, PieChart, BoxPlotBuilder};

fn main() {
    println!("=== Pie Charts & Box Plots ===\n");

    // 1. Pie chart
    println!("--- Pie Chart ---");
    let values = vec![35.0, 25.0, 20.0, 15.0, 5.0];
    let labels = vec![
        "Python".to_string(), "JavaScript".to_string(),
        "Rust".to_string(), "Go".to_string(), "Other".to_string(),
    ];

    let pie = PieChart::new(values).labels(labels);
    let axes = Axes::new()
        .title("Programming Language Usage")
        .add_plot(pie);

    let fig = Figure::new().plot(axes);
    fig.save_svg("/tmp/scivex_pie_chart.svg").unwrap();
    println!("  Saved pie chart to /tmp/scivex_pie_chart.svg");

    // 2. Box plot
    println!("\n--- Box Plot ---");
    let group_a: Vec<f64> = vec![2.0, 3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 15.0];
    let group_b: Vec<f64> = vec![1.0, 2.0, 3.0, 3.5, 4.0, 4.0, 4.5, 5.0, 5.5, 6.0];
    let group_c: Vec<f64> = vec![5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.0, 8.5, 9.0, 9.5];

    let boxplot = BoxPlotBuilder::new(vec![group_a, group_b, group_c]);
    let axes2 = Axes::new()
        .title("Score Distribution by Group")
        .x_label("Group")
        .y_label("Score")
        .add_plot(boxplot);

    let fig2 = Figure::new().plot(axes2);
    fig2.save_svg("/tmp/scivex_box_plot.svg").unwrap();
    println!("  Saved box plot to /tmp/scivex_box_plot.svg");

    println!("\nAll plots generated successfully.");
}
