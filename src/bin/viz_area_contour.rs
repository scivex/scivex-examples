use scivex::viz::{Figure, Axes, AreaPlot, ContourPlot};

fn main() {
    println!("=== Area & Contour Plots ===\n");

    // 1. Area plot
    println!("--- Area Plot ---");
    let x: Vec<f64> = (0..50).map(|i| i as f64 * 0.2).collect();
    let y: Vec<f64> = x.iter().map(|&xi| (xi * 0.5).sin().abs() * 10.0).collect();

    let area = AreaPlot::new(x, y);
    let axes = Axes::new()
        .title("Area: |sin(x/2)| * 10")
        .x_label("Time")
        .y_label("Value")
        .add_plot(area);

    let fig = Figure::new().plot(axes);
    fig.save_svg("/tmp/scivex_area_plot.svg").unwrap();
    println!("  Saved area plot to /tmp/scivex_area_plot.svg");

    // 2. Contour plot
    println!("\n--- Contour Plot ---");
    let n = 20;
    let mut z = Vec::new();
    for i in 0..n {
        let mut row = Vec::new();
        let x = (i as f64 - n as f64 / 2.0) * 0.3;
        for j in 0..n {
            let y = (j as f64 - n as f64 / 2.0) * 0.3;
            row.push((-x * x - y * y).exp());
        }
        z.push(row);
    }

    let contour = ContourPlot::new(z, 10);
    let axes2 = Axes::new()
        .title("Contour: exp(-x^2 - y^2)")
        .x_label("x")
        .y_label("y")
        .add_plot(contour);

    let fig2 = Figure::new().plot(axes2);
    fig2.save_svg("/tmp/scivex_contour_plot.svg").unwrap();
    println!("  Saved contour plot to /tmp/scivex_contour_plot.svg");

    println!("\nAll plots generated successfully.");
}
