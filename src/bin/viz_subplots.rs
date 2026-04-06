use scivex::viz::{Figure, Axes, LinePlot, Layout};

fn main() {
    println!("=== Subplots (Multi-Panel Figures) ===\n");

    let x: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
    let sin_y: Vec<f64> = x.iter().map(|&v| v.sin()).collect();
    let cos_y: Vec<f64> = x.iter().map(|&v| v.cos()).collect();
    let tan_y: Vec<f64> = x.iter().map(|&v| v.tan().max(-5.0).min(5.0)).collect();
    let exp_y: Vec<f64> = x.iter().map(|&v| (-v * 0.1).exp()).collect();

    let ax1 = Axes::new()
        .title("sin(x)")
        .add_plot(LinePlot::new(x.clone(), sin_y).label("sin"));

    let ax2 = Axes::new()
        .title("cos(x)")
        .add_plot(LinePlot::new(x.clone(), cos_y).label("cos"));

    let ax3 = Axes::new()
        .title("tan(x)")
        .y_range(-5.0, 5.0)
        .add_plot(LinePlot::new(x.clone(), tan_y).label("tan"));

    let ax4 = Axes::new()
        .title("exp(-x/10)")
        .add_plot(LinePlot::new(x.clone(), exp_y).label("decay"));

    let fig = Figure::new()
        .size(1000.0, 800.0)
        .layout(Layout::grid(2, 2))
        .add_axes(0, 0, ax1)
        .add_axes(0, 1, ax2)
        .add_axes(1, 0, ax3)
        .add_axes(1, 1, ax4);

    let path = "/tmp/scivex_subplots.svg";
    fig.save_svg(path).unwrap();
    println!("2x2 subplot grid saved to {}", path);
    println!("Open in a browser to view.");
}
