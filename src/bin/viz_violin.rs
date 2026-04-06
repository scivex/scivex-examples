use scivex::core::random::Rng;
use scivex::viz::{Figure, Axes, ViolinPlot};

fn main() {
    println!("=== Violin Plots ===\n");

    let mut rng = Rng::new(42);

    // Generate data from different "distributions"
    let group_a: Vec<f64> = (0..100).map(|_| 5.0 + (rng.next_f64() - 0.5) * 2.0).collect();
    let group_b: Vec<f64> = (0..100).map(|_| 7.0 + (rng.next_f64() - 0.5) * 6.0).collect();
    let group_c: Vec<f64> = (0..100).map(|i| {
        if i < 50 { 3.0 + (rng.next_f64() - 0.5) * 2.0 }
        else { 9.0 + (rng.next_f64() - 0.5) * 2.0 }
    }).collect();

    // Print basic stats
    for (name, data) in &[("A", &group_a), ("B", &group_b), ("C", &group_c)] {
        let mean: f64 = data.iter().sum::<f64>() / data.len() as f64;
        let min = data.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        println!("  Group {}: mean={:.2}, range=[{:.2}, {:.2}]", name, mean, min, max);
    }

    // ViolinPlot takes Vec<Vec<f64>> — multiple groups
    let violin = ViolinPlot::new(vec![group_a, group_b, group_c]);
    let axes = Axes::new()
        .title("Score Distribution by Group")
        .x_label("Group")
        .y_label("Score")
        .add_plot(violin);

    let fig = Figure::new().plot(axes);
    fig.save_svg("/tmp/scivex_violin_plot.svg").unwrap();
    println!("\n  Saved violin plot to /tmp/scivex_violin_plot.svg");
}
