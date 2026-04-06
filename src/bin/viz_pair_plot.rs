use scivex::core::random::Rng;
use scivex::viz::PairPlot;

fn main() {
    println!("=== Pair Plot ===\n");

    let mut rng = Rng::new(42);
    let n = 100;

    // Generate 4 correlated features
    let x1: Vec<f64> = (0..n).map(|_| rng.next_f64() * 10.0).collect();
    let x2: Vec<f64> = x1.iter().map(|&v| v * 0.8 + (rng.next_f64() - 0.5) * 3.0).collect();
    let x3: Vec<f64> = (0..n).map(|_| rng.next_f64() * 10.0).collect();
    let x4: Vec<f64> = x3.iter().map(|&v| -v + 10.0 + (rng.next_f64() - 0.5) * 2.0).collect();

    // Print correlation summary
    println!("  {} samples, 4 features", n);
    for (name, data) in &[("x1", &x1), ("x2", &x2), ("x3", &x3), ("x4", &x4)] {
        let mean: f64 = data.iter().sum::<f64>() / n as f64;
        println!("  {}: mean={:.2}", name, mean);
    }

    let pair = PairPlot::new(vec![x1, x2, x3, x4])
        .labels(&["x1", "x2", "x3", "x4"]);

    let fig = pair.build();
    fig.save_svg("/tmp/scivex_pair_plot.svg").unwrap();
    println!("\n  Saved pair plot to /tmp/scivex_pair_plot.svg");
}
