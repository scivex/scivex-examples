use scivex::core::random::Rng;
use scivex::stats::descriptive::{mean, variance, skewness, kurtosis};
use scivex::stats::hypothesis::t_test_one_sample;
use scivex::viz::{Figure, Axes, Histogram, LinePlot};

fn main() {
    println!("=== Exploratory Data Analysis Pipeline ===\n");

    let mut rng = Rng::new(42);

    // Generate synthetic "experiment" data
    let n = 200;
    let data: Vec<f64> = (0..n).map(|_| {
        // Normal-like via CLT (sum of 12 uniform - 6)
        let sum: f64 = (0..12).map(|_| rng.next_f64()).sum();
        (sum - 6.0) * 2.0 + 50.0
    }).collect();

    // 1. Descriptive statistics
    println!("--- Descriptive Statistics ---");
    let m: f64 = mean(&data).unwrap();
    let v: f64 = variance(&data).unwrap();
    let sk: f64 = skewness(&data).unwrap();
    let ku: f64 = kurtosis(&data).unwrap();
    let min_val = data.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_val = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    println!("  N:        {}", n);
    println!("  Mean:     {:.4}", m);
    println!("  Variance: {:.4}", v);
    println!("  Std Dev:  {:.4}", v.sqrt());
    println!("  Skewness: {:.4}", sk);
    println!("  Kurtosis: {:.4}", ku);
    println!("  Range:    [{:.2}, {:.2}]", min_val, max_val);

    // 2. Hypothesis test: is mean = 50?
    println!("\n--- Hypothesis Test: mean = 50? ---");
    let test = t_test_one_sample(&data, 50.0).unwrap();
    println!("  t-statistic: {:.4}", test.statistic);
    println!("  p-value:     {:.4}", test.p_value);
    println!("  Reject H0 at alpha=0.05: {}", test.p_value < 0.05);

    // 3. Histogram visualization
    println!("\n--- Visualization ---");
    let hist = Histogram::new(data.clone(), 20);
    let axes = Axes::new()
        .title("Data Distribution")
        .x_label("Value")
        .y_label("Count")
        .add_plot(hist);

    let fig = Figure::new().plot(axes);
    fig.save_svg("/tmp/scivex_eda_histogram.svg").unwrap();
    println!("  Saved histogram to /tmp/scivex_eda_histogram.svg");

    // 4. Running mean plot
    let window = 20;
    let running_means: Vec<f64> = (0..n - window + 1).map(|i| {
        data[i..i + window].iter().sum::<f64>() / window as f64
    }).collect();
    let x_vals: Vec<f64> = (0..running_means.len()).map(|i| i as f64).collect();

    let line = LinePlot::new(x_vals, running_means);
    let axes2 = Axes::new()
        .title("Running Mean (window=20)")
        .x_label("Index")
        .y_label("Mean")
        .add_plot(line);

    let fig2 = Figure::new().plot(axes2);
    fig2.save_svg("/tmp/scivex_eda_running_mean.svg").unwrap();
    println!("  Saved running mean to /tmp/scivex_eda_running_mean.svg");
}
