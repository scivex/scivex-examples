use scivex::stats::timeseries::{acf, pacf, seasonal_decompose, adf_test};

fn main() {
    println!("=== Time Series Analysis ===\n");

    // Generate seasonal data: trend + seasonality + noise
    let n = 120; // 10 "years" of monthly data
    let data: Vec<f64> = (0..n).map(|i| {
        let trend = 0.05 * i as f64;
        let seasonal = 3.0 * (2.0 * std::f64::consts::PI * i as f64 / 12.0).sin();
        let noise = ((i * 7 + 13) % 100) as f64 / 100.0 - 0.5;
        trend + seasonal + noise + 10.0
    }).collect();

    println!("Generated {} monthly observations with trend + seasonality\n", n);

    // 1. Autocorrelation
    println!("--- Autocorrelation (ACF) ---");
    let acf_vals = acf(&data, 24).unwrap();
    println!("  Lag  0: {:.4}", acf_vals[0]);
    println!("  Lag  1: {:.4}", acf_vals[1]);
    println!("  Lag  6: {:.4}", acf_vals[6]);
    println!("  Lag 12: {:.4} (seasonal peak expected)", acf_vals[12]);
    println!("  Lag 24: {:.4}", acf_vals[24]);

    // 2. Partial Autocorrelation
    println!("\n--- Partial Autocorrelation (PACF) ---");
    let pacf_vals = pacf(&data, 12).unwrap();
    for lag in [1, 2, 6, 12] {
        println!("  Lag {:2}: {:.4}", lag, pacf_vals[lag]);
    }

    // 3. Seasonal Decomposition
    println!("\n--- Seasonal Decomposition (period=12) ---");
    let decomp = seasonal_decompose(&data, 12).unwrap();
    println!("  Trend (first 5):    {:?}", &decomp.trend[..5].iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>());
    println!("  Seasonal (first 5): {:?}", &decomp.seasonal[..5].iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>());
    println!("  Residual (first 5): {:?}", &decomp.residual[..5].iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>());

    // 4. Augmented Dickey-Fuller test (stationarity)
    println!("\n--- Augmented Dickey-Fuller Test ---");
    let adf = adf_test(&data, None).unwrap();
    println!("  ADF statistic: {:.4}", adf.statistic);
    println!("  Lags used:     {}", adf.n_lags);
    println!("  N observations:{}", adf.n_obs);
    println!("  Reject null (stationary): {}", adf.reject_null);
}
