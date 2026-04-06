use scivex::stats::timeseries::{Arima, ExponentialSmoothing};

fn main() {
    println!("=== Time Series Forecasting ===\n");

    // Generate autoregressive data: y_t = 0.7*y_{t-1} + noise
    let n = 100;
    let mut data = vec![0.0_f64; n];
    let mut val = 0.0;
    for i in 0..n {
        val = 0.7 * val + ((i * 13 + 7) % 100) as f64 / 100.0 - 0.5;
        data[i] = val + 10.0;
    }

    println!("Data: {} observations, last 5: {:?}",
        n, data[n-5..].iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>());

    // 1. ARIMA(1,0,0) — AR(1) model
    println!("\n--- ARIMA(1,0,0) ---");
    let mut arima = Arima::new(1, 0, 0).unwrap();
    arima.fit(&data).unwrap();
    let forecast = arima.forecast(5).unwrap();
    println!("  5-step forecast: {:?}", forecast.iter().map(|v| format!("{:.4}", v)).collect::<Vec<_>>());

    // 2. ARIMA(1,1,1) — with differencing and MA
    println!("\n--- ARIMA(1,1,1) ---");
    let mut arima2 = Arima::new(1, 1, 1).unwrap();
    arima2.fit(&data).unwrap();
    let forecast2 = arima2.forecast(5).unwrap();
    println!("  5-step forecast: {:?}", forecast2.iter().map(|v| format!("{:.4}", v)).collect::<Vec<_>>());

    // 3. Simple Exponential Smoothing
    println!("\n--- Simple Exponential Smoothing (α=0.3) ---");
    let mut ses = ExponentialSmoothing::simple(0.3).unwrap();
    ses.fit(&data).unwrap();
    let ses_forecast = ses.forecast(5).unwrap();
    println!("  5-step forecast: {:?}", ses_forecast.iter().map(|v| format!("{:.4}", v)).collect::<Vec<_>>());

    // 4. Holt's method (trend)
    println!("\n--- Holt's Method (α=0.3, β=0.1) ---");
    let mut holt = ExponentialSmoothing::holt(0.3, 0.1).unwrap();
    holt.fit(&data).unwrap();
    let holt_forecast = holt.forecast(5).unwrap();
    println!("  5-step forecast: {:?}", holt_forecast.iter().map(|v| format!("{:.4}", v)).collect::<Vec<_>>());

    // 5. Seasonal data with Holt-Winters
    println!("\n--- Holt-Winters (seasonal, period=12) ---");
    let seasonal_data: Vec<f64> = (0..120).map(|i| {
        let trend = 0.02 * i as f64;
        let season = 3.0 * (2.0 * std::f64::consts::PI * i as f64 / 12.0).sin();
        10.0 + trend + season
    }).collect();

    let mut hw = ExponentialSmoothing::holt_winters(0.3, 0.1, 0.2, 12).unwrap();
    hw.fit(&seasonal_data).unwrap();
    let hw_forecast = hw.forecast(12).unwrap();
    println!("  12-step forecast: {:?}", hw_forecast.iter().map(|v| format!("{:.2}", v)).collect::<Vec<_>>());
}
