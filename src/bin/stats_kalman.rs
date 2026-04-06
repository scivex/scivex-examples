use scivex::prelude::*;
use scivex::stats::kalman::KalmanFilter;

fn main() {
    println!("=== Kalman Filter ===\n");

    // Track a 1D object moving with constant velocity
    // State: [position, velocity]
    // Observation: position only (noisy)

    let dt = 1.0_f64;

    // Transition matrix: x_{k+1} = F * x_k
    // [pos]   = [1 dt] [pos]
    // [vel]     [0  1] [vel]
    let f = Tensor::from_vec(vec![1.0, dt, 0.0, 1.0], vec![2, 2]).unwrap();

    // Observation matrix: we only observe position
    let h = Tensor::from_vec(vec![1.0, 0.0], vec![1, 2]).unwrap();

    // Process noise (small)
    let q = Tensor::from_vec(vec![0.01, 0.0, 0.0, 0.01], vec![2, 2]).unwrap();

    // Measurement noise
    let r = Tensor::from_vec(vec![1.0], vec![1, 1]).unwrap();

    // Initial state: position=0, velocity=1
    let initial_cov = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
    let mut kf = KalmanFilter::new(2, &[0.0, 1.0], &initial_cov).unwrap();

    // Simulate noisy measurements of an object moving at velocity ≈ 2
    let true_velocity = 2.0;
    let measurements: Vec<f64> = (0..20).map(|i| {
        let true_pos = true_velocity * i as f64;
        let noise = ((i * 37 + 13) % 100) as f64 / 50.0 - 1.0;  // [-1, 1]
        true_pos + noise
    }).collect();

    println!("{:>4} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Step", "Meas", "TruePos", "EstPos", "EstVel");
    println!("{:-<4}-+-{:-<8}-+-{:-<8}-+-{:-<8}-+-{:-<8}", "", "", "", "", "");

    for (i, &meas) in measurements.iter().enumerate() {
        // Predict
        kf.predict(&f, &q).unwrap();

        // Update with measurement
        kf.update(&[meas], &h, &r).unwrap();

        let state = kf.state();
        let true_pos = true_velocity * i as f64;

        if i % 2 == 0 {
            println!("{:4} | {:8.2} | {:8.2} | {:8.2} | {:8.2}",
                i, meas, true_pos, state[0], state[1]);
        }
    }

    let final_state = kf.state();
    println!("\nFinal estimates:");
    println!("  Position: {:.4} (true: {:.1})", final_state[0], true_velocity * 19.0);
    println!("  Velocity: {:.4} (true: {:.1})", final_state[1], true_velocity);
}
