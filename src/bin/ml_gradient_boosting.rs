use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::ml::ensemble::{GBLoss, GradientBoostingClassifier, GradientBoostingRegressor};
use scivex::ml::metrics::{accuracy, mse, r2_score};
use scivex::ml::model_selection::train_test_split;

fn main() {
    println!("=== Gradient Boosting Models ===\n");

    let mut rng = Rng::new(42);

    // --- Classification: two overlapping clusters ---
    println!("--- Classification (2 classes, overlapping) ---");
    let n_per_class = 80;
    let n = n_per_class * 2;
    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_data = Vec::with_capacity(n);

    // Class 0: centered at (1, 1) with spread
    for _ in 0..n_per_class {
        x_data.push(1.0 + rng.next_f64() * 3.0 - 1.5);
        x_data.push(1.0 + rng.next_f64() * 3.0 - 1.5);
        y_data.push(0.0);
    }
    // Class 1: centered at (3, 3) with overlap
    for _ in 0..n_per_class {
        x_data.push(3.0 + rng.next_f64() * 3.0 - 1.5);
        x_data.push(3.0 + rng.next_f64() * 3.0 - 1.5);
        y_data.push(1.0);
    }

    let x = Tensor::from_vec(x_data, vec![n, 2]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n]).unwrap();
    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.25, &mut rng).unwrap();
    println!("Train: {}, Test: {}\n", x_train.shape()[0], x_test.shape()[0]);

    // Compare learning rates
    println!("  n_est  lr     train_acc  test_acc");
    for &(n_est, lr) in &[(50, 0.05), (50, 0.1), (100, 0.1), (100, 0.3)] {
        let mut gb = GradientBoostingClassifier::new(n_est, lr, Some(3)).unwrap();
        gb.fit(&x_train, &y_train).unwrap();
        let tr_acc = accuracy(y_train.as_slice(), gb.predict(&x_train).unwrap().as_slice()).unwrap();
        let te_acc = accuracy(y_test.as_slice(), gb.predict(&x_test).unwrap().as_slice()).unwrap();
        println!("  {:>4}   {:.2}   {:.4}     {:.4}", n_est, lr, tr_acc, te_acc);
    }

    // --- Regression: nonlinear function y = sin(x1) + x2^2 + noise ---
    println!("\n--- Regression (nonlinear function) ---");
    let n_reg = 200;
    let mut xr_data = Vec::with_capacity(n_reg * 2);
    let mut yr_data = Vec::with_capacity(n_reg);

    for _ in 0..n_reg {
        let x1 = rng.next_f64() * 6.0 - 3.0;
        let x2 = rng.next_f64() * 4.0 - 2.0;
        let noise = (rng.next_f64() - 0.5) * 0.4;
        xr_data.push(x1);
        xr_data.push(x2);
        yr_data.push(x1.sin() + x2 * x2 + noise);
    }

    let xr = Tensor::from_vec(xr_data, vec![n_reg, 2]).unwrap();
    let yr = Tensor::from_vec(yr_data, vec![n_reg]).unwrap();
    let (xr_train, xr_test, yr_train, yr_test) = train_test_split(&xr, &yr, 0.25, &mut rng).unwrap();
    println!("Train: {}, Test: {}\n", xr_train.shape()[0], xr_test.shape()[0]);

    println!("  n_est  lr     train_mse  test_mse   test_r2");
    for &(n_est, lr) in &[(50, 0.05), (50, 0.1), (100, 0.1), (200, 0.1)] {
        let mut gb = GradientBoostingRegressor::new(n_est, lr, Some(4), GBLoss::Mse).unwrap();
        gb.fit(&xr_train, &yr_train).unwrap();
        let tr_pred = gb.predict(&xr_train).unwrap();
        let te_pred = gb.predict(&xr_test).unwrap();
        let tr_mse = mse(yr_train.as_slice(), tr_pred.as_slice()).unwrap();
        let te_mse = mse(yr_test.as_slice(), te_pred.as_slice()).unwrap();
        let te_r2 = r2_score(yr_test.as_slice(), te_pred.as_slice()).unwrap();
        println!("  {:>4}   {:.2}   {:.4}     {:.4}     {:.4}", n_est, lr, tr_mse, te_mse, te_r2);
    }

    // --- Huber loss comparison ---
    println!("\n--- Loss Function Comparison (100 estimators, lr=0.1) ---");
    for (name, loss) in [("MSE", GBLoss::Mse), ("MAE", GBLoss::Mae), ("Huber", GBLoss::Huber)] {
        let mut gb = GradientBoostingRegressor::new(100, 0.1, Some(4), loss).unwrap();
        gb.fit(&xr_train, &yr_train).unwrap();
        let te_pred = gb.predict(&xr_test).unwrap();
        let te_mse = mse(yr_test.as_slice(), te_pred.as_slice()).unwrap();
        let te_r2 = r2_score(yr_test.as_slice(), te_pred.as_slice()).unwrap();
        println!("  {:<5}  mse={:.4}  r2={:.4}", name, te_mse, te_r2);
    }
}
