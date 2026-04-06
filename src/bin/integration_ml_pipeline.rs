use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::ml::model_selection::train_test_split;
use scivex::ml::linear::{LinearRegression, Ridge};
use scivex::ml::tree::DecisionTreeClassifier;
use scivex::ml::metrics::{accuracy, r2_score, mse};

fn main() {
    println!("=== Integration: ML Model Comparison Pipeline ===\n");

    let mut rng = Rng::new(42);

    // --- Regression comparison ---
    println!("--- Regression: LinearRegression vs Ridge ---");
    let n = 150;
    let x_data: Vec<f64> = (0..n * 3).map(|_| rng.next_f64() * 10.0).collect();
    let y_data: Vec<f64> = (0..n).map(|i| {
        2.0 * x_data[i * 3] - 1.5 * x_data[i * 3 + 1] + 0.5 * x_data[i * 3 + 2]
            + (rng.next_f64() - 0.5) * 3.0
    }).collect();

    let x = Tensor::from_vec(x_data, vec![n, 3]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n]).unwrap();

    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, &mut rng).unwrap();
    println!("Train: {} samples, Test: {} samples\n", x_train.shape()[0], x_test.shape()[0]);

    // Linear Regression
    let mut lr = LinearRegression::new();
    lr.fit(&x_train, &y_train).unwrap();
    let lr_preds = lr.predict(&x_test).unwrap();
    let lr_mse = mse(y_test.as_slice(), lr_preds.as_slice()).unwrap();
    let lr_r2 = r2_score(y_test.as_slice(), lr_preds.as_slice()).unwrap();

    // Ridge Regression
    let mut ridge = Ridge::new(1.0).unwrap();
    ridge.fit(&x_train, &y_train).unwrap();
    let ridge_preds = ridge.predict(&x_test).unwrap();
    let ridge_mse = mse(y_test.as_slice(), ridge_preds.as_slice()).unwrap();
    let ridge_r2 = r2_score(y_test.as_slice(), ridge_preds.as_slice()).unwrap();

    println!("LinearRegression: MSE={:.4}, R²={:.4}", lr_mse, lr_r2);
    println!("Ridge(α=1.0):     MSE={:.4}, R²={:.4}", ridge_mse, ridge_r2);

    // --- Classification ---
    println!("\n--- Classification: Decision Tree ---");
    let n_cls = 100;
    let x_cls_data: Vec<f64> = (0..n_cls * 2).map(|_| rng.next_f64() * 10.0).collect();
    let y_cls_data: Vec<f64> = (0..n_cls).map(|i| {
        if x_cls_data[i * 2] + x_cls_data[i * 2 + 1] > 10.0 { 1.0 } else { 0.0 }
    }).collect();

    let x_cls = Tensor::from_vec(x_cls_data, vec![n_cls, 2]).unwrap();
    let y_cls = Tensor::from_vec(y_cls_data, vec![n_cls]).unwrap();

    let (xc_train, xc_test, yc_train, yc_test) =
        train_test_split(&x_cls, &y_cls, 0.3, &mut rng).unwrap();

    let mut tree = DecisionTreeClassifier::new(Some(5), 2);
    tree.fit(&xc_train, &yc_train).unwrap();
    let tree_preds = tree.predict(&xc_test).unwrap();
    let tree_acc = accuracy(yc_test.as_slice(), tree_preds.as_slice()).unwrap();

    println!("DecisionTree(depth=5): Accuracy={:.4}", tree_acc);
    println!("  Train: {} samples, Test: {} samples", xc_train.shape()[0], xc_test.shape()[0]);
}
