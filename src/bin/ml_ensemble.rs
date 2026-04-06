use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::ml::ensemble::{RandomForestClassifier, GradientBoostingClassifier};
use scivex::ml::metrics::accuracy;
use scivex::ml::model_selection::train_test_split;

fn main() {
    println!("=== Ensemble Methods ===\n");

    let mut rng = Rng::new(42);

    // Generate 3-class data
    let n_per_class = 50;
    let n = n_per_class * 3;
    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_data = Vec::with_capacity(n);

    // Class 0: cluster at (1, 1)
    for _ in 0..n_per_class {
        x_data.push(1.0 + rng.next_f64() * 2.0 - 1.0);
        x_data.push(1.0 + rng.next_f64() * 2.0 - 1.0);
        y_data.push(0.0);
    }
    // Class 1: cluster at (4, 1)
    for _ in 0..n_per_class {
        x_data.push(4.0 + rng.next_f64() * 2.0 - 1.0);
        x_data.push(1.0 + rng.next_f64() * 2.0 - 1.0);
        y_data.push(1.0);
    }
    // Class 2: cluster at (2.5, 4)
    for _ in 0..n_per_class {
        x_data.push(2.5 + rng.next_f64() * 2.0 - 1.0);
        x_data.push(4.0 + rng.next_f64() * 2.0 - 1.0);
        y_data.push(2.0);
    }

    let x = Tensor::from_vec(x_data, vec![n, 2]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n]).unwrap();

    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.3, &mut rng).unwrap();
    println!("Train: {} samples, Test: {} samples\n", x_train.shape()[0], x_test.shape()[0]);

    // 1. Random Forest
    println!("--- Random Forest ---");
    for n_trees in [10, 50, 100] {
        let mut rf = RandomForestClassifier::new(n_trees, Some(5), None, 42).unwrap();
        rf.fit(&x_train, &y_train).unwrap();
        let train_preds = rf.predict(&x_train).unwrap();
        let test_preds = rf.predict(&x_test).unwrap();
        let train_acc = accuracy(y_train.as_slice(), train_preds.as_slice()).unwrap();
        let test_acc = accuracy(y_test.as_slice(), test_preds.as_slice()).unwrap();
        println!("  {} trees: train={:.4}, test={:.4}", n_trees, train_acc, test_acc);
    }

    // 2. Gradient Boosting
    println!("\n--- Gradient Boosting ---");
    for n_estimators in [10, 50, 100] {
        let mut gb = GradientBoostingClassifier::new(n_estimators, 0.1, Some(3)).unwrap();
        gb.fit(&x_train, &y_train).unwrap();
        let train_preds = gb.predict(&x_train).unwrap();
        let test_preds = gb.predict(&x_test).unwrap();
        let train_acc = accuracy(y_train.as_slice(), train_preds.as_slice()).unwrap();
        let test_acc = accuracy(y_test.as_slice(), test_preds.as_slice()).unwrap();
        println!("  {} estimators: train={:.4}, test={:.4}", n_estimators, train_acc, test_acc);
    }
}
