use scivex::prelude::*;
use scivex::ml::linear::{LinearRegression, Ridge, LogisticRegression};

fn main() {
    println!("=== Linear Models ===\n");

    // Linear Regression: y = 2x + 1
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], vec![10, 1]).unwrap();
    let y = Tensor::from_vec(vec![3.1, 4.9, 7.2, 8.8, 11.1, 12.9, 15.0, 17.1, 18.9, 21.0], vec![10]).unwrap();

    let mut lr = LinearRegression::new();
    lr.fit(&x, &y).unwrap();
    println!("Linear Regression (y ≈ 2x + 1):");
    println!("  Coefficients: {:?}", lr.weights().unwrap());
    println!("  Intercept:    {:.4}", lr.bias().unwrap());

    let pred = lr.predict(&x).unwrap();
    println!("  Predictions:  {:?}\n", pred);

    // Ridge Regression
    let mut ridge = Ridge::new(1.0).unwrap();
    ridge.fit(&x, &y).unwrap();
    println!("Ridge Regression (alpha=1.0):");
    println!("  Coefficients: {:?}", ridge.weights().unwrap());
    println!("  Intercept:    {:.4}\n", ridge.bias().unwrap());

    // Logistic Regression
    let x_cls = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![8, 1]).unwrap();
    let y_cls = Tensor::from_vec(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], vec![8]).unwrap();

    let mut logistic = LogisticRegression::new(0.1, 1000, 1e-6).unwrap();
    logistic.fit(&x_cls, &y_cls).unwrap();
    let preds = logistic.predict(&x_cls).unwrap();
    println!("Logistic Regression:");
    println!("  Predictions: {:?}", preds);
}
