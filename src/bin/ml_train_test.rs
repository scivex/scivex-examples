use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::ml::model_selection::train_test_split;
use scivex::ml::linear::LinearRegression;
use scivex::ml::metrics::r2_score;

fn main() {
    println!("=== Train/Test Split ===\n");

    // Generate synthetic data: y = 2*x1 + 3*x2 + noise
    let mut rng = Rng::new(42);
    let n = 100;
    let x_data: Vec<f64> = (0..n * 2).map(|_| rng.next_f64() * 10.0).collect();
    let y_data: Vec<f64> = (0..n).map(|i| {
        2.0 * x_data[i * 2] + 3.0 * x_data[i * 2 + 1] + (rng.next_f64() - 0.5) * 2.0
    }).collect();

    let x = Tensor::from_vec(x_data, vec![n, 2]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n]).unwrap();

    // Split 80/20
    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, &mut rng).unwrap();
    println!("Total:    {} samples", n);
    println!("Training: {} samples", x_train.shape()[0]);
    println!("Testing:  {} samples\n", x_test.shape()[0]);

    // Fit on train, evaluate on test
    let mut model = LinearRegression::new();
    model.fit(&x_train, &y_train).unwrap();

    let train_preds = model.predict(&x_train).unwrap();
    let test_preds = model.predict(&x_test).unwrap();

    let train_r2 = r2_score(y_train.as_slice(), train_preds.as_slice()).unwrap();
    let test_r2 = r2_score(y_test.as_slice(), test_preds.as_slice()).unwrap();

    println!("Coefficients: {:?}", model.weights().unwrap());
    println!("Intercept:    {:.4}", model.bias().unwrap());
    println!("Train R²:     {:.4}", train_r2);
    println!("Test R²:      {:.4}", test_r2);
}
