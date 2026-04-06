use scivex::prelude::*;
use scivex::ml::preprocessing::StandardScaler;
use scivex::ml::linear::LinearRegression;

fn main() {
    println!("=== ML Pipeline: Scaler + Model ===\n");

    // Raw data with different scales (independent features)
    let x = Tensor::from_vec(vec![
        1.0, 100.0,
        2.0, 80.0,
        3.0, 120.0,
        4.0, 60.0,
        5.0, 90.0,
        6.0, 110.0,
        7.0, 70.0,
        8.0, 130.0,
    ], vec![8, 2]).unwrap();
    let y = Tensor::from_vec(vec![2.5, 3.0, 4.5, 3.5, 5.0, 6.0, 5.5, 7.5], vec![8]).unwrap();

    // Step 1: Scale features
    let mut scaler = StandardScaler::new();
    let x_scaled = scaler.fit_transform(&x).unwrap();
    println!("Original X (first row): [1.0, 100.0]");
    let first_row: Vec<f64> = x_scaled.as_slice()[..2].to_vec();
    println!("Scaled X (first row):   {:?}\n", first_row);

    // Step 2: Fit model on scaled data
    let mut model = LinearRegression::new();
    model.fit(&x_scaled, &y).unwrap();
    println!("Coefficients: {:?}", model.weights().unwrap());
    println!("Intercept:    {:.4}", model.bias().unwrap());

    // Step 3: Predict on new data (scale first!)
    let x_new = Tensor::from_vec(vec![9.0, 95.0], vec![1, 2]).unwrap();
    let x_new_scaled = scaler.transform(&x_new).unwrap();
    let pred = model.predict(&x_new_scaled).unwrap();
    println!("\nNew input: [9.0, 95.0]");
    println!("Prediction: {:.4}", pred.as_slice()[0]);
}
