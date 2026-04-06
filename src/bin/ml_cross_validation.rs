use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::ml::model_selection::KFold;
use scivex::ml::linear::LinearRegression;
use scivex::ml::metrics::r2_score;

fn main() {
    println!("=== K-Fold Cross Validation ===\n");

    let mut rng = Rng::new(42);

    // Generate data: y = 2*x1 + 3*x2 + noise
    let n = 100;
    let x_data: Vec<f64> = (0..n * 2).map(|_| rng.next_f64() * 10.0).collect();
    let y_data: Vec<f64> = (0..n).map(|i| {
        2.0 * x_data[i * 2] + 3.0 * x_data[i * 2 + 1] + (rng.next_f64() - 0.5) * 2.0
    }).collect();

    let x = Tensor::from_vec(x_data, vec![n, 2]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n]).unwrap();

    // 5-fold cross validation
    let n_folds = 5;
    let kfold = KFold::new(n_folds, n, &mut rng).unwrap();

    println!("5-Fold Cross Validation with LinearRegression\n");

    let mut fold_scores = Vec::new();

    for (fold_idx, (train_idx, test_idx)) in kfold.iter().enumerate() {
        // Extract train/test sets
        let x_slice = x.as_slice();
        let y_slice = y.as_slice();

        let x_train_data: Vec<f64> = train_idx.iter()
            .flat_map(|&i| vec![x_slice[i * 2], x_slice[i * 2 + 1]])
            .collect();
        let y_train_data: Vec<f64> = train_idx.iter().map(|&i| y_slice[i]).collect();
        let x_test_data: Vec<f64> = test_idx.iter()
            .flat_map(|&i| vec![x_slice[i * 2], x_slice[i * 2 + 1]])
            .collect();
        let y_test_data: Vec<f64> = test_idx.iter().map(|&i| y_slice[i]).collect();

        let x_train = Tensor::from_vec(x_train_data, vec![train_idx.len(), 2]).unwrap();
        let y_train = Tensor::from_vec(y_train_data.clone(), vec![train_idx.len()]).unwrap();
        let x_test = Tensor::from_vec(x_test_data, vec![test_idx.len(), 2]).unwrap();

        let mut model = LinearRegression::new();
        model.fit(&x_train, &y_train).unwrap();
        let preds = model.predict(&x_test).unwrap();
        let r2 = r2_score(&y_test_data, preds.as_slice()).unwrap();

        println!("  Fold {}: train={}, test={}, R²={:.4}",
            fold_idx + 1, train_idx.len(), test_idx.len(), r2);
        fold_scores.push(r2);
    }

    let mean_r2: f64 = fold_scores.iter().sum::<f64>() / n_folds as f64;
    let std_r2: f64 = (fold_scores.iter().map(|s| (s - mean_r2).powi(2)).sum::<f64>()
        / (n_folds - 1) as f64).sqrt();

    println!("\nMean R²: {:.4} ± {:.4}", mean_r2, std_r2);
}
