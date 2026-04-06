use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::ml::neighbors::KNNClassifier;
use scivex::ml::metrics::accuracy;

fn main() {
    println!("=== K-Nearest Neighbors ===\n");

    let mut rng = Rng::new(42);

    // Generate 2-class data in 2D
    let n_per_class = 50;
    let n = n_per_class * 2;
    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_data = Vec::with_capacity(n);

    // Class 0: centered at (2, 2)
    for _ in 0..n_per_class {
        x_data.push(2.0 + rng.next_f64() * 2.0 - 1.0);
        x_data.push(2.0 + rng.next_f64() * 2.0 - 1.0);
        y_data.push(0.0);
    }
    // Class 1: centered at (5, 5)
    for _ in 0..n_per_class {
        x_data.push(5.0 + rng.next_f64() * 2.0 - 1.0);
        x_data.push(5.0 + rng.next_f64() * 2.0 - 1.0);
        y_data.push(1.0);
    }

    let x = Tensor::from_vec(x_data, vec![n, 2]).unwrap();
    let y = Tensor::from_vec(y_data.clone(), vec![n]).unwrap();

    // Test different K values
    for k in [1, 3, 5, 7, 11] {
        let mut knn = KNNClassifier::new(k).unwrap();
        knn.fit(&x, &y).unwrap();
        let preds = knn.predict(&x).unwrap();
        let acc = accuracy(y.as_slice(), preds.as_slice()).unwrap();
        println!("  K={:2}: Training accuracy = {:.4}", k, acc);
    }

    // Predict specific points
    println!("\nPredictions for test points:");
    let mut knn5 = KNNClassifier::new(5).unwrap();
    knn5.fit(&x, &y).unwrap();

    let test_points = Tensor::from_vec(
        vec![2.0, 2.0, 5.0, 5.0, 3.5, 3.5],
        vec![3, 2],
    ).unwrap();
    let test_preds = knn5.predict(&test_points).unwrap();

    for (i, label) in [(2.0, 2.0), (5.0, 5.0), (3.5, 3.5)].iter().enumerate() {
        println!("  ({:.1}, {:.1}) -> class {:.0}", label.0, label.1, test_preds.as_slice()[i]);
    }
}
