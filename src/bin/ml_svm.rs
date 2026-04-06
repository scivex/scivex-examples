use scivex::prelude::*;
use scivex::ml::svm::{SVC, Kernel};

fn main() {
    println!("=== Support Vector Machine ===\n");

    // Linearly separable data
    let x = Tensor::from_vec(vec![
        1.0, 1.0,  1.5, 1.5,  2.0, 1.0,  1.0, 2.0,  // Class 0
        4.0, 4.0,  4.5, 4.5,  5.0, 4.0,  4.0, 5.0,  // Class 1
    ], vec![8, 2]).unwrap();
    let y = Tensor::from_vec(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], vec![8]).unwrap();

    // Linear SVM
    let mut svc = SVC::new(Kernel::Linear, 1.0).unwrap();
    svc.fit(&x, &y).unwrap();
    let preds = svc.predict(&x).unwrap();
    println!("Linear SVM predictions: {:?}", preds);

    // RBF kernel SVM
    let mut svc_rbf = SVC::new(Kernel::Rbf { gamma: 0.5 }, 1.0).unwrap();
    svc_rbf.fit(&x, &y).unwrap();
    let preds_rbf = svc_rbf.predict(&x).unwrap();
    println!("RBF SVM predictions:    {:?}", preds_rbf);

    // Test on new data
    let x_test = Tensor::from_vec(vec![2.5, 2.5, 3.5, 3.5], vec![2, 2]).unwrap();
    let test_preds = svc.predict(&x_test).unwrap();
    println!("\nTest predictions for [2.5,2.5] and [3.5,3.5]: {:?}", test_preds);
}
