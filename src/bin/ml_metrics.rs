use scivex::ml::metrics::{accuracy, f1_score, confusion_matrix, mse, r2_score};

fn main() {
    println!("=== ML Metrics ===\n");

    // Classification metrics
    let y_true = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    let y_pred = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];

    println!("Classification:");
    println!("  True:     {:?}", y_true);
    println!("  Predicted:{:?}", y_pred);

    let acc = accuracy(&y_true, &y_pred).unwrap();
    println!("  Accuracy: {:.4}", acc);

    let f1 = f1_score(&y_true, &y_pred).unwrap();
    println!("  F1 Score: {:.4}", f1);

    let cm = confusion_matrix(&y_true, &y_pred, 2).unwrap();
    println!("  Confusion Matrix:");
    for row in &cm {
        println!("    {:?}", row);
    }

    // Regression metrics
    println!("\nRegression:");
    let y_true_reg = [3.0, -0.5, 2.0, 7.0];
    let y_pred_reg = [2.5, 0.0, 2.0, 8.0];

    println!("  True:     {:?}", y_true_reg);
    println!("  Predicted:{:?}", y_pred_reg);

    let mse_val = mse(&y_true_reg, &y_pred_reg).unwrap();
    println!("  MSE:      {:.4}", mse_val);

    let r2 = r2_score(&y_true_reg, &y_pred_reg).unwrap();
    println!("  R²:       {:.4}", r2);
}
