use scivex::prelude::*;
use scivex::ml::tree::DecisionTreeClassifier;
use scivex::ml::ensemble::RandomForestClassifier;

fn main() {
    println!("=== Decision Trees & Random Forests ===\n");

    // Simple classification: XOR-like pattern
    let x = Tensor::from_vec(vec![
        0.0, 0.0,  0.0, 1.0,  1.0, 0.0,  1.0, 1.0,
        0.1, 0.1,  0.1, 0.9,  0.9, 0.1,  0.9, 0.9,
    ], vec![8, 2]).unwrap();
    let y = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], vec![8]).unwrap();

    // Decision Tree
    let mut tree = DecisionTreeClassifier::new(None, 2);
    tree.fit(&x, &y).unwrap();
    let tree_preds = tree.predict(&x).unwrap();
    println!("Decision Tree:");
    println!("  Predictions: {:?}", tree_preds);

    // Random Forest
    let mut rf = RandomForestClassifier::new(10, None, None, 42).unwrap();
    rf.fit(&x, &y).unwrap();
    let rf_preds = rf.predict(&x).unwrap();
    println!("\nRandom Forest (10 trees):");
    println!("  Predictions: {:?}", rf_preds);
}
