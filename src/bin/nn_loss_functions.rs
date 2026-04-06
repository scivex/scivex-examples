use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Neural Network Loss Functions ===\n");

    let mut rng = Rng::new(42);

    // 1. MSE Loss (regression)
    println!("--- MSE Loss ---");
    let predictions = Variable::new(
        Tensor::from_vec(vec![2.5, 0.0, 2.1, 7.8], vec![4, 1]).unwrap(), true,
    );
    let targets = Variable::new(
        Tensor::from_vec(vec![3.0, -0.5, 2.0, 7.0], vec![4, 1]).unwrap(), false,
    );
    let mse = mse_loss(&predictions, &targets).unwrap();
    println!("  Predictions: {:?}", predictions.data().as_slice());
    println!("  Targets:     {:?}", targets.data().as_slice());
    println!("  MSE Loss:    {:.6}", mse.data().as_slice()[0]);

    // 2. Cross-Entropy Loss (classification)
    println!("\n--- Cross-Entropy Loss ---");
    // Logits for 3 samples, 4 classes
    let logits = Variable::new(
        Tensor::from_vec(vec![
            2.0, 1.0, 0.1, -1.0,  // sample 1: class 0
            0.5, 2.5, 0.3, -0.5,  // sample 2: class 1
            -1.0, 0.2, 3.0, 0.1,  // sample 3: class 2
        ], vec![3, 4]).unwrap(), true,
    );

    // One-hot targets
    let one_hot_targets = Variable::new(
        Tensor::from_vec(vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ], vec![3, 4]).unwrap(), false,
    );

    let ce = cross_entropy_loss(&logits, &one_hot_targets).unwrap();
    println!("  Logits shape: [3, 4]");
    println!("  CE Loss: {:.6}", ce.data().as_slice()[0]);

    // 3. Softmax probabilities
    println!("\n--- Softmax ---");
    let probs = softmax(&logits).unwrap();
    let prob_data = probs.data();
    for i in 0..3 {
        let start = i * 4;
        let row = &prob_data.as_slice()[start..start + 4];
        let sum: f64 = row.iter().sum();
        println!("  Sample {}: [{:.4}, {:.4}, {:.4}, {:.4}] (sum={:.4})",
            i, row[0], row[1], row[2], row[3], sum);
    }

    // 4. Backpropagation through loss
    println!("\n--- Gradient through MSE ---");
    let x = Variable::new(
        Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap(), true,
    );
    let y = Variable::new(
        Tensor::from_vec(vec![1.5, 2.5, 3.5], vec![3, 1]).unwrap(), false,
    );
    let l1 = Linear::new(1, 1, true, &mut rng);
    let pred = l1.forward(&x).unwrap();
    let loss = mse_loss(&pred, &y).unwrap();
    loss.backward();

    println!("  Loss: {:.6}", loss.data().as_slice()[0]);
    println!("  Gradients computed successfully");
}
