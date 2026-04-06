use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::nn::layer::{Conv2d, BatchNorm1d, Dropout};

fn main() {
    println!("=== Convolutional Neural Network Layers ===\n");

    let mut rng = Rng::new(42);

    // 1. Conv2d layer: 1 input channel -> 4 output channels, 3x3 kernel
    println!("--- Conv2d Layer ---");
    let conv = Conv2d::new(1, 4, (3, 3), true, &mut rng);

    // Create a small "image": batch=2, channels=1, height=8, width=8
    let input_data: Vec<f64> = (0..2 * 1 * 8 * 8).map(|i| (i as f64 * 0.01).sin()).collect();
    let input = Variable::new(
        Tensor::from_vec(input_data, vec![2, 1, 8, 8]).unwrap(), false,
    );

    let output = conv.forward(&input).unwrap();
    let out_shape = output.data().shape().to_vec();
    println!("  Input:  {:?}", [2, 1, 8, 8]);
    println!("  Output: {:?}", out_shape);
    println!("  Params: {} (weight) + {} (bias)",
        4 * 1 * 3 * 3, 4);

    // 2. BatchNorm1d
    println!("\n--- BatchNorm1d ---");
    let bn = BatchNorm1d::new(16);

    let bn_input = Variable::new(
        Tensor::from_vec(
            (0..32 * 16).map(|i| (i as f64 * 0.1).sin() * 5.0).collect(),
            vec![32, 16],
        ).unwrap(),
        false,
    );

    let bn_output = bn.forward(&bn_input).unwrap();
    let bn_data = bn_output.data();

    // Check that output is approximately normalized
    let first_col: Vec<f64> = (0..32).map(|i| bn_data.as_slice()[i * 16]).collect();
    let col_mean: f64 = first_col.iter().sum::<f64>() / 32.0;
    let col_var: f64 = first_col.iter().map(|v| (v - col_mean).powi(2)).sum::<f64>() / 31.0;
    println!("  Input shape:  [32, 16]");
    println!("  Output shape: {:?}", bn_output.data().shape());
    println!("  Feature 0 mean: {:.4} (≈0.0)", col_mean);
    println!("  Feature 0 var:  {:.4} (≈1.0)", col_var);

    // 3. Dropout
    println!("\n--- Dropout (p=0.5) ---");
    let dropout = Dropout::new(0.5, Rng::new(42));

    let drop_input = Variable::new(
        Tensor::from_vec(vec![1.0; 100], vec![10, 10]).unwrap(),
        false,
    );

    let drop_output = dropout.forward(&drop_input).unwrap();
    let zeros = drop_output.data().as_slice().iter().filter(|&&v| v == 0.0).count();
    let nonzeros = 100 - zeros;
    println!("  Input: 10x10 of ones");
    println!("  Dropped: {} / 100 elements ({:.0}%)", zeros, zeros as f64);
    println!("  Active:  {} / 100 elements", nonzeros);

    // 4. Full CNN forward pass
    println!("\n--- Full CNN: Conv2d -> ReLU -> Linear ---");
    let conv1 = Conv2d::new(1, 8, (3, 3), true, &mut rng);
    // After conv on 8x8 with 3x3 kernel: 6x6 output, 8 channels -> flatten to 8*6*6=288
    let fc = Linear::new(288, 10, true, &mut rng);

    let img = Variable::new(
        Tensor::from_vec(
            (0..1 * 1 * 8 * 8).map(|_| rng.next_f64()).collect(),
            vec![1, 1, 8, 8],
        ).unwrap(),
        false,
    );

    let h = relu(&conv1.forward(&img).unwrap());
    // Flatten: [1, 8, 6, 6] -> [1, 288]
    let flat_data = h.data().as_slice().to_vec();
    let flat = Variable::new(
        Tensor::from_vec(flat_data, vec![1, 288]).unwrap(), false,
    );
    let logits = fc.forward(&flat).unwrap();

    println!("  Input:  [1, 1, 8, 8]");
    println!("  Conv:   [1, 8, 6, 6]");
    println!("  Flat:   [1, 288]");
    println!("  Output: {:?}", logits.data().shape());
    println!("  Logits: {:?}", &logits.data().as_slice()[..5].iter()
        .map(|v| format!("{:.4}", v)).collect::<Vec<_>>());
}
