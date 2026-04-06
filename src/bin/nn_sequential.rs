use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Sequential Model ===\n");

    let mut rng = Rng::new(42);

    // Build a sequential model: 4 → 32 → 16 → 1
    let layers: Vec<Box<dyn Layer<f64>>> = vec![
        Box::new(Linear::new(4, 32, true, &mut rng)),
        Box::new(ReLU),
        Box::new(Linear::new(32, 16, true, &mut rng)),
        Box::new(ReLU),
        Box::new(Linear::new(16, 1, true, &mut rng)),
    ];
    let model = Sequential::new(layers);

    // Forward pass
    let batch_size = 8;
    let input_data: Vec<f64> = (0..batch_size * 4).map(|_| rng.next_f64()).collect();
    let input = Variable::new(
        Tensor::from_vec(input_data, vec![batch_size, 4]).unwrap(),
        true,
    );

    let output = model.forward(&input).unwrap();
    println!("Input shape:  {:?}", input.data().shape());
    println!("Output shape: {:?}", output.data().shape());

    // Print first few predictions
    let preds = output.data();
    println!("\nPredictions:");
    for i in 0..batch_size {
        println!("  Sample {}: {:.6}", i, preds.as_slice()[i]);
    }

    // Backprop
    let target_data: Vec<f64> = (0..batch_size).map(|_| rng.next_f64() * 10.0).collect();
    let target = Variable::new(
        Tensor::from_vec(target_data, vec![batch_size, 1]).unwrap(),
        false,
    );
    let loss = mse_loss(&output, &target).unwrap();
    loss.backward();

    println!("\nLoss: {:.6}", loss.data().as_slice()[0]);
    println!("Backward pass through Sequential completed");

    // Parameter count
    let params = model.parameters();
    let total: usize = params.iter().map(|p| p.data().as_slice().len()).sum();
    println!("Total parameters: {}", total);
}
