use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Neural Network Layers ===\n");

    let mut rng = Rng::new(42);

    // Single linear layer: 4 -> 3
    let linear = Linear::new(4, 3, true, &mut rng);
    let input = Variable::new(
        Tensor::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0], vec![1, 4]).unwrap(),
        false,
    );
    let output = linear.forward(&input).unwrap();
    println!("Linear(4 -> 3):");
    println!("  Input shape:  {:?}", input.data().shape());
    println!("  Output shape: {:?}", output.data().shape());
    println!("  Output: {:?}\n", output.data());

    // Sequential model: 4 -> 8 -> ReLU -> 3
    let model = Sequential::new(vec![
        Box::new(Linear::new(4, 8, true, &mut rng)),
        Box::new(ReLU),
        Box::new(Linear::new(8, 3, true, &mut rng)),
    ]);

    let out = model.forward(&input).unwrap();
    println!("Sequential(4 -> 8 -> ReLU -> 3):");
    println!("  Output shape: {:?}", out.data().shape());
    println!("  Output: {:?}", out.data());

    // Parameter count
    let params = model.parameters();
    let total: usize = params.iter().map(|p| p.data().as_slice().len()).sum();
    println!("\n  Total parameters: {}", total);
}
