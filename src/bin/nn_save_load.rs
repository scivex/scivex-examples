use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::nn::persist::{save_weights, load_weights};

fn main() {
    println!("=== Model Weight Persistence ===\n");

    let mut rng = Rng::new(42);

    // Create a small model
    let layer1 = Linear::new(4, 8, true, &mut rng);
    let layer2 = Linear::new(8, 2, true, &mut rng);

    let params1 = layer1.parameters();
    let params2 = layer2.parameters();
    let all_params: Vec<Variable<f64>> = params1.into_iter().chain(params2).collect();

    println!("Model: 4→8→2");
    println!("Parameters: {} tensors", all_params.len());
    for (i, p) in all_params.iter().enumerate() {
        println!("  Param {}: shape {:?}", i, p.data().shape());
    }

    // Save weights
    let path = "/tmp/scivex_model_weights.svnn";
    save_weights(path, &all_params).unwrap();
    println!("\nSaved to {}", path);

    // Load weights
    let loaded: Vec<Tensor<f64>> = load_weights(path).unwrap();
    println!("Loaded {} tensors", loaded.len());

    // Verify they match
    println!("\n--- Verification ---");
    let mut all_match = true;
    for (i, (original, loaded_t)) in all_params.iter().zip(loaded.iter()).enumerate() {
        let orig_data = original.data();
        let orig_slice = orig_data.as_slice();
        let loaded_slice = loaded_t.as_slice();
        let matches = orig_slice.len() == loaded_slice.len()
            && orig_slice.iter().zip(loaded_slice.iter())
                .all(|(a, b)| (a - b).abs() < 1e-15);
        println!("  Param {}: {}", i, if matches { "OK" } else { "MISMATCH" });
        if !matches { all_match = false; }
    }
    println!("\nAll weights match: {}", all_match);
}
