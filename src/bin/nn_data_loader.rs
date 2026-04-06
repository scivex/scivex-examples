use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::nn::data::{TensorDataset, DataLoader, Dataset};

fn main() {
    println!("=== DataLoader & TensorDataset ===\n");

    let mut rng = Rng::new(42);

    // Create synthetic dataset: 100 samples, 4 features, 1 target
    let n = 100;
    let x_data: Vec<f64> = (0..n * 4).map(|_| rng.next_f64()).collect();
    let y_data: Vec<f64> = (0..n).map(|i| {
        let offset = i * 4;
        2.0 * x_data[offset] + 3.0 * x_data[offset + 1] - x_data[offset + 2]
            + (rng.next_f64() - 0.5) * 0.1
    }).collect();

    let x = Tensor::from_vec(x_data, vec![n, 4]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n, 1]).unwrap();

    let dataset = TensorDataset::new(x, y).unwrap();
    println!("Dataset size: {}", dataset.len());

    // Create DataLoader with batching (DataLoader implements Iterator directly)
    let batch_size = 16;
    let mut loader = DataLoader::new(&dataset, batch_size, false, None);

    println!("Batch size: {}", batch_size);

    // Iterate through one epoch
    println!("\n--- Iterating through batches ---");
    let mut batch_count = 0;
    while let Some(Ok((batch_x, batch_y))) = loader.next() {
        if batch_count < 3 {
            println!("  Batch {}: x={:?}, y={:?}", batch_count,
                batch_x.shape().to_vec(), batch_y.shape().to_vec());
        }
        batch_count += 1;
    }
    println!("  ... total batches: {}", batch_count);

    // Shuffled loader
    println!("\n--- Shuffled DataLoader ---");
    let mut shuffle_rng = Rng::new(123);
    let mut shuffled_loader = DataLoader::new(&dataset, batch_size, true, Some(&mut shuffle_rng));
    let mut shuffled_count = 0;
    while let Some(Ok(_)) = shuffled_loader.next() {
        shuffled_count += 1;
    }
    println!("  Shuffled batches: {}", shuffled_count);
}
