use scivex::prelude::*;
use scivex_io::npy::{write_npy_path, read_npy_path};

fn main() {
    println!("=== NumPy .npy I/O ===\n");

    // Create a tensor
    let data: Vec<f64> = (0..12).map(|i| i as f64 * 1.5).collect();
    let tensor = Tensor::from_vec(data, vec![3, 4]).unwrap();

    println!("Original tensor (3x4):");
    for row in 0..3 {
        let start = row * 4;
        println!("  {:?}", &tensor.as_slice()[start..start + 4]);
    }

    // Write to .npy
    let path = "/tmp/scivex_example.npy";
    write_npy_path(path, &tensor).unwrap();
    println!("\nWritten to: {}", path);

    // Read back
    let loaded = read_npy_path(path).unwrap();
    println!("Read back shape: {:?}", loaded.shape());
    println!("Data matches: {}", tensor.as_slice() == loaded.as_slice());

    for row in 0..3 {
        let start = row * 4;
        println!("  {:?}", &loaded.as_slice()[start..start + 4]);
    }

    // Clean up
    std::fs::remove_file(path).ok();
    println!("\nCleaned up temp file.");
}
