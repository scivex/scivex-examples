use scivex::prelude::*;
use scivex::ml::decomposition::PCA;

fn main() {
    println!("=== PCA Dimensionality Reduction ===\n");

    // 3D data with a strong correlation pattern
    let x = Tensor::from_vec(vec![
        1.0, 2.0, 3.0,
        2.0, 4.0, 5.5,
        3.0, 6.0, 8.0,
        4.0, 8.0, 11.0,
        5.0, 10.0, 14.0,
        6.0, 12.0, 16.5,
        7.0, 14.0, 19.0,
        8.0, 16.0, 22.0,
    ], vec![8, 3]).unwrap();

    println!("Original data: {} samples x {} features", 8, 3);

    // Reduce to 2 components
    let mut pca = PCA::new(2).unwrap();
    pca.fit(&x).unwrap();
    let x_reduced = pca.transform(&x).unwrap();
    println!("Reduced data:  {} samples x {} components\n", 8, 2);

    // Explained variance
    if let Some(ratios) = pca.explained_variance_ratio() {
        println!("Explained variance ratios:");
        for (i, r) in ratios.iter().enumerate() {
            println!("  PC{}: {:.4} ({:.1}%)", i + 1, r, r * 100.0);
        }
        let total: f64 = ratios.iter().sum();
        println!("  Total: {:.4} ({:.1}%)", total, total * 100.0);
    }

    // Reconstruct
    let x_reconstructed = pca.inverse_transform(&x_reduced).unwrap();
    println!("\nOriginal row 0:      {:?}", &x.as_slice()[..3]);
    println!("Reconstructed row 0: {:?}", &x_reconstructed.as_slice()[..3]);
}
