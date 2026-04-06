use scivex::prelude::*;
use scivex::ml::cluster::KMeans;

fn main() {
    println!("=== KMeans Clustering ===\n");

    // Generate 3 clusters of 2D points
    let data = Tensor::from_vec(vec![
        // Cluster 0 (around 0,0)
        0.1, 0.2,  -0.1, 0.1,  0.2, -0.1,  -0.2, 0.0,  0.0, 0.3,
        // Cluster 1 (around 5,5)
        4.9, 5.1,  5.1, 4.9,  5.2, 5.3,  4.8, 5.0,  5.0, 5.2,
        // Cluster 2 (around 10,0)
        9.8, 0.1,  10.1, -0.2,  10.0, 0.3,  9.9, 0.0,  10.2, -0.1,
    ], vec![15, 2]).unwrap();

    let mut kmeans = KMeans::new(3, 100, 1e-6, 3, 42).unwrap();
    kmeans.fit(&data).unwrap();

    let labels = kmeans.predict(&data).unwrap();
    println!("Data points: 15 (3 clusters of 5)");
    println!("Labels: {:?}", labels);
    println!("Centroids: {:?}", kmeans.centroids().unwrap());
    println!("Inertia: {:.4}", kmeans.inertia().unwrap());
}
