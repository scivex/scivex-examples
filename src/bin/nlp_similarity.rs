use scivex::prelude::*;
use scivex::nlp::similarity::{cosine_similarity, jaccard_similarity, edit_distance_normalized};

fn main() {
    println!("=== Text Similarity Measures ===\n");

    // 1. Cosine similarity on vectors (requires Tensor)
    println!("--- Cosine Similarity ---");
    let v1 = Tensor::<f64>::from_vec(vec![1.0, 2.0, 3.0, 0.0], vec![4]).unwrap();
    let v2 = Tensor::<f64>::from_vec(vec![1.0, 2.0, 3.0, 0.0], vec![4]).unwrap();
    let v3 = Tensor::<f64>::from_vec(vec![0.0, 0.0, 0.0, 1.0], vec![4]).unwrap();
    let v4 = Tensor::<f64>::from_vec(vec![1.0, 1.0, 2.0, 0.5], vec![4]).unwrap();

    println!("  v1 = {:?}", v1.as_slice());
    println!("  v2 = {:?}", v2.as_slice());
    println!("  v3 = {:?}", v3.as_slice());
    println!("  v4 = {:?}", v4.as_slice());
    println!("  cos(v1, v2) = {:.4} (identical)", cosine_similarity(&v1, &v2).unwrap());
    println!("  cos(v1, v3) = {:.4} (orthogonal)", cosine_similarity(&v1, &v3).unwrap());
    println!("  cos(v1, v4) = {:.4} (similar)", cosine_similarity(&v1, &v4).unwrap());

    // 2. Jaccard similarity on token sets
    println!("\n--- Jaccard Similarity ---");
    let s1: Vec<&str> = vec!["the", "cat", "sat", "on", "the", "mat"];
    let s2: Vec<&str> = vec!["the", "dog", "sat", "on", "the", "rug"];
    let s3: Vec<&str> = vec!["cats", "and", "dogs", "are", "pets"];

    println!("  s1 = {:?}", s1);
    println!("  s2 = {:?}", s2);
    println!("  s3 = {:?}", s3);
    println!("  jaccard(s1, s2) = {:.4}", jaccard_similarity(&s1, &s2));
    println!("  jaccard(s1, s3) = {:.4}", jaccard_similarity(&s1, &s3));
    println!("  jaccard(s2, s3) = {:.4}", jaccard_similarity(&s2, &s3));

    // 3. Edit distance (normalized)
    println!("\n--- Normalized Edit Distance ---");
    let pairs = vec![
        ("kitten", "sitting"),
        ("hello", "hello"),
        ("rust", "rest"),
        ("algorithm", "altruistic"),
    ];
    for (a, b) in &pairs {
        println!("  d(\"{}\", \"{}\") = {:.4}", a, b, edit_distance_normalized(a, b));
    }
}
