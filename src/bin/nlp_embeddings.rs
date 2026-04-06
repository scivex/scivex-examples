use scivex::nlp::similarity::{cosine_similarity, jaccard_similarity};
use scivex::nlp::text::levenshtein;
use scivex::prelude::*;

fn main() {
    println!("=== NLP: Similarity & Embeddings ===\n");

    // Edit distance
    println!("Edit Distance (Levenshtein):");
    let pairs = [("kitten", "sitting"), ("rust", "trust"), ("hello", "hello")];
    for (a, b) in &pairs {
        println!("  '{}' -> '{}': {}", a, b, levenshtein(a, b));
    }

    // Jaccard similarity
    println!("\nJaccard Similarity:");
    let a = vec!["the", "quick", "brown", "fox"];
    let b = vec!["the", "lazy", "brown", "dog"];
    let j = jaccard_similarity(&a, &b);
    println!("  {:?}", a);
    println!("  {:?}", b);
    println!("  Jaccard = {:.4}", j);

    // Cosine similarity with vectors
    println!("\nCosine Similarity:");
    let v1 = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    let v2 = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    let v3 = Tensor::from_vec(vec![-1.0, -2.0, -3.0], vec![3]).unwrap();
    let v4 = Tensor::from_vec(vec![3.0, 2.0, 1.0], vec![3]).unwrap();

    println!("  same direction:     {:.4}", cosine_similarity(&v1, &v2).unwrap());
    println!("  opposite direction: {:.4}", cosine_similarity(&v1, &v3).unwrap());
    println!("  different:          {:.4}", cosine_similarity(&v1, &v4).unwrap());
}
