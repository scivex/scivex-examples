use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Embedding Layer ===\n");

    let mut rng = Rng::new(42);

    // Create an embedding layer: 10 words, 8-dim embeddings
    let num_embeddings = 10;
    let embedding_dim = 8;
    let emb = Embedding::new(num_embeddings, embedding_dim, &mut rng);

    println!("Embedding: {} words × {} dims", emb.num_embeddings(), emb.dim());

    // Look up embeddings for word indices
    // Input: one-hot or index tensor
    // For a batch of 3 word indices [2, 5, 7], create one-hot
    let indices = vec![2_usize, 5, 7];
    println!("\nWord indices: {:?}", indices);

    for &idx in &indices {
        // Create one-hot vector
        let mut one_hot = vec![0.0_f64; num_embeddings];
        one_hot[idx] = 1.0;
        let input = Variable::new(
            Tensor::from_vec(one_hot, vec![1, num_embeddings]).unwrap(),
            false,
        );
        let output = emb.forward(&input).unwrap();
        let data = output.data();
        let slice = data.as_slice();
        let first4: Vec<String> = slice.iter().take(4).map(|v| format!("{:.3}", v)).collect();
        println!("  Word {}: [{}...]", idx, first4.join(", "));
    }

    // Show that the weight matrix contains all embeddings
    let weight = emb.weight();
    let w_shape = weight.data().shape().to_vec();
    println!("\nWeight matrix shape: {:?}", w_shape);
}
