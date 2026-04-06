use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Multi-Head Attention ===\n");

    let mut rng = Rng::new(42);

    let d_model = 16;
    let num_heads = 4;
    let seq_len = 5;
    let batch_size = 2;

    // 1. Multi-Head Attention
    println!("--- Multi-Head Self-Attention ---");
    let mha = MultiHeadAttention::new(d_model, num_heads, seq_len, &mut rng);

    // Input: [batch, seq_len * d_model]
    let input_data: Vec<f64> = (0..(batch_size * seq_len * d_model))
        .map(|_| rng.next_f64() - 0.5)
        .collect();
    let input = Variable::new(
        Tensor::from_vec(input_data, vec![batch_size, seq_len * d_model]).unwrap(),
        true,
    );

    let output = mha.forward(&input).unwrap();
    let out_shape = output.data().shape().to_vec();
    println!("  d_model={}, num_heads={}, seq_len={}", d_model, num_heads, seq_len);
    println!("  Input shape:  [{}, {}]", batch_size, seq_len * d_model);
    println!("  Output shape: {:?}", out_shape);

    // 2. Transformer Encoder Layer
    println!("\n--- Transformer Encoder Layer ---");
    let ffn_dim = 32;
    let encoder = TransformerEncoderLayer::new(d_model, num_heads, ffn_dim, seq_len, &mut rng);
    let enc_output = encoder.forward(&input).unwrap();
    println!("  FFN dim: {}", ffn_dim);
    println!("  Output shape: {:?}", enc_output.data().shape().to_vec());

    // 3. Backprop through attention
    println!("\n--- Backpropagation ---");
    let target_data: Vec<f64> = (0..(batch_size * seq_len * d_model))
        .map(|_| rng.next_f64())
        .collect();
    let target = Variable::new(
        Tensor::from_vec(target_data, vec![batch_size, seq_len * d_model]).unwrap(),
        false,
    );
    let loss = mse_loss(&enc_output, &target).unwrap();
    loss.backward();
    println!("  Loss: {:.6}", loss.data().as_slice()[0]);
    println!("  Backward pass through transformer completed");
}
