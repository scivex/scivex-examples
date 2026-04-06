use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Recurrent Neural Networks ===\n");

    let mut rng = Rng::new(42);

    // 1. SimpleRNN
    println!("--- SimpleRNN ---");
    let input_size = 4;
    let hidden_size = 8;
    let seq_len = 3;
    let batch_size = 2;

    let rnn = SimpleRNN::new(input_size, hidden_size, seq_len, &mut rng);

    // Input: [batch, seq_len * input_size]
    let input_data: Vec<f64> = (0..(batch_size * seq_len * input_size))
        .map(|_| rng.next_f64() - 0.5)
        .collect();
    let input = Variable::new(
        Tensor::from_vec(input_data, vec![batch_size, seq_len * input_size]).unwrap(),
        true,
    );

    let output = rnn.forward(&input).unwrap();
    let out_shape = output.data().shape().to_vec();
    println!("  Input shape:  [{}, {}]", batch_size, seq_len * input_size);
    println!("  Output shape: {:?}", out_shape);
    println!("  Expected:     [{}, {}]", batch_size, seq_len * hidden_size);

    // 2. LSTM
    println!("\n--- LSTM ---");
    let lstm = LSTM::new(input_size, hidden_size, seq_len, &mut rng);
    let output_lstm = lstm.forward(&input).unwrap();
    let lstm_shape = output_lstm.data().shape().to_vec();
    println!("  Input shape:  [{}, {}]", batch_size, seq_len * input_size);
    println!("  Output shape: {:?}", lstm_shape);

    // 3. GRU
    println!("\n--- GRU ---");
    let gru = GRU::new(input_size, hidden_size, seq_len, &mut rng);
    let output_gru = gru.forward(&input).unwrap();
    let gru_shape = output_gru.data().shape().to_vec();
    println!("  Input shape:  [{}, {}]", batch_size, seq_len * input_size);
    println!("  Output shape: {:?}", gru_shape);

    // 4. Backpropagation through RNN
    println!("\n--- Backprop through LSTM ---");
    let target_data: Vec<f64> = (0..(batch_size * seq_len * hidden_size))
        .map(|_| rng.next_f64())
        .collect();
    let target = Variable::new(
        Tensor::from_vec(target_data, vec![batch_size, seq_len * hidden_size]).unwrap(),
        false,
    );
    let loss = mse_loss(&output_lstm, &target).unwrap();
    loss.backward();
    println!("  Loss: {:.6}", loss.data().as_slice()[0]);
    println!("  Backward pass completed successfully");
}
