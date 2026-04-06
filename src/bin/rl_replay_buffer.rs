use scivex::rl::replay::ReplayBuffer;
use scivex::core::random::Rng;

fn main() {
    println!("=== RL: Replay Buffer ===\n");

    let mut buffer = ReplayBuffer::new(1000);
    let mut rng = Rng::new(42);

    // Fill buffer with synthetic transitions
    println!("Filling buffer with 500 transitions...");
    for i in 0..500 {
        let state = vec![i as f64 * 0.1, (i as f64 * 0.2).sin()];
        let action = (i % 4) as usize;
        let reward = if i % 10 == 0 { 1.0 } else { 0.0 };
        let next_state = vec![(i + 1) as f64 * 0.1, ((i + 1) as f64 * 0.2).sin()];
        let done = i % 50 == 49;

        buffer.push(state, action, reward, next_state, done);
    }

    println!("  Buffer size: {}", buffer.len());

    // Sample a batch
    let batch = buffer.sample(32, &mut rng).unwrap();
    println!("\n--- Sampled Batch (size=32) ---");
    println!("  States:      {} entries, dim={}", batch.states.len(), batch.states[0].len());
    println!("  Actions:     {:?}...", &batch.actions[..5]);
    println!("  Rewards:     {:?}...", &batch.rewards[..5]);
    println!("  Next states: {} entries", batch.next_states.len());
    println!("  Dones:       {:?}...", &batch.dones[..5]);

    // Fill to capacity
    println!("\n--- Fill to capacity ---");
    for i in 500..1200 {
        let state = vec![i as f64 * 0.1, 0.0];
        let next_state = vec![(i + 1) as f64 * 0.1, 0.0];
        buffer.push(state, 0, -1.0, next_state, false);
    }
    println!("  After 1200 pushes, buffer size: {} (capacity: 1000)", buffer.len());
}
