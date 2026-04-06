use scivex::rl::env::{CartPole, Environment};
use scivex::rl::algorithms::{DqnAgent, DqnConfig};

fn main() {
    println!("=== DQN Agent on CartPole ===\n");

    let mut env = CartPole::new();

    let config = DqnConfig::new()
        .with_learning_rate(0.001)
        .with_gamma(0.99)
        .with_epsilon(1.0)
        .with_epsilon_decay(0.995)
        .with_min_epsilon(0.01)
        .with_batch_size(32)
        .with_buffer_capacity(10000)
        .with_seed(42);

    let obs_dim = env.observation_shape()[0];
    let n_actions = env.action_count();
    let mut agent = DqnAgent::new(obs_dim, n_actions, config).unwrap();

    println!("Training DQN on CartPole ({} obs, {} actions)...\n", obs_dim, n_actions);

    let logger = agent.train(&mut env, 100).unwrap();

    let rewards = &logger.episode_rewards;
    let first_10_avg: f64 = rewards[..10].iter().sum::<f64>() / 10.0;
    let last_10_avg: f64 = rewards[rewards.len()-10..].iter().sum::<f64>() / 10.0;

    println!("Results over {} episodes:", logger.total_episodes());
    println!("  First 10 avg reward: {:.1}", first_10_avg);
    println!("  Last  10 avg reward: {:.1}", last_10_avg);
    println!("  Improvement: {:.1}x", last_10_avg / first_10_avg.max(1.0));
}
