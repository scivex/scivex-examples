use scivex::rl::env::{CartPole, Environment};
use scivex::core::random::Rng;

fn main() {
    println!("=== Reinforcement Learning: CartPole ===\n");

    let mut env = CartPole::new();
    let mut rng = Rng::new(42);

    let num_episodes = 10;
    let mut total_rewards = Vec::new();

    for ep in 0..num_episodes {
        let _state = env.reset();
        let mut total_reward = 0.0;
        let mut steps = 0;

        loop {
            // Random policy: pick action 0 or 1
            let action: usize = if rng.next_f64() < 0.5 { 0 } else { 1 };
            let result = env.step(&action);

            total_reward += result.reward;
            steps += 1;

            if result.done || steps >= 500 {
                break;
            }
        }

        total_rewards.push(total_reward);
        println!("Episode {:2}: steps = {:3}, reward = {:.1}", ep, steps, total_reward);
    }

    let avg: f64 = total_rewards.iter().sum::<f64>() / total_rewards.len() as f64;
    println!("\nAverage reward over {} episodes: {:.1}", num_episodes, avg);
    println!("(Random policy — expect ~20-30 avg steps)");
}
