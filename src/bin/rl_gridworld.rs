use scivex::rl::env::{GridWorld, Environment};
use scivex::core::random::Rng;

fn main() {
    println!("=== RL: GridWorld Environment ===\n");

    let mut env = GridWorld::new(5).unwrap();
    let mut rng = Rng::new(42);

    println!("Grid size: 5x5");
    println!("Observation shape: {:?}", env.observation_shape());
    println!("Action count: {} (up, down, left, right)", env.action_count());

    // Run episodes with random policy
    println!("\n--- Random Policy Episodes ---");
    for ep in 0..5 {
        let _state = env.reset();
        let mut total_reward = 0.0;
        let mut steps = 0;
        let max_steps = 100;

        loop {
            let action = (rng.next_u64() as usize) % env.action_count();
            let result = env.step(&action);
            total_reward += result.reward;
            steps += 1;

            if result.done || steps >= max_steps {
                break;
            }
        }
        println!("  Episode {}: {} steps, reward = {:.1}{}",
            ep, steps, total_reward,
            if steps >= max_steps { " (timeout)" } else { " (goal!)" });
    }
}
