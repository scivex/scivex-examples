use scivex::rl::env::{MountainCar, Environment};
use scivex::core::random::Rng;

fn main() {
    println!("=== Reinforcement Learning: MountainCar ===\n");

    let mut env = MountainCar::new();
    let mut rng = Rng::new(42);

    let num_episodes = 10;
    let max_steps = 200;

    println!("Observation: [position, velocity]");
    println!("Actions: 0=push left, 1=no push, 2=push right\n");

    for ep in 0..num_episodes {
        let _state = env.reset();
        let mut steps = 0;
        let mut total_reward = 0.0;

        loop {
            // Random policy: pick action 0, 1, or 2
            let action: usize = (rng.next_f64() * 3.0) as usize;
            let result = env.step(&action);

            total_reward += result.reward;
            steps += 1;

            if result.done || steps >= max_steps {
                break;
            }
        }

        println!("Episode {:2}: steps = {:3}, reward = {:.1}", ep, steps, total_reward);
    }

    println!("\n(Random policy — MountainCar is hard to solve randomly!)");
}
