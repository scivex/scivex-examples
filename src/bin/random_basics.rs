//! Random number generation and random tensor creation.
//!
//! Run with: `cargo run --bin random_basics`

use scivex::core::random::{
    Rng, bernoulli, choice, normal, randint, shuffle, standard_normal, uniform, uniform_range,
};
use scivex::core::tensor::Tensor;

fn main() {
    let mut rng = Rng::new(42);

    println!("=== Random Number Generation ===\n");

    // Raw RNG output
    println!("5 random u64 values:");
    for _ in 0..5 {
        print!("  {}", rng.next_u64());
    }
    println!("\n");

    println!("5 random f64 in [0, 1):");
    for _ in 0..5 {
        print!("  {:.6}", rng.next_f64());
    }
    println!("\n");

    // Uniform tensor
    let u = uniform::<f64>(&mut rng, vec![2, 4]);
    println!("uniform(2, 4):\n{u}\n");

    // Uniform range
    let ur = uniform_range::<f64>(&mut rng, vec![2, 3], -1.0, 1.0).unwrap();
    println!("uniform_range(2, 3, -1, 1):\n{ur}\n");

    // Standard normal
    let sn = standard_normal::<f64>(&mut rng, vec![2, 5]);
    println!("standard_normal(2, 5):\n{sn}\n");

    // Custom normal
    let n = normal::<f64>(&mut rng, vec![2, 3], 100.0, 15.0);
    println!("normal(2, 3, mean=100, std=15):\n{n}\n");

    // Random integers
    let ri = randint::<i32>(&mut rng, vec![3, 4], 0, 10).unwrap();
    println!("randint(3, 4, 0..10):\n{ri}\n");

    // Bernoulli
    let b = bernoulli::<i32>(&mut rng, vec![2, 5], 0.5).unwrap();
    println!("bernoulli(2, 5, p=0.5):\n{b}\n");

    // Shuffle
    let mut t = Tensor::<i32>::arange(10);
    println!("before shuffle: {t}");
    shuffle(&mut rng, &mut t);
    println!("after shuffle:  {t}\n");

    // Choice
    let pool = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0, 50.0], vec![5]).unwrap();
    let sample = choice(&mut rng, &pool, 8, true).unwrap();
    println!("choice(with replacement, n=8): {sample}");

    let sample2 = choice(&mut rng, &pool, 3, false).unwrap();
    println!("choice(without replacement, n=3): {sample2}");

    // Reproducibility
    println!("\n=== Reproducibility ===\n");
    let mut r1 = Rng::new(999);
    let mut r2 = Rng::new(999);
    let a = uniform::<f64>(&mut r1, vec![5]);
    let b = uniform::<f64>(&mut r2, vec![5]);
    println!("seed 999 run 1: {a}");
    println!("seed 999 run 2: {b}");
    println!("identical: {}", a == b);
}
