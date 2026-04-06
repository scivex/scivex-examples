use scivex::nn::optim::scheduler::{StepLR, CosineAnnealingLR, LrScheduler};

fn main() {
    println!("=== Learning Rate Schedulers ===\n");

    // 1. StepLR: decay by gamma every step_size epochs
    println!("--- StepLR (base=0.1, step=10, gamma=0.5) ---");
    let step_lr = StepLR::new(0.1, 10, 0.5);
    for epoch in [0, 5, 10, 15, 20, 30, 50] {
        println!("  Epoch {:2}: lr = {:.6}", epoch, step_lr.get_lr(epoch));
    }

    // 2. CosineAnnealingLR
    println!("\n--- CosineAnnealingLR (base=0.1, T_max=50, eta_min=0.001) ---");
    let cosine_lr = CosineAnnealingLR::new(0.1, 50, 0.001);
    for epoch in [0, 10, 20, 25, 30, 40, 50] {
        println!("  Epoch {:2}: lr = {:.6}", epoch, cosine_lr.get_lr(epoch));
    }

    // 3. Compare schedules over training
    println!("\n--- Comparison over 100 epochs ---");
    let step = StepLR::new(0.01, 30, 0.1);
    let cosine = CosineAnnealingLR::new(0.01, 100, 1e-5);

    println!("  {:>5} | {:>10} | {:>10}", "Epoch", "StepLR", "Cosine");
    println!("  {:-<5}-+-{:-<10}-+-{:-<10}", "", "", "");
    for epoch in (0..=100).step_by(10) {
        println!("  {:5} | {:10.6} | {:10.6}", epoch, step.get_lr(epoch), cosine.get_lr(epoch));
    }
}
