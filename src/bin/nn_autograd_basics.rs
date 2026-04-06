use scivex::prelude::*;

fn main() {
    println!("=== Autograd Basics ===\n");

    // Create variables with requires_grad = true
    let x = Variable::new(Tensor::from_vec(vec![2.0_f64, 3.0], vec![2]).unwrap(), true);
    let w = Variable::new(Tensor::from_vec(vec![0.5_f64, -0.5], vec![2]).unwrap(), true);

    // Forward: y = x * w, then sum
    let y = mul(&x, &w);
    let loss = sum(&y);

    println!("x = {:?}", x.data());
    println!("w = {:?}", w.data());
    println!("y = x * w = {:?}", y.data());
    println!("loss = sum(y) = {:.4}", loss.data().as_slice()[0]);

    // Backward
    loss.backward();
    println!("\nGradients after backward:");
    println!("  dx = {:?}", x.grad());
    println!("  dw = {:?}", w.grad());
}
