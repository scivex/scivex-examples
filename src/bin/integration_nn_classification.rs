use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::nn::optim::Adam;
use scivex::ml::metrics::accuracy;

fn main() {
    println!("=== Integration: Neural Network Classification ===\n");

    let mut rng = Rng::new(42);

    // Generate 2D classification data: two half-moons
    let n_per_class = 100;
    let n = n_per_class * 2;

    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_data = Vec::with_capacity(n);

    for i in 0..n_per_class {
        let angle = std::f64::consts::PI * i as f64 / n_per_class as f64;
        // Class 0: upper half moon
        x_data.push(angle.cos() + (rng.next_f64() - 0.5) * 0.3);
        x_data.push(angle.sin() + (rng.next_f64() - 0.5) * 0.3);
        y_data.push(0.0);

        // Class 1: lower half moon, shifted
        x_data.push(1.0 - angle.cos() + (rng.next_f64() - 0.5) * 0.3);
        x_data.push(-angle.sin() + 0.5 + (rng.next_f64() - 0.5) * 0.3);
        y_data.push(1.0);
    }

    let x = Variable::new(
        Tensor::from_vec(x_data, vec![n, 2]).unwrap(), false,
    );
    let y_target = Variable::new(
        Tensor::from_vec(y_data.clone(), vec![n, 1]).unwrap(), false,
    );

    // Build network: 2 -> 32 -> 16 -> 1
    let l1 = Linear::new(2, 32, true, &mut rng);
    let l2 = Linear::new(32, 16, true, &mut rng);
    let l3 = Linear::new(16, 1, true, &mut rng);

    let mut params = l1.parameters();
    params.extend(l2.parameters());
    params.extend(l3.parameters());

    let mut optimizer = Adam::new(params, 0.01);

    // Training
    println!("Training 2->32->16->1 network on half-moon data...\n");
    for epoch in 0..300 {
        let h1 = relu(&l1.forward(&x).unwrap());
        let h2 = relu(&l2.forward(&h1).unwrap());
        let out = sigmoid(&l3.forward(&h2).unwrap());
        let loss = mse_loss(&out, &y_target).unwrap();

        loss.backward();
        optimizer.step();
        optimizer.zero_grad();

        if epoch % 100 == 0 || epoch == 299 {
            // Compute accuracy
            let preds: Vec<f64> = out.data().as_slice().iter()
                .map(|&v| if v > 0.5 { 1.0 } else { 0.0 })
                .collect();
            let acc = accuracy(&y_data, &preds).unwrap();
            println!("Epoch {:3}: loss = {:.6}, accuracy = {:.4}", epoch, loss.data().as_slice()[0], acc);
        }
    }

    // Final evaluation
    let h1 = relu(&l1.forward(&x).unwrap());
    let h2 = relu(&l2.forward(&h1).unwrap());
    let out = sigmoid(&l3.forward(&h2).unwrap());
    let final_preds: Vec<f64> = out.data().as_slice().iter()
        .map(|&v| if v > 0.5 { 1.0 } else { 0.0 })
        .collect();
    let final_acc = accuracy(&y_data, &final_preds).unwrap();
    println!("\nFinal accuracy: {:.4}", final_acc);
}
