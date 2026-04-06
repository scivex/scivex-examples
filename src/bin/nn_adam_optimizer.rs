use scivex::prelude::*;
use scivex::core::random::Rng;
use scivex::nn::optim::Adam;

fn main() {
    println!("=== Adam Optimizer ===\n");

    let mut rng = Rng::new(42);

    // Build a network: 2 -> 16 -> 1
    let l1 = Linear::new(2, 16, true, &mut rng);
    let l2 = Linear::new(16, 1, true, &mut rng);

    // Collect parameters
    let mut params = l1.parameters();
    params.extend(l2.parameters());

    // Adam optimizer
    let mut optimizer = Adam::new(params, 0.01);

    // Training data: y = x1^2 + x2^2
    let x_data: Vec<f64> = (0..200).map(|_| rng.next_f64() * 4.0 - 2.0).collect();
    let y_data: Vec<f64> = (0..100).map(|i| {
        x_data[i * 2].powi(2) + x_data[i * 2 + 1].powi(2)
    }).collect();

    let x = Variable::new(Tensor::from_vec(x_data, vec![100, 2]).unwrap(), false);
    let y_target = Variable::new(Tensor::from_vec(y_data, vec![100, 1]).unwrap(), false);

    // Training loop
    for epoch in 0..200 {
        let h = relu(&l1.forward(&x).unwrap());
        let pred = l2.forward(&h).unwrap();
        let loss = mse_loss(&pred, &y_target).unwrap();

        loss.backward();
        optimizer.step();
        optimizer.zero_grad();

        if epoch % 50 == 0 || epoch == 199 {
            println!("Epoch {:3}: loss = {:.6}", epoch, loss.data().as_slice()[0]);
        }
    }

    // Test
    let x_test = Variable::new(
        Tensor::from_vec(vec![1.0, 1.0], vec![1, 2]).unwrap(), false
    );
    let pred = l2.forward(&relu(&l1.forward(&x_test).unwrap())).unwrap();
    println!("\nPrediction for [1, 1]: {:.4} (expected: 2.0)", pred.data().as_slice()[0]);
}
