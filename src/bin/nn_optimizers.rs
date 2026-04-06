use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Optimizer Comparison ===\n");

    let mut rng = Rng::new(42);

    // Simple regression: y = 3x + 2
    let n = 50;
    let x_data: Vec<f64> = (0..n).map(|_| rng.next_f64() * 10.0).collect();
    let y_data: Vec<f64> = x_data.iter().map(|&x| 3.0 * x + 2.0 + (rng.next_f64() - 0.5)).collect();

    let x = Tensor::from_vec(x_data, vec![n, 1]).unwrap();
    let y = Tensor::from_vec(y_data, vec![n, 1]).unwrap();

    // SGD
    println!("--- SGD (lr=0.0001) ---");
    {
        let layer = Linear::new(1, 1, true, &mut rng);
        let params = layer.parameters();
        let mut sgd = SGD::new(params, 0.0001);
        let x_var = Variable::new(x.clone(), false);
        let y_var = Variable::new(y.clone(), false);

        for epoch in 0..50 {
            sgd.zero_grad();
            let pred = layer.forward(&x_var).unwrap();
            let loss = mse_loss(&pred, &y_var).unwrap();
            loss.backward();
            sgd.step();

            if epoch % 10 == 0 || epoch == 49 {
                println!("  Epoch {:2}: loss = {:.4}", epoch, loss.data().as_slice()[0]);
            }
        }
    }

    // Adam
    println!("\n--- Adam (lr=0.01) ---");
    {
        let layer = Linear::new(1, 1, true, &mut rng);
        let params = layer.parameters();
        let mut adam = Adam::new(params, 0.01);
        let x_var = Variable::new(x.clone(), false);
        let y_var = Variable::new(y.clone(), false);

        for epoch in 0..50 {
            adam.zero_grad();
            let pred = layer.forward(&x_var).unwrap();
            let loss = mse_loss(&pred, &y_var).unwrap();
            loss.backward();
            adam.step();

            if epoch % 10 == 0 || epoch == 49 {
                println!("  Epoch {:2}: loss = {:.4}", epoch, loss.data().as_slice()[0]);
            }
        }
    }

    // RMSprop
    println!("\n--- RMSprop (lr=0.01) ---");
    {
        let layer = Linear::new(1, 1, true, &mut rng);
        let params = layer.parameters();
        let mut rmsprop = RMSprop::new(params, 0.01);
        let x_var = Variable::new(x.clone(), false);
        let y_var = Variable::new(y.clone(), false);

        for epoch in 0..50 {
            rmsprop.zero_grad();
            let pred = layer.forward(&x_var).unwrap();
            let loss = mse_loss(&pred, &y_var).unwrap();
            loss.backward();
            rmsprop.step();

            if epoch % 10 == 0 || epoch == 49 {
                println!("  Epoch {:2}: loss = {:.4}", epoch, loss.data().as_slice()[0]);
            }
        }
    }
}
