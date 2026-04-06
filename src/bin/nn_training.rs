use scivex::prelude::*;
use scivex::core::random::Rng;

fn main() {
    println!("=== Training a Neural Network ===\n");

    let mut rng = Rng::new(42);

    // Simple regression: learn y = 2*x1 + 3*x2
    let x_data = Tensor::from_vec(vec![
        1.0_f64, 1.0,  2.0, 1.0,  1.0, 2.0,  3.0, 2.0,
        2.0, 3.0,  4.0, 1.0,  1.0, 4.0,  3.0, 3.0,
    ], vec![8, 2]).unwrap();
    let y_data = Tensor::from_vec(vec![5.0_f64, 7.0, 8.0, 12.0, 13.0, 11.0, 14.0, 15.0], vec![8, 1]).unwrap();

    // Model: 2 -> 16 -> ReLU -> 1
    let model = Sequential::new(vec![
        Box::new(Linear::new(2, 16, true, &mut rng)),
        Box::new(ReLU),
        Box::new(Linear::new(16, 1, true, &mut rng)),
    ]);

    let mut optimizer = SGD::new(model.parameters(), 0.01);

    println!("Training for 100 epochs...\n");
    for epoch in 0..100 {
        let x = Variable::new(x_data.clone(), false);
        let y_true = Variable::new(y_data.clone(), false);

        // Forward
        let y_pred = model.forward(&x).unwrap();
        let loss = mse_loss(&y_pred, &y_true).unwrap();

        // Backward
        optimizer.zero_grad();
        loss.backward();
        optimizer.step();

        if epoch % 20 == 0 || epoch == 99 {
            println!("  Epoch {:3}: loss = {:.6}", epoch, loss.data().as_slice()[0]);
        }
    }

    // Final predictions
    let x_test = Variable::new(Tensor::from_vec(vec![5.0_f64, 5.0], vec![1, 2]).unwrap(), false);
    let pred = model.forward(&x_test).unwrap();
    println!("\nPrediction for [5, 5]: {:.2} (expected: 25.0)", pred.data().as_slice()[0]);
}
