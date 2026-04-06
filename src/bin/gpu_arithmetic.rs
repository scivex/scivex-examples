use scivex::gpu::{GpuDevice, GpuTensor, ops};

fn main() {
    println!("=== GPU Arithmetic ===\n");

    let dev = match GpuDevice::new() {
        Ok(d) => d,
        Err(e) => {
            println!("No GPU available: {e}");
            return;
        }
    };
    println!("GPU: {}", dev.info().name);

    let a = GpuTensor::from_slice(&dev, &[1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let b = GpuTensor::from_slice(&dev, &[5.0, 6.0, 7.0, 8.0], vec![2, 2]).unwrap();

    // Element-wise operations
    let sum = ops::add(&a, &b).unwrap();
    println!("a + b = {:?}", sum.to_tensor().unwrap().as_slice());

    let diff = ops::sub(&a, &b).unwrap();
    println!("a - b = {:?}", diff.to_tensor().unwrap().as_slice());

    let prod = ops::mul(&a, &b).unwrap();
    println!("a * b = {:?}", prod.to_tensor().unwrap().as_slice());

    let quot = ops::div(&a, &b).unwrap();
    println!("a / b = {:?}", quot.to_tensor().unwrap().as_slice());

    // Scalar operations
    println!("\nScalar operations:");
    let shifted = ops::add_scalar(&a, 10.0).unwrap();
    println!("a + 10 = {:?}", shifted.to_tensor().unwrap().as_slice());

    let scaled = ops::mul_scalar(&a, 3.0).unwrap();
    println!("a * 3  = {:?}", scaled.to_tensor().unwrap().as_slice());

    // Unary math functions
    println!("\nUnary math:");
    let exp_a = ops::exp(&a).unwrap();
    println!("exp(a) = {:?}", exp_a.to_tensor().unwrap().as_slice());

    let log_a = ops::log(&a).unwrap();
    println!("log(a) = {:?}", log_a.to_tensor().unwrap().as_slice());

    let neg = ops::negate(&a).unwrap();
    println!("neg(a) = {:?}", neg.to_tensor().unwrap().as_slice());

    // Activations
    println!("\nActivations:");
    let x = GpuTensor::from_slice(&dev, &[-2.0, -1.0, 0.0, 1.0, 2.0], vec![5]).unwrap();
    let relu_x = ops::relu(&x).unwrap();
    println!("relu(x)    = {:?}", relu_x.to_tensor().unwrap().as_slice());

    let sig_x = ops::sigmoid(&x).unwrap();
    println!("sigmoid(x) = {:?}", sig_x.to_tensor().unwrap().as_slice());

    let tanh_x = ops::tanh_op(&x).unwrap();
    println!("tanh(x)    = {:?}", tanh_x.to_tensor().unwrap().as_slice());

    println!("\nDone!");
}
