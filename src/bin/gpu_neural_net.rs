use scivex::gpu::{GpuDevice, GpuTensor, GpuAdam, ops};

fn main() {
    println!("=== GPU Neural Network Forward Pass ===\n");

    let dev = match GpuDevice::new() {
        Ok(d) => d,
        Err(e) => {
            println!("No GPU available: {e}");
            return;
        }
    };
    println!("GPU: {}\n", dev.info().name);

    // Simple 2-layer NN on a single sample: input(4) → hidden(3) → output(2)

    // Weights
    let w1 = GpuTensor::from_slice(
        &dev,
        &[
            0.5, -0.3, 0.8,
            -0.2, 0.7, 0.1,
            0.4, -0.6, 0.3,
            -0.1, 0.5, -0.4,
        ],
        vec![4, 3],
    )
    .unwrap();
    let b1 = GpuTensor::from_slice(&dev, &[0.1, -0.1, 0.05], vec![1, 3]).unwrap();

    let w2 = GpuTensor::from_slice(
        &dev,
        &[0.6, -0.5, -0.3, 0.8, 0.4, 0.2],
        vec![3, 2],
    )
    .unwrap();
    let b2 = GpuTensor::from_slice(&dev, &[0.0, 0.0], vec![1, 2]).unwrap();

    // Single input: [1, 4]
    let x = GpuTensor::from_slice(
        &dev,
        &[1.0, 0.5, -1.0, 0.3],
        vec![1, 4],
    )
    .unwrap();
    println!("Input: {:?}", x.to_tensor().unwrap().as_slice());

    // Layer 1: z1 = x @ W1 + b1
    let z1 = ops::matmul(&x, &w1).unwrap();       // [1, 3]
    let z1 = ops::add(&z1, &b1).unwrap();          // [1, 3] + [1, 3]
    let h = ops::relu(&z1).unwrap();
    println!("Hidden (relu): {:?}", h.to_tensor().unwrap().as_slice());

    // Layer 2: z2 = h @ W2 + b2
    let z2 = ops::matmul(&h, &w2).unwrap();        // [1, 2]
    let z2 = ops::add(&z2, &b2).unwrap();           // [1, 2] + [1, 2]
    let output = ops::sigmoid(&z2).unwrap();
    let out_cpu = output.to_tensor().unwrap();
    println!("Output (sigmoid): [{:.4}, {:.4}]", out_cpu.as_slice()[0], out_cpu.as_slice()[1]);

    // Multiple forward passes to show different inputs
    println!("\nBatch of single-sample forward passes:");
    let inputs = [
        [1.0f32, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ];
    for (i, inp) in inputs.iter().enumerate() {
        let xi = GpuTensor::from_slice(&dev, inp, vec![1, 4]).unwrap();
        let z = ops::matmul(&xi, &w1).unwrap();
        let z = ops::add(&z, &b1).unwrap();
        let h = ops::relu(&z).unwrap();
        let z = ops::matmul(&h, &w2).unwrap();
        let z = ops::add(&z, &b2).unwrap();
        let out = ops::sigmoid(&z).unwrap();
        let v = out.to_tensor().unwrap();
        println!("  input {}: {:?} → [{:.4}, {:.4}]", i, inp, v.as_slice()[0], v.as_slice()[1]);
    }

    // GPU Adam optimizer demo
    println!("\n--- GPU Adam Optimizer ---");
    let mut params = vec![w1.clone(), w2.clone()];
    let mut adam = GpuAdam::new(&dev, params.len(), 0.01);

    let gw1 = GpuTensor::from_slice(&dev, &[0.01; 12], vec![4, 3]).unwrap();
    let gw2 = GpuTensor::from_slice(&dev, &[0.02; 6], vec![3, 2]).unwrap();
    let grads = vec![gw1, gw2];

    let w1_before = params[0].to_tensor().unwrap();
    println!("W1[0..3] before: [{:.4}, {:.4}, {:.4}]",
        w1_before.as_slice()[0], w1_before.as_slice()[1], w1_before.as_slice()[2]);

    adam.step(&mut params, &grads).unwrap();

    let w1_after = params[0].to_tensor().unwrap();
    println!("W1[0..3] after:  [{:.4}, {:.4}, {:.4}]",
        w1_after.as_slice()[0], w1_after.as_slice()[1], w1_after.as_slice()[2]);

    println!("\nDone!");
}
