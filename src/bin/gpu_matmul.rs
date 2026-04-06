use scivex::gpu::{GpuDevice, GpuTensor, ops};

fn main() {
    println!("=== GPU Matrix Multiplication ===\n");

    let dev = match GpuDevice::new() {
        Ok(d) => d,
        Err(e) => {
            println!("No GPU available: {e}");
            return;
        }
    };
    println!("GPU: {}", dev.info().name);

    // 2x3 * 3x2 matmul
    let a = GpuTensor::from_slice(
        &dev,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![2, 3],
    )
    .unwrap();
    let b = GpuTensor::from_slice(
        &dev,
        &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        vec![3, 2],
    )
    .unwrap();

    let c = ops::matmul(&a, &b).unwrap();
    let result = c.to_tensor().unwrap();
    println!("A [2x3] @ B [3x2] = C [2x2]");
    println!("  {:?}", &result.as_slice()[..2]);
    println!("  {:?}", &result.as_slice()[2..]);
    // Expected: [[58, 64], [139, 154]]

    // Larger matmul: 4x4
    println!("\n4x4 matmul:");
    let eye_data: Vec<f32> = (0..16)
        .map(|i| if i / 4 == i % 4 { 1.0 } else { 0.0 })
        .collect();
    let identity = GpuTensor::from_slice(&dev, &eye_data, vec![4, 4]).unwrap();
    let m = GpuTensor::from_slice(
        &dev,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
        vec![4, 4],
    )
    .unwrap();
    let mi = ops::matmul(&m, &identity).unwrap();
    println!("M @ I = M? {:?}", mi.to_tensor().unwrap().as_slice());

    // Reductions
    println!("\nReductions:");
    let data = GpuTensor::from_slice(&dev, &[1.0, 2.0, 3.0, 4.0, 5.0], vec![5]).unwrap();
    let total = ops::sum(&data).unwrap();
    println!("sum([1,2,3,4,5]) = {:.1}", total);
    let avg = ops::mean(&data).unwrap();
    println!("mean([1,2,3,4,5]) = {:.1}", avg);

    // Transpose
    println!("\nTranspose:");
    let t = GpuTensor::from_slice(&dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let tt = ops::transpose(&t).unwrap();
    let tt_cpu = tt.to_tensor().unwrap();
    println!("[2x3] → [3x2]: shape {:?}, data {:?}", tt_cpu.shape(), tt_cpu.as_slice());

    println!("\nDone!");
}
