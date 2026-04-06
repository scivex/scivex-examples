use scivex::prelude::*;
use scivex::gpu::{GpuDevice, GpuTensor};

fn main() {
    println!("=== GPU Basics ===\n");

    // Detect and initialize GPU
    let dev = match GpuDevice::new() {
        Ok(d) => d,
        Err(e) => {
            println!("No GPU available: {e}");
            return;
        }
    };
    let info = dev.info();
    println!("GPU device: {} ({:?})", info.name, info.backend);

    // Create GPU tensor from CPU data
    let cpu_data = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    println!("\nCPU tensor: {:?}", cpu_data.as_slice());
    println!("  shape: {:?}", cpu_data.shape());

    let gpu_tensor = GpuTensor::from_tensor(&dev, &cpu_data);
    println!("\nUploaded to GPU:");
    println!("  shape: {:?}", gpu_tensor.shape());
    println!("  ndim:  {}", gpu_tensor.ndim());
    println!("  numel: {}", gpu_tensor.numel());

    // Download back to CPU
    let back = gpu_tensor.to_tensor().unwrap();
    println!("\nDownloaded back: {:?}", back.as_slice());
    assert_eq!(cpu_data.as_slice(), back.as_slice());
    println!("  Roundtrip verified ✓");

    // f64 → f32 conversion
    let cpu_f64 = Tensor::from_vec(vec![1.5f64, 2.5, 3.5], vec![3]).unwrap();
    let gpu_f64 = GpuTensor::from_tensor_f64(&dev, &cpu_f64);
    let back_f64 = gpu_f64.to_tensor_f64().unwrap();
    println!("\nf64 roundtrip: {:?} → GPU → {:?}", cpu_f64.as_slice(), back_f64.as_slice());

    // Create zeros on GPU
    let zeros = GpuTensor::zeros(&dev, vec![4, 4]);
    let z_cpu = zeros.to_tensor().unwrap();
    println!("\nGPU zeros [4x4]: {:?}", z_cpu.as_slice());

    // from_slice
    let custom = GpuTensor::from_slice(&dev, &[10.0, 20.0, 30.0], vec![3]).unwrap();
    println!("from_slice: {:?}", custom.to_tensor().unwrap().as_slice());

    println!("\nDone!");
}
