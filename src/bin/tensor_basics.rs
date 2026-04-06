//! Basic tensor creation, arithmetic, and inspection.
//!
//! Run with: `cargo run --bin tensor_basics`

use scivex::core::tensor::Tensor;

fn main() {
    println!("=== Tensor Creation ===\n");

    // Zeros and ones
    let zeros = Tensor::<f64>::zeros(vec![2, 3]);
    println!("zeros(2, 3):\n{zeros}\n");

    let ones = Tensor::<f64>::ones(vec![3, 3]);
    println!("ones(3, 3):\n{ones}\n");

    // Fill with a constant
    let filled = Tensor::full(vec![2, 4], 3.14_f64);
    println!("full(2, 4, 3.14):\n{filled}\n");

    // Arange and linspace
    let range = Tensor::<i32>::arange(10);
    println!("arange(10): {range}");

    let lin = Tensor::<f64>::linspace(0.0, 1.0, 5).unwrap();
    println!("linspace(0, 1, 5): {lin}\n");

    // Identity matrix
    let eye = Tensor::<f64>::eye(4);
    println!("eye(4):\n{eye}\n");

    // From data
    let data = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    println!("from_vec([1..6], shape=[2,3]):\n{data}\n");

    println!("=== Tensor Properties ===\n");
    println!("shape:  {:?}", data.shape());
    println!("strides: {:?}", data.strides());
    println!("ndim:   {}", data.ndim());
    println!("numel:  {}", data.numel());

    println!("\n=== Element Access ===\n");
    println!("data[0, 0] = {}", data.get(&[0, 0]).unwrap());
    println!("data[1, 2] = {}", data.get(&[1, 2]).unwrap());

    println!("\n=== Arithmetic ===\n");

    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], vec![2, 2]).unwrap();

    println!("a:\n{a}\n");
    println!("b:\n{b}\n");
    println!("a + b:\n{}\n", &a + &b);
    println!("a - b:\n{}\n", &a - &b);
    println!("a * b (element-wise):\n{}\n", &a * &b);
    println!("a * 5.0:\n{}\n", &a * 5.0);
    println!("-a:\n{}\n", -&a);

    println!("=== Reductions ===\n");
    let v = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5]).unwrap();
    println!("v = {v}");
    println!("sum:  {}", v.sum());
    println!("mean: {}", v.mean());
    println!("min:  {:?}", v.min_element());
    println!("max:  {:?}", v.max_element());

    println!("\n=== Sum Along Axis ===\n");
    let mat = Tensor::from_vec(vec![1, 2, 3, 4, 5, 6], vec![2, 3]).unwrap();
    println!("mat:\n{mat}\n");
    println!("sum(axis=0): {}", mat.sum_axis(0).unwrap());
    println!("sum(axis=1): {}", mat.sum_axis(1).unwrap());
}
