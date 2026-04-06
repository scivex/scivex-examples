//! BLAS Level 1–3 operations: dot product, matrix-vector, matrix-matrix multiply.
//!
//! Run with: `cargo run --bin linalg_blas`

use scivex::core::linalg;
use scivex::core::tensor::Tensor;

fn main() {
    println!("=== BLAS Level 1 — Vector Operations ===\n");

    let x = Tensor::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0], vec![5]).unwrap();
    let y = Tensor::from_vec(vec![5.0_f64, 4.0, 3.0, 2.0, 1.0], vec![5]).unwrap();

    println!("x = {x}");
    println!("y = {y}\n");

    // Dot product
    let d = linalg::dot(&x, &y).unwrap();
    println!("dot(x, y) = {d}");
    println!("  (NumPy: np.dot([1,2,3,4,5], [5,4,3,2,1]) = 35)\n");

    // Norms
    let l2 = linalg::nrm2(&x).unwrap();
    let l1 = linalg::asum(&x).unwrap();
    println!("||x||_2 = {l2:.6}");
    println!("  (NumPy: np.linalg.norm([1,2,3,4,5]) = 7.416198)");
    println!("||x||_1 = {l1}\n");

    // Index of max absolute value
    let v = Tensor::from_vec(vec![1.0_f64, -8.0, 3.0, -2.0, 5.0], vec![5]).unwrap();
    println!("v = {v}");
    println!(
        "iamax(v) = {:?}  (element {} has largest |value|)\n",
        linalg::iamax(&v).unwrap(),
        v.as_slice()[linalg::iamax(&v).unwrap().unwrap()]
    );

    // axpy: y = alpha*x + y
    let x3 = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    let mut y3 = Tensor::from_vec(vec![10.0, 20.0, 30.0], vec![3]).unwrap();
    println!("Before axpy: y = {y3}");
    linalg::axpy(2.0, &x3, &mut y3).unwrap();
    println!("After  axpy(2.0, [1,2,3], y): y = {y3}\n");

    // scal: x = alpha * x
    let mut s = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    println!("Before scal: s = {s}");
    linalg::scal(10.0, &mut s).unwrap();
    println!("After  scal(10, s): s = {s}\n");

    println!("=== BLAS Level 2 — Matrix-Vector Multiply ===\n");

    // gemv: y = alpha * A * x + beta * y
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let x = Tensor::from_vec(vec![1.0, 1.0, 1.0], vec![3]).unwrap();
    println!("A (2x3):\n{a}\n");
    println!("x = {x}\n");

    let y = a.matvec(&x).unwrap();
    println!("A @ x = {y}");
    println!("  (NumPy: np.array([[1,2,3],[4,5,6]]) @ [1,1,1] = [6, 15])\n");

    // With alpha and beta
    let mut y2 = Tensor::from_vec(vec![100.0, 200.0], vec![2]).unwrap();
    linalg::gemv(2.0, &a, &x, 3.0, &mut y2).unwrap();
    println!("gemv(alpha=2, A, x, beta=3, y=[100,200]):");
    println!("  result = {y2}");
    println!("  (2*[6,15] + 3*[100,200] = [312, 630])\n");

    println!("=== BLAS Level 3 — Matrix-Matrix Multiply ===\n");

    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();

    println!("A (2x3):\n{a}\n");
    println!("B (3x2):\n{b}\n");

    let c = a.matmul(&b).unwrap();
    println!("A @ B (2x2):\n{c}");
    println!("  (NumPy: [[58, 64], [139, 154]])\n");

    // Identity multiplication
    let m = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let eye = Tensor::<f64>::eye(2);
    let result = m.matmul(&eye).unwrap();
    println!("M @ I = M?");
    println!("M:\n{m}");
    println!("M @ I:\n{result}");
    println!("Equal: {}\n", m == result);
}
