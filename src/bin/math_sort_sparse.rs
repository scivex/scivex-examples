//! Demonstrates the `math`, `sort`, and `linalg::sparse` modules in scivex-core.

use scivex::core::linalg::sparse::{CooMatrix, CsrMatrix};
use scivex::core::tensor::Tensor;

fn main() {
    println!("=== Math (tensor ufuncs) ===\n");

    let t = Tensor::from_vec(vec![0.0_f64, 1.0, 4.0, 9.0, 16.0], vec![5]).unwrap();
    println!("t          = {:?}", t.as_slice());
    println!("sqrt(t)    = {:?}", t.sqrt().as_slice());
    println!("sin(t)     = {:?}", t.sin().as_slice());
    println!("exp(t)     = {:?}", t.exp().as_slice());
    println!("ln(exp(t)) = {:?}", t.exp().ln().as_slice());

    let v = Tensor::from_vec(vec![-3.0_f64, 0.5, 7.0, 12.0], vec![4]).unwrap();
    println!("\nv          = {:?}", v.as_slice());
    println!("abs(v)     = {:?}", v.abs().as_slice());
    println!("clamp(0,5) = {:?}", v.clamp(0.0, 5.0).as_slice());
    println!("powf(2)    = {:?}", v.abs().powf(2.0).as_slice());

    println!("\n=== Sort ===\n");

    let data = Tensor::from_vec(vec![5, 2, 8, 1, 9, 3], vec![6]).unwrap();
    println!("data      = {:?}", data.as_slice());
    println!("sort()    = {:?}", data.sort().as_slice());
    println!("argsort() = {:?}", data.argsort().as_slice());

    let mat = Tensor::from_vec(vec![9, 3, 7, 1, 5, 2, 8, 4, 6], vec![3, 3]).unwrap();
    println!("\nmatrix (3x3):");
    for r in 0..3 {
        println!(
            "  [{}, {}, {}]",
            mat.get(&[r, 0]).unwrap(),
            mat.get(&[r, 1]).unwrap(),
            mat.get(&[r, 2]).unwrap()
        );
    }
    let sorted_rows = mat.sort_axis(1).unwrap();
    println!("sort_axis(1) — rows sorted:");
    for r in 0..3 {
        println!(
            "  [{}, {}, {}]",
            sorted_rows.get(&[r, 0]).unwrap(),
            sorted_rows.get(&[r, 1]).unwrap(),
            sorted_rows.get(&[r, 2]).unwrap()
        );
    }

    println!("\n=== Sparse Matrices ===\n");

    // Build a 4x4 sparse matrix via COO
    let mut coo = CooMatrix::<f64>::new(4, 4);
    coo.push(0, 0, 2.0).unwrap();
    coo.push(0, 1, -1.0).unwrap();
    coo.push(1, 0, -1.0).unwrap();
    coo.push(1, 1, 2.0).unwrap();
    coo.push(1, 2, -1.0).unwrap();
    coo.push(2, 1, -1.0).unwrap();
    coo.push(2, 2, 2.0).unwrap();
    coo.push(2, 3, -1.0).unwrap();
    coo.push(3, 2, -1.0).unwrap();
    coo.push(3, 3, 2.0).unwrap();

    println!("COO matrix: {} entries, shape {:?}", coo.nnz(), coo.shape());

    let csr = coo.to_csr();
    println!("CSR matrix: {} non-zeros", csr.nnz());

    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
    let y = csr.matvec(&x).unwrap();
    println!("x         = {:?}", x.as_slice());
    println!("A * x     = {:?}", y.as_slice());

    println!("\nDense form:");
    let dense = csr.to_dense();
    for r in 0..4 {
        print!("  [");
        for c in 0..4 {
            if c > 0 {
                print!(", ");
            }
            print!("{:5.1}", dense.get(&[r, c]).unwrap());
        }
        println!("]");
    }

    // Round-trip: dense -> CSR -> dense
    let eye = Tensor::<f64>::eye(3);
    let sparse_eye = CsrMatrix::from_dense(&eye).unwrap();
    println!("\nIdentity 3x3: nnz={}", sparse_eye.nnz());
    assert_eq!(sparse_eye.to_dense(), eye);
    println!("Round-trip dense -> CSR -> dense: OK");

    println!("\nDone!");
}
