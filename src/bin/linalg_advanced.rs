//! Cholesky, SVD, and eigendecomposition examples.

use scivex::core::linalg::decomp::{CholeskyDecomposition, EigDecomposition, SvdDecomposition};
use scivex::core::tensor::Tensor;

fn main() {
    // ---- Cholesky ----
    println!("=== Cholesky Decomposition ===\n");

    // Symmetric positive-definite matrix
    let a = Tensor::from_vec(
        vec![25.0_f64, 15.0, -5.0, 15.0, 18.0, 0.0, -5.0, 0.0, 11.0],
        vec![3, 3],
    )
    .unwrap();
    println!("A =\n{a}\n");

    let chol = CholeskyDecomposition::decompose(&a).unwrap();
    let l = chol.l();
    println!("L =\n{l}\n");

    let lt = l.transpose().unwrap();
    let prod = l.matmul(&lt).unwrap();
    println!("L L^T =\n{prod}");
    println!("(should match A)\n");

    // Solve Ax = b
    let b = Tensor::from_vec(vec![1.0_f64, 2.0, 3.0], vec![3]).unwrap();
    let x = chol.solve(&b).unwrap();
    println!("Solve Ax = b where b = {b}");
    println!("x = {x}");
    let ax = a.matvec(&x).unwrap();
    println!("Ax = {ax}  (should match b)\n");

    // Log-determinant
    let log_det = chol.log_det();
    println!("log(det(A)) = {log_det:.6}");
    println!("det(A) = {:.6}\n", log_det.exp());

    // ---- SVD ----
    println!("=== Singular Value Decomposition ===\n");

    let a = Tensor::from_vec(
        vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0],
        vec![3, 3],
    )
    .unwrap();
    println!("A =\n{a}\n");

    let svd = SvdDecomposition::decompose(&a).unwrap();
    println!("Singular values: {:?}", svd.singular_values());
    println!("Condition number: {:.4}\n", svd.condition_number());

    let u = svd.u();
    let vt = svd.vt();
    let s = svd.singular_values();
    println!("U =\n{u}\n");
    println!("V^T =\n{vt}\n");

    // Reconstruct A = U * diag(s) * V^T
    let mut s_mat = vec![0.0_f64; 9];
    for i in 0..3 {
        s_mat[i * 3 + i] = s[i];
    }
    let s_tensor = Tensor::from_vec(s_mat, vec![3, 3]).unwrap();
    let us = u.matmul(&s_tensor).unwrap();
    let reconstructed = us.matmul(&vt).unwrap();
    println!("U * S * V^T =\n{reconstructed}");
    println!("(should match A)\n");

    // Rank of a rank-1 matrix
    let rank1 = Tensor::from_vec(
        vec![1.0_f64, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
        vec![3, 3],
    )
    .unwrap();
    let svd_r1 = SvdDecomposition::decompose(&rank1).unwrap();
    println!("Rank-1 matrix singular values: {:?}", svd_r1.singular_values());
    println!("Rank: {}\n", svd_r1.rank(1e-10));

    // ---- Eigendecomposition ----
    println!("=== Eigendecomposition (symmetric) ===\n");

    let a = Tensor::from_vec(
        vec![4.0_f64, 2.0, 1.0, 2.0, 5.0, 3.0, 1.0, 3.0, 6.0],
        vec![3, 3],
    )
    .unwrap();
    println!("A =\n{a}\n");

    let eig = EigDecomposition::decompose_symmetric(&a).unwrap();
    println!("Eigenvalues: {:?}", eig.eigenvalues());

    let v = eig.eigenvectors();
    println!("Eigenvectors (columns) =\n{v}\n");

    // Reconstruct A = V D V^T
    let vt = v.transpose().unwrap();
    let d_vals = eig.eigenvalues();
    let mut d_data = vec![0.0_f64; 9];
    for i in 0..3 {
        d_data[i * 3 + i] = d_vals[i];
    }
    let d = Tensor::from_vec(d_data, vec![3, 3]).unwrap();
    let vd = v.matmul(&d).unwrap();
    let reconstructed = vd.matmul(&vt).unwrap();
    println!("V D V^T =\n{reconstructed}");
    println!("(should match A)");
}
