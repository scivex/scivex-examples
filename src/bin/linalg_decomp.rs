//! LU decomposition, solve, inverse, and determinant examples.

use scivex::core::linalg;
use scivex::core::linalg::LuDecomposition;
use scivex::core::tensor::Tensor;

fn main() {
    println!("=== LU Decomposition ===\n");

    // 3x3 matrix
    let a = Tensor::from_vec(
        vec![2.0_f64, 1.0, 1.0, 4.0, 3.0, 3.0, 8.0, 7.0, 9.0],
        vec![3, 3],
    )
    .unwrap();
    println!("A =\n{a}\n");

    let lu = LuDecomposition::decompose(&a).unwrap();

    let l = lu.l();
    let u = lu.u();
    let p = lu.p();
    println!("P =\n{p}\n");
    println!("L =\n{l}\n");
    println!("U =\n{u}\n");

    // Verify PA = LU
    let pa = p.matmul(&a).unwrap();
    let lu_prod = l.matmul(&u).unwrap();
    println!("PA =\n{pa}\n");
    println!("LU =\n{lu_prod}\n");

    // ---- Determinant ----
    println!("=== Determinant ===\n");

    let det = linalg::det(&a).unwrap();
    println!("det(A) = {det}");
    // NumPy: np.linalg.det([[2,1,1],[4,3,3],[8,7,9]]) = 4.0
    println!("Expected (NumPy): 4.0\n");

    // ---- Solve ----
    println!("=== Solve Ax = b ===\n");

    let b = Tensor::from_vec(vec![1.0_f64, 2.0, 3.0], vec![3]).unwrap();
    println!("b = {b}");
    let x = linalg::solve(&a, &b).unwrap();
    println!("x = {x}");
    // Verify: Ax should equal b
    let ax = a.matvec(&x).unwrap();
    println!("Ax = {ax}  (should match b)\n");

    // ---- Inverse ----
    println!("=== Inverse ===\n");

    let inv = linalg::inv(&a).unwrap();
    println!("A^-1 =\n{inv}\n");
    let eye = a.matmul(&inv).unwrap();
    println!("A * A^-1 =\n{eye}");
    println!("(should be identity)\n");

    // ---- Convenience methods on Tensor ----
    println!("=== Tensor convenience methods ===\n");

    let det2 = a.det().unwrap();
    println!("a.det() = {det2}");

    let x2 = a.solve(&b).unwrap();
    println!("a.solve(&b) = {x2}");

    let inv2 = a.inv().unwrap();
    println!("a.inv() shape = {:?}", inv2.shape());
}
