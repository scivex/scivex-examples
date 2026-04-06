//! QR decomposition and least-squares examples.

use scivex::core::linalg;
use scivex::core::linalg::QrDecomposition;
use scivex::core::tensor::Tensor;

fn main() {
    println!("=== QR Decomposition ===\n");

    let a = Tensor::from_vec(
        vec![
            12.0_f64, -51.0, 4.0, 6.0, 167.0, -68.0, -4.0, 24.0, -41.0,
        ],
        vec![3, 3],
    )
    .unwrap();
    println!("A =\n{a}\n");

    let qr = QrDecomposition::decompose(&a).unwrap();

    let q = qr.q();
    let r = qr.r();
    println!("Q =\n{q}\n");
    println!("R =\n{r}\n");

    // Verify QR = A
    let qr_prod = q.matmul(&r).unwrap();
    println!("QR =\n{qr_prod}\n");

    // Verify Q is orthogonal
    let qt = q.transpose().unwrap();
    let qtq = qt.matmul(&q).unwrap();
    println!("Q^T Q =\n{qtq}");
    println!("(should be identity)\n");

    // ---- Solve via QR ----
    println!("=== Solve Ax = b via QR ===\n");

    let b = Tensor::from_vec(vec![1.0_f64, 2.0, 3.0], vec![3]).unwrap();
    println!("b = {b}");
    let x = qr.solve(&b).unwrap();
    println!("x = {x}");
    let ax = a.matvec(&x).unwrap();
    println!("Ax = {ax}  (should match b)\n");

    // ---- Least Squares ----
    println!("=== Least Squares (overdetermined) ===\n");

    // Fit y = a + b*x to points (1,6), (2,5), (3,7)
    let design = Tensor::from_vec(vec![1.0_f64, 1.0, 1.0, 2.0, 1.0, 3.0], vec![3, 2]).unwrap();
    let obs = Tensor::from_vec(vec![6.0_f64, 5.0, 7.0], vec![3]).unwrap();
    println!("Design matrix A =\n{design}\n");
    println!("Observations b = {obs}");

    let coeffs = linalg::lstsq(&design, &obs).unwrap();
    println!("Coefficients [intercept, slope] = {coeffs}");
    println!("(intercept = {}, slope = {})\n", coeffs.as_slice()[0], coeffs.as_slice()[1]);

    // ---- Thin Q ----
    println!("=== Thin QR (4x2 matrix) ===\n");

    let tall =
        Tensor::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![4, 2]).unwrap();
    println!("A (4x2) =\n{tall}\n");

    let qr2 = QrDecomposition::decompose(&tall).unwrap();
    let q_thin = qr2.q_thin();
    let r2 = qr2.r();
    println!("Q_thin (4x2) =\n{q_thin}\n");
    println!("R (4x2) =\n{r2}\n");
    println!("Full rank: {}", qr2.is_full_rank());
}
