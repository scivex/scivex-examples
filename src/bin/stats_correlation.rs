use scivex::prelude::*;
use scivex::stats::correlation::{pearson, spearman};

fn main() {
    println!("=== Correlation Analysis ===\n");

    // Perfect positive correlation
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5]).unwrap();
    let y = Tensor::from_vec(vec![2.0, 4.0, 6.0, 8.0, 10.0], vec![5]).unwrap();

    let r = pearson(x.as_slice(), y.as_slice()).unwrap();
    println!("x = {:?}", x);
    println!("y = 2*x => {:?}", y);
    println!("Pearson r = {:.4} (perfect positive)\n", r);

    // Negative correlation
    let z = Tensor::from_vec(vec![10.0, 8.0, 6.0, 4.0, 2.0], vec![5]).unwrap();
    let r2 = pearson(x.as_slice(), z.as_slice()).unwrap();
    println!("z = reverse(x) => {:?}", z);
    println!("Pearson r = {:.4} (perfect negative)\n", r2);

    // Spearman rank correlation
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5]).unwrap();
    let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0, 7.0], vec![5]).unwrap();
    let rho = spearman(a.as_slice(), b.as_slice()).unwrap();
    println!("Spearman rho = {:.4}", rho);
}
