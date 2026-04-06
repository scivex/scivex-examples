use scivex::prelude::*;
use scivex::stats::hypothesis::{t_test_one_sample, t_test_two_sample};

fn main() {
    println!("=== Hypothesis Testing ===\n");

    // One-sample t-test: is the mean significantly different from 0?
    let data = Tensor::from_vec(vec![1.2, 1.8, 2.1, 1.5, 1.9, 2.3, 1.7, 2.0], vec![8]).unwrap();
    println!("Data: {:?}", data);
    println!("Mean: {:.4}", data.mean());

    let result = t_test_one_sample(data.as_slice(), 0.0).unwrap();
    println!("\nOne-sample t-test (H0: mu = 0):");
    println!("  t-statistic: {:.4}", result.statistic);
    println!("  p-value:     {:.6}", result.p_value);
    println!("  Significant at alpha=0.05: {}", result.p_value < 0.05);

    // Two-sample t-test
    let group_a = Tensor::from_vec(vec![5.1, 4.9, 5.3, 5.0, 5.2], vec![5]).unwrap();
    let group_b = Tensor::from_vec(vec![5.5, 5.8, 5.6, 5.7, 5.9], vec![5]).unwrap();

    let result2 = t_test_two_sample(group_a.as_slice(), group_b.as_slice()).unwrap();
    println!("\nTwo-sample t-test:");
    println!("  Group A mean: {:.2}, Group B mean: {:.2}", group_a.mean(), group_b.mean());
    println!("  t-statistic: {:.4}", result2.statistic);
    println!("  p-value:     {:.6}", result2.p_value);
}
