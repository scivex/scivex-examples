use scivex::prelude::*;

fn main() {
    println!("=== Descriptive Statistics ===\n");

    let data = Tensor::from_vec(vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], vec![8]).unwrap();
    println!("Data: {:?}", data);

    let mean = data.mean();
    let n = data.as_slice().len() as f64;
    let variance = data.as_slice().iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    let std_dev = variance.sqrt();

    println!("Mean:     {}", mean);
    println!("Variance: {}", variance);
    println!("Std Dev:  {}", std_dev);
    println!("Min:      {}", data.min_element().unwrap());
    println!("Max:      {}", data.max_element().unwrap());
    println!("Sum:      {}", data.sum());

    // 2D stats
    let mat = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![2, 3]
    ).unwrap();
    println!("\nMatrix:\n{}", mat);

    // Column means: sum along axis 0, divide by number of rows
    let col_sums = mat.sum_axis(0).unwrap();
    let n_rows = 2.0;
    let col_means: Vec<f64> = col_sums.as_slice().iter().map(|&s| s / n_rows).collect();
    println!("Column means: {:?}", col_means);

    // Row means: sum along axis 1, divide by number of columns
    let row_sums = mat.sum_axis(1).unwrap();
    let n_cols = 3.0;
    let row_means: Vec<f64> = row_sums.as_slice().iter().map(|&s| s / n_cols).collect();
    println!("Row means:    {:?}", row_means);
}
