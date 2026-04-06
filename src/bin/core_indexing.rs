//! Advanced tensor indexing: slicing, selecting, fancy indexing, masking, gather.
//!
//! Run with: `cargo run --bin core_indexing`

use scivex::core::tensor::indexing::SliceRange;
use scivex::prelude::*;

fn main() {
    println!("=== Setup: 4x5 Matrix ===\n");

    let mat = Tensor::from_vec(
        (0..20).map(|i| i as f64).collect(),
        vec![4, 5],
    )
    .unwrap();
    println!("mat:\n{mat}\n");

    println!("=== Slice: rows 1..3, cols 0..4 step 2 ===\n");

    let sliced = mat.slice(&[
        SliceRange::range(1, 3),
        SliceRange::new(0, 4, 2),
    ]).unwrap();
    println!("mat[1..3, 0..4:2]:\n{sliced}\n");

    println!("=== Select: single row via select(axis=0, index=2) ===\n");

    let row = mat.select(0, 2).unwrap();
    println!("row 2: {row}\n");

    println!("=== Fancy Index: index_select(axis=0, [0, 3]) ===\n");

    let fancy = mat.index_select(0, &[0, 3]).unwrap();
    println!("rows 0 and 3:\n{fancy}\n");

    println!("=== Boolean Mask: masked_select ===\n");

    let flat = Tensor::from_vec(
        vec![10.0, 25.0, 5.0, 30.0, 15.0],
        vec![5],
    )
    .unwrap();
    let mask = [false, true, false, true, true];
    let selected = flat.masked_select(&mask).unwrap();
    println!("data:     {flat}");
    println!("mask:     {:?}", mask);
    println!("selected: {selected}\n");

    println!("=== Gather (axis=1) ===\n");

    let indices = Tensor::from_vec(
        vec![0usize, 2, 4, 1, 3, 0, 4, 2, 1, 3, 2, 0],
        vec![4, 3],
    )
    .unwrap();
    let gathered = mat.gather(1, &indices).unwrap();
    println!("indices:\n{indices}\n");
    println!("gathered:\n{gathered}\n");

    println!("=== Index Put: write at indices ===\n");

    let mut target = Tensor::<f64>::zeros(vec![2, 5]);
    let values = Tensor::from_vec(vec![99.0, 88.0], vec![2, 1]).unwrap();
    target.index_put(1, &[2], &values).unwrap();
    println!("after index_put(axis=1, [2], [[99],[88]]):\n{target}\n");

    println!("=== Masked Put ===\n");

    let mut buf = Tensor::<f64>::ones(vec![5]);
    let put_mask = [true, false, false, true, false];
    buf.masked_put(&put_mask, &[-1.0, -2.0]).unwrap();
    println!("after masked_put([T,F,F,T,F], [-1,-2]): {buf}");
}
