//! Reshape, transpose, slicing, and concatenation.
//!
//! Run with: `cargo run --bin tensor_reshape`

use scivex::core::tensor::indexing::SliceRange;
use scivex::core::tensor::Tensor;

fn main() {
    println!("=== Reshape ===\n");

    let t = Tensor::<i32>::arange(12);
    println!("arange(12): {t}\n");

    let mat = t.reshaped(vec![3, 4]).unwrap();
    println!("reshaped to [3, 4]:\n{mat}\n");

    let mat2 = mat.reshaped(vec![4, 3]).unwrap();
    println!("reshaped to [4, 3]:\n{mat2}\n");

    let flat = mat2.flattened();
    println!("flattened: {flat}\n");

    println!("=== Transpose ===\n");

    let a = Tensor::from_vec(vec![1, 2, 3, 4, 5, 6], vec![2, 3]).unwrap();
    println!("a (2x3):\n{a}\n");

    let at = a.transpose().unwrap();
    println!("a^T (3x2):\n{at}\n");

    println!("=== Permute (3-D) ===\n");

    let cube = Tensor::<i32>::arange(24).reshape(vec![2, 3, 4]).unwrap();
    println!("cube shape: {:?}", cube.shape());
    let perm = cube.permute(&[2, 0, 1]).unwrap();
    println!("permute([2,0,1]) shape: {:?}\n", perm.shape());

    println!("=== Slicing ===\n");

    let grid = Tensor::from_vec(
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        vec![4, 4],
    )
    .unwrap();
    println!("4x4 grid:\n{grid}\n");

    // Top-left 2x2
    let tl = grid
        .slice(&[SliceRange::range(0, 2), SliceRange::range(0, 2)])
        .unwrap();
    println!("top-left 2x2:\n{tl}\n");

    // Every other row, all columns
    let strided = grid
        .slice(&[SliceRange::new(0, 4, 2), SliceRange::full(4)])
        .unwrap();
    println!("every other row:\n{strided}\n");

    // Select single row
    let row2 = grid.select(0, 2).unwrap();
    println!("row 2: {row2}\n");

    // Select single column
    let col1 = grid.select(1, 1).unwrap();
    println!("column 1: {col1}\n");

    println!("=== Concatenate & Stack ===\n");

    let x = Tensor::from_vec(vec![1, 2, 3], vec![1, 3]).unwrap();
    let y = Tensor::from_vec(vec![4, 5, 6], vec![1, 3]).unwrap();
    let z = Tensor::from_vec(vec![7, 8, 9], vec![1, 3]).unwrap();

    let cat = Tensor::concat(&[&x, &y, &z], 0).unwrap();
    println!("concat along axis 0:\n{cat}\n");

    let a = Tensor::from_vec(vec![1, 2, 3], vec![3]).unwrap();
    let b = Tensor::from_vec(vec![4, 5, 6], vec![3]).unwrap();
    let stacked = Tensor::stack(&[&a, &b], 0).unwrap();
    println!("stack along axis 0:\n{stacked}\n");

    let stacked1 = Tensor::stack(&[&a, &b], 1).unwrap();
    println!("stack along axis 1:\n{stacked1}\n");

    println!("=== Squeeze / Unsqueeze ===\n");

    let v = Tensor::from_vec(vec![1, 2, 3], vec![3]).unwrap();
    println!("v shape: {:?}", v.shape());

    let expanded = v.unsqueeze(0).unwrap();
    println!("unsqueeze(0) shape: {:?}", expanded.shape());

    let squeezed = expanded.squeeze();
    println!("squeeze shape: {:?}", squeezed.shape());
}
