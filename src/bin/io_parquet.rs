use scivex::prelude::*;
use scivex_io::parquet::{write_parquet, read_parquet};

fn main() {
    println!("=== Parquet I/O ===\n");

    // Create a DataFrame
    let df = DataFrame::new(vec![
        Box::new(StringSeries::new("name", vec![
            "Alice".to_string(), "Bob".to_string(), "Charlie".to_string(),
            "Diana".to_string(), "Eve".to_string(),
        ])),
        Box::new(Series::new("age", vec![30.0_f64, 25.0, 35.0, 28.0, 42.0])),
        Box::new(Series::new("score", vec![95.0_f64, 87.0, 92.0, 78.0, 99.0])),
    ]).unwrap();

    println!("Original DataFrame:");
    println!("{}\n", df);

    // Write to Parquet
    let path = "/tmp/scivex_example.parquet";
    write_parquet(&df, path).unwrap();
    println!("Written to: {}", path);

    // Read back
    let df2 = read_parquet(path).unwrap();
    println!("\nRead back from Parquet:");
    println!("{}", df2);
    println!("Rows: {}, Columns: {}", df2.nrows(), df2.ncols());

    // Clean up
    std::fs::remove_file(path).ok();
    println!("\nCleaned up temp file.");
}
