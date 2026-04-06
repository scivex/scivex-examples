use scivex::prelude::*;
use scivex::io::csv::{CsvWriterBuilder, read_csv_path};

fn main() {
    println!("=== CSV I/O ===\n");

    // Create a DataFrame
    let df = DataFrame::new(vec![
        Box::new(StringSeries::new("name", vec![
            "Alice".to_string(), "Bob".to_string(), "Charlie".to_string(), "Diana".to_string(),
        ])),
        Box::new(Series::new("age", vec![30.0_f64, 25.0, 35.0, 28.0])),
        Box::new(Series::new("score", vec![95.0_f64, 87.0, 92.0, 88.0])),
    ]).unwrap();

    println!("Original DataFrame:");
    println!("{}\n", df);

    // Write to CSV
    let path = "/tmp/scivex_example.csv";
    let file = std::fs::File::create(path).unwrap();
    CsvWriterBuilder::new().write(file, &df).unwrap();
    println!("Written to {}", path);

    // Read back
    let df2 = read_csv_path(path).unwrap();
    println!("\nRead back:");
    println!("{}", df2);

    // Clean up
    std::fs::remove_file(path).ok();
}
