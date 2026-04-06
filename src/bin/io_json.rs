use scivex::prelude::*;
use scivex_io::json::{JsonWriterBuilder, read_json_path};

fn main() {
    println!("=== JSON I/O ===\n");

    let df = DataFrame::new(vec![
        Box::new(StringSeries::new("city", vec![
            "NYC".to_string(), "LA".to_string(), "Chicago".to_string(),
        ])),
        Box::new(Series::new("population", vec![8336817.0_f64, 3979576.0, 2693976.0])),
        Box::new(Series::new("area_sq_mi", vec![302.6_f64, 468.7, 227.3])),
    ]).unwrap();

    println!("DataFrame:");
    println!("{}\n", df);

    let path = "/tmp/scivex_example.json";
    let file = std::fs::File::create(path).unwrap();
    JsonWriterBuilder::new().write(file, &df).unwrap();
    println!("Written to {}", path);

    let df2 = read_json_path(path).unwrap();
    println!("\nRead back:");
    println!("{}", df2);

    std::fs::remove_file(path).ok();
}
