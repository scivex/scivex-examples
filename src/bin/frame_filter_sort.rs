use scivex::prelude::*;

fn main() {
    println!("=== DataFrame Filter & Sort ===\n");

    let df = DataFrame::new(vec![
        Box::new(StringSeries::new("name", vec![
            "Alice".to_string(), "Bob".to_string(), "Charlie".to_string(),
            "Diana".to_string(), "Eve".to_string(),
        ])),
        Box::new(Series::new("age", vec![30.0_f64, 25.0, 35.0, 28.0, 32.0])),
        Box::new(Series::new("score", vec![95.0_f64, 87.0, 92.0, 88.0, 91.0])),
    ]).unwrap();

    println!("Original:\n{}\n", df);

    // Head and tail
    println!("Head(2):\n{}\n", df.head(2));
    println!("Tail(2):\n{}\n", df.tail(2));

    // Sort by score descending
    let sorted = df.sort_by("score", false).unwrap();
    println!("Sorted by score (desc):\n{}\n", sorted);

    // Filter: age > 29
    let col = df.column_typed::<f64>("age").unwrap();
    let mask: Vec<bool> = col.as_slice().iter().map(|&v| v > 29.0).collect();
    let filtered = df.filter(&mask).unwrap();
    println!("Filtered (age > 29):\n{}\n", filtered);

    // Select columns
    let selected = df.select(&["name", "score"]).unwrap();
    println!("Select [name, score]:\n{}", selected);
}
