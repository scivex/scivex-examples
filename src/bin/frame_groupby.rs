use scivex::prelude::*;

fn main() {
    println!("=== DataFrame GroupBy ===\n");

    let df = DataFrame::new(vec![
        Box::new(StringSeries::new("department", vec![
            "Engineering".to_string(), "Engineering".to_string(),
            "Sales".to_string(), "Sales".to_string(), "Sales".to_string(),
            "HR".to_string(), "HR".to_string(),
        ])),
        Box::new(Series::new("salary", vec![
            90000.0_f64, 95000.0, 60000.0, 65000.0, 70000.0, 55000.0, 58000.0,
        ])),
        Box::new(Series::new("years", vec![5.0_f64, 8.0, 3.0, 7.0, 2.0, 4.0, 6.0])),
    ]).unwrap();

    println!("DataFrame:\n{}\n", df);

    // GroupBy department
    let grouped = df.groupby(&["department"]).unwrap();
    println!("Number of groups: {}", grouped.n_groups());

    let sum = grouped.sum().unwrap();
    println!("Sum by department:\n{}\n", sum);

    let mean = grouped.mean().unwrap();
    println!("Mean by department:\n{}\n", mean);

    let count = grouped.count().unwrap();
    println!("Count by department:\n{}", count);
}
