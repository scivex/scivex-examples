use scivex::prelude::*;
use scivex::frame::JoinType;

fn main() {
    println!("=== DataFrame Joins ===\n");

    let employees = DataFrame::new(vec![
        Box::new(StringSeries::new("name", vec![
            "Alice".to_string(), "Bob".to_string(), "Charlie".to_string(), "Diana".to_string(),
        ])),
        Box::new(Series::new("dept_id", vec![1.0_f64, 2.0, 1.0, 3.0])),
    ]).unwrap();

    let departments = DataFrame::new(vec![
        Box::new(Series::new("dept_id", vec![1.0_f64, 2.0, 4.0])),
        Box::new(StringSeries::new("dept_name", vec![
            "Engineering".to_string(), "Sales".to_string(), "Marketing".to_string(),
        ])),
    ]).unwrap();

    println!("Employees:\n{}\n", employees);
    println!("Departments:\n{}\n", departments);

    // Inner join
    let inner = employees.join(&departments, &["dept_id"], JoinType::Inner).unwrap();
    println!("Inner Join:\n{}\n", inner);

    // Left join
    let left = employees.join(&departments, &["dept_id"], JoinType::Left).unwrap();
    println!("Left Join:\n{}", left);
}
