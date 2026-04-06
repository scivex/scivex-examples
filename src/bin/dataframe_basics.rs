use scivex::frame::prelude::*;

fn main() {
    // -----------------------------------------------------------------------
    // 1. Build a DataFrame
    // -----------------------------------------------------------------------
    let df = DataFrame::builder()
        .add_column("name", vec![0_i32; 0]) // placeholder — we'll use StringSeries
        .build()
        .unwrap();
    drop(df);

    // Build with mixed types using boxed columns.
    let mut df = DataFrame::new(vec![
        Box::new(StringSeries::from_strs(
            "city",
            &["NYC", "LA", "NYC", "LA", "NYC", "Chicago"],
        )),
        Box::new(Series::new(
            "sales",
            vec![100.0_f64, 200.0, 150.0, 250.0, 300.0, 175.0],
        )),
        Box::new(Series::new("units", vec![10_i32, 20, 15, 25, 30, 18])),
    ])
    .unwrap();

    println!("=== Full DataFrame ===");
    println!("{df}");
    println!("Shape: {:?}", df.shape());
    println!("Columns: {:?}", df.column_names());
    println!("DTypes: {:?}", df.dtypes());

    // -----------------------------------------------------------------------
    // 2. Column access and Series operations
    // -----------------------------------------------------------------------
    let sales = df.column_typed::<f64>("sales").unwrap();
    println!("\n=== Sales column ===");
    println!("  sum  = {}", sales.sum());
    println!("  mean = {}", sales.mean());
    println!("  min  = {:?}", sales.min());
    println!("  max  = {:?}", sales.max());
    println!("  std  = {}", sales.std());
    println!("  median = {}", sales.median());

    // -----------------------------------------------------------------------
    // 3. Select, rename, drop columns
    // -----------------------------------------------------------------------
    let subset = df.select(&["city", "sales"]).unwrap();
    println!("\n=== Select city, sales ===");
    println!("{subset}");

    df.rename("units", "quantity").unwrap();
    println!("Renamed 'units' -> 'quantity': {:?}", df.column_names());

    // -----------------------------------------------------------------------
    // 4. Filter and sort
    // -----------------------------------------------------------------------
    let head = df.head(3);
    println!("\n=== Head(3) ===");
    println!("{head}");

    let tail = df.tail(2);
    println!("=== Tail(2) ===");
    println!("{tail}");

    // Boolean filter: keep rows where sales > 150
    let sales_col = df.column_typed::<f64>("sales").unwrap();
    let mask: Vec<bool> = sales_col.as_slice().iter().map(|&v| v > 150.0).collect();
    let filtered = df.filter(&mask).unwrap();
    println!("=== Filter: sales > 150 ===");
    println!("{filtered}");

    // Sort by sales descending
    let sorted = df.sort_by("sales", false).unwrap();
    println!("=== Sort by sales (desc) ===");
    println!("{sorted}");

    // -----------------------------------------------------------------------
    // 5. GroupBy
    // -----------------------------------------------------------------------
    println!("=== GroupBy city -> sum ===");
    let grouped_sum = df.groupby(&["city"]).unwrap().sum().unwrap();
    println!("{grouped_sum}");

    println!("=== GroupBy city -> mean ===");
    let grouped_mean = df.groupby(&["city"]).unwrap().mean().unwrap();
    println!("{grouped_mean}");

    println!("=== GroupBy city -> count ===");
    let grouped_count = df.groupby(&["city"]).unwrap().count().unwrap();
    println!("{grouped_count}");

    // -----------------------------------------------------------------------
    // 6. StringSeries operations
    // -----------------------------------------------------------------------
    let cities = df
        .column("city")
        .unwrap()
        .as_any()
        .downcast_ref::<StringSeries>()
        .unwrap();
    println!("\n=== StringSeries ops ===");
    println!("  uppercase: {:?}", cities.to_uppercase().as_slice());
    println!("  contains 'NY': {:?}", cities.contains("NY"));
    println!("  starts_with 'Chi': {:?}", cities.starts_with("Chi"));

    // -----------------------------------------------------------------------
    // 7. Missing data
    // -----------------------------------------------------------------------
    println!("\n=== Missing Data ===");
    let s_with_nulls =
        Series::with_nulls("temp", vec![20.0_f64, 0.0, 0.0, 25.0, 30.0], vec![
            false, true, true, false, false,
        ])
        .unwrap();
    println!("  Original: {:?}", s_with_nulls.as_slice());
    println!("  Null count: {}", s_with_nulls.null_count());

    let filled = s_with_nulls.fill_forward();
    println!("  fill_forward: {:?}", filled.as_slice());

    let interp = s_with_nulls.interpolate();
    println!(
        "  interpolate: [{:.1}, {:.1}, {:.1}, {:.1}, {:.1}]",
        interp.get(0).unwrap_or(f64::NAN),
        interp.get(1).unwrap_or(f64::NAN),
        interp.get(2).unwrap_or(f64::NAN),
        interp.get(3).unwrap_or(f64::NAN),
        interp.get(4).unwrap_or(f64::NAN),
    );

    // -----------------------------------------------------------------------
    // 8. Joins
    // -----------------------------------------------------------------------
    println!("\n=== Joins ===");
    let orders = DataFrame::new(vec![
        Box::new(StringSeries::from_strs(
            "product",
            &["Widget", "Gadget", "Widget", "Doohickey"],
        )),
        Box::new(Series::new("qty", vec![5_i32, 3, 8, 2])),
    ])
    .unwrap();

    let prices = DataFrame::new(vec![
        Box::new(StringSeries::from_strs(
            "product",
            &["Widget", "Gadget", "Thingamajig"],
        )),
        Box::new(Series::new("price", vec![10.0_f64, 25.0, 5.0])),
    ])
    .unwrap();

    let inner = orders
        .join(&prices, &["product"], JoinType::Inner)
        .unwrap();
    println!("Inner join:");
    println!("{inner}");

    let left = orders
        .join(&prices, &["product"], JoinType::Left)
        .unwrap();
    println!("Left join:");
    println!("{left}");

    // -----------------------------------------------------------------------
    // 9. Pivot / Melt
    // -----------------------------------------------------------------------
    println!("=== Pivot ===");
    let sales_data = DataFrame::new(vec![
        Box::new(StringSeries::from_strs(
            "region",
            &["East", "East", "West", "West"],
        )),
        Box::new(StringSeries::from_strs("product", &["A", "B", "A", "B"])),
        Box::new(Series::new("revenue", vec![100.0_f64, 150.0, 200.0, 250.0])),
    ])
    .unwrap();

    let pivoted = sales_data
        .pivot(&["region"], "product", "revenue", AggFunc::Sum)
        .unwrap();
    println!("{pivoted}");

    println!("=== Melt ===");
    let wide = DataFrame::new(vec![
        Box::new(StringSeries::from_strs("name", &["Alice", "Bob"])),
        Box::new(Series::new("math", vec![90_i32, 85])),
        Box::new(Series::new("science", vec![88_i32, 92])),
    ])
    .unwrap();
    let melted = wide
        .melt(&["name"], &["math", "science"], Some("subject"), Some("score"))
        .unwrap();
    println!("{melted}");

    // -----------------------------------------------------------------------
    // 10. Window functions
    // -----------------------------------------------------------------------
    println!("=== Window Functions ===");
    let ts = Series::new("val", vec![1.0_f64, 3.0, 2.0, 5.0, 4.0, 6.0]);
    let w = RollingWindow::new(3).min_periods(1);
    let rolling = ts.rolling_mean(&w).unwrap();
    print!("  rolling_mean(3): [");
    for i in 0..rolling.len() {
        if i > 0 {
            print!(", ");
        }
        print!("{:.2}", rolling.get(i).unwrap_or(f64::NAN));
    }
    println!("]");

    let expanding = ts.expanding_sum();
    println!("  expanding_sum: {:?}", expanding.as_slice());

    let ewm = ts.ewm_mean(0.3).unwrap();
    print!("  ewm_mean(0.3): [");
    for i in 0..ewm.len() {
        if i > 0 {
            print!(", ");
        }
        print!("{:.2}", ewm.get(i).unwrap_or(f64::NAN));
    }
    println!("]");

    // -----------------------------------------------------------------------
    // 11. Categorical
    // -----------------------------------------------------------------------
    println!("\n=== Categorical ===");
    let cat = CategoricalSeries::from_strs("color", &["red", "blue", "red", "green", "blue"]);
    println!("  categories: {:?}", cat.categories());
    println!("  codes: {:?}", cat.codes());
    println!("  n_categories: {}", cat.n_categories());
    let ss = cat.to_string_series();
    println!("  as strings: {:?}", ss.as_slice());

    println!("\nDone!");
}
