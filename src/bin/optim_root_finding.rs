use scivex::optim::roots::{bisection, brent_root, RootOptions};

fn main() {
    println!("=== Root Finding ===\n");

    let opts = RootOptions::default();

    // f(x) = x^2 - 2 => root at sqrt(2)
    let f = |x: f64| x * x - 2.0;

    let result = bisection(f, 1.0, 2.0, &opts).unwrap();
    println!("f(x) = x² - 2:");
    println!("  Bisection:  root = {:.10}", result.root);

    let result2 = brent_root(f, 1.0, 2.0, &opts).unwrap();
    println!("  Brent:      root = {:.10}", result2.root);
    println!("  Exact:      √2   = {:.10}\n", 2.0_f64.sqrt());

    // g(x) = cos(x) - x
    let g = |x: f64| x.cos() - x;
    let result3 = brent_root(g, 0.0, 1.0, &opts).unwrap();
    println!("f(x) = cos(x) - x:");
    println!("  Brent root = {:.10}", result3.root);

    // h(x) = exp(x) - 3x
    let h = |x: f64| x.exp() - 3.0 * x;
    let r1 = brent_root(h, 0.0, 1.0, &opts).unwrap();
    let r2 = brent_root(h, 1.0, 2.0, &opts).unwrap();
    println!("\nf(x) = e^x - 3x:");
    println!("  Root 1 = {:.10}", r1.root);
    println!("  Root 2 = {:.10}", r2.root);
}
