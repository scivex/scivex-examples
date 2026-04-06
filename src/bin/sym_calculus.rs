use scivex::sym::{var, constant, sin, cos, diff, simplify};

fn main() {
    println!("=== Symbolic Calculus ===\n");

    let x = var("x");

    // f(x) = x^3 + 2x^2 + x + 1
    // Build using multiplication: x * x * x + 2 * x * x + x + 1
    let f = x.clone() * x.clone() * x.clone()
        + constant(2.0) * x.clone() * x.clone()
        + x.clone()
        + constant(1.0);
    println!("f(x)  = {}", f);

    let df = diff(&f, "x");
    println!("f'(x) = {}", df);

    let d2f = diff(&df, "x");
    println!("f''(x) = {}\n", d2f);

    // Trig derivatives
    let g = sin(x.clone());
    let dg = diff(&g, "x");
    println!("d/dx sin(x) = {}", dg);

    let h = cos(x.clone());
    let dh = diff(&h, "x");
    println!("d/dx cos(x) = {}", dh);

    // Chain rule: d/dx sin(x*x)
    let comp = sin(x.clone() * x.clone());
    let dc = diff(&comp, "x");
    println!("\nd/dx sin(x²) = {}", dc);
    let dc_simplified = simplify(&dc);
    println!("Simplified:    {}", dc_simplified);
}
