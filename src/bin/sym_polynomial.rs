use scivex::sym::Polynomial;

fn main() {
    println!("=== Polynomials ===\n");

    // 1. Create polynomials (ascending power: a0 + a1*x + a2*x^2 + ...)
    let p1 = Polynomial::new(vec![1.0, 2.0, 3.0]); // 1 + 2x + 3x^2
    let p2 = Polynomial::new(vec![-1.0, 0.0, 1.0]); // -1 + x^2

    println!("--- Polynomial Basics ---");
    println!("  p1 = 1 + 2x + 3x^2 (degree {})", p1.degree());
    println!("  p2 = -1 + x^2 (degree {})", p2.degree());
    println!("  p1 coeffs: {:?}", p1.coeffs());
    println!("  p2 coeffs: {:?}", p2.coeffs());

    // 2. Evaluate
    println!("\n--- Evaluation (Horner's method) ---");
    for x in [0.0, 1.0, 2.0, -1.0] {
        println!("  p1({}) = {:.1}, p2({}) = {:.1}",
            x, p1.eval(x), x, p2.eval(x));
    }

    // 3. Arithmetic
    println!("\n--- Arithmetic ---");
    let sum = p1.add(&p2);
    println!("  p1 + p2 = coeffs {:?}", sum.coeffs()); // [0, 2, 4]
    let product = p1.mul(&p2);
    println!("  p1 * p2 = coeffs {:?}", product.coeffs());
    println!("  p1 * p2 degree = {}", product.degree());

    // 4. Root finding
    println!("\n--- Root Finding ---");
    // x^2 - 4 = 0 → x = ±2
    let p3 = Polynomial::new(vec![-4.0, 0.0, 1.0]);
    match p3.roots() {
        Ok(roots) => println!("  x^2 - 4 = 0 → roots: {:?}", roots),
        Err(e) => println!("  x^2 - 4 = 0 → error: {}", e),
    }

    // x^2 - 3x + 2 = 0 → x = 1, 2
    let p4 = Polynomial::new(vec![2.0, -3.0, 1.0]);
    match p4.roots() {
        Ok(roots) => println!("  x^2 - 3x + 2 = 0 → roots: {:?}", roots),
        Err(e) => println!("  x^2 - 3x + 2 = 0 → error: {}", e),
    }

    // Linear: 2x - 6 = 0 → x = 3
    let p5 = Polynomial::new(vec![-6.0, 2.0]);
    match p5.roots() {
        Ok(roots) => println!("  2x - 6 = 0 → roots: {:?}", roots),
        Err(e) => println!("  2x - 6 = 0 → error: {}", e),
    }

    // 5. Convert to symbolic expression
    println!("\n--- To Symbolic Expression ---");
    let expr = p1.to_expr("x");
    println!("  p1 as expr: {}", expr);

    // 6. Special polynomials
    println!("\n--- Special ---");
    let zero = Polynomial::<f64>::zero();
    println!("  Zero: coeffs {:?}, degree {}", zero.coeffs(), zero.degree());
    let c5 = Polynomial::constant(5.0);
    println!("  Constant(5): coeffs {:?}, eval(99) = {}", c5.coeffs(), c5.eval(99.0));
}
