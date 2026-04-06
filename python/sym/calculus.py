"""Symbolic Calculus — Differentiation, Integration, and Evaluation with pyscivex."""
import pyscivex as sv


def main():
    print("=== Symbolic Calculus ===\n")

    # --- Create Symbolic Variables ---
    print("--- Symbolic Expressions ---")
    x = sv.sym.var("x")
    two = sv.sym.constant(2.0)

    # f(x) = x^2 + sin(x) — build as x*x + sin(x)
    f = x * x + sv.sym.sym_sin(x)
    print(f"f(x) = {f}")

    # g(x) = x*x - 2*x + cos(x)
    g = x * x - two * x + sv.sym.sym_cos(x)
    print(f"g(x) = {g}\n")

    # --- Differentiation ---
    print("--- Differentiation ---")
    df = sv.sym.sym_diff(f, "x")
    print(f"f'(x)  = {df}")

    dg = sv.sym.sym_diff(g, "x")
    print(f"g'(x)  = {dg}")

    d2f = sv.sym.sym_diff(df, "x")
    print(f"f''(x) = {d2f}\n")

    # --- Evaluation with Substitution ---
    print("--- Evaluation at x = 1.0 ---")
    val_f = f.eval({"x": 1.0})
    val_df = df.eval({"x": 1.0})
    val_g = g.eval({"x": 1.0})
    print(f"f(1.0)  = {val_f:.6f}")
    print(f"f'(1.0) = {val_df:.6f}")
    print(f"g(1.0)  = {val_g:.6f}\n")

    # --- Integration ---
    print("--- Integration ---")
    int_f = sv.sym.sym_integrate(f, "x")
    print(f"integrate(f, x) = {int_f}\n")

    # --- Simplification ---
    print("--- Simplification ---")
    expr = x + x
    simplified = sv.sym.sym_simplify(expr)
    print(f"simplify(x + x) = {simplified}")

    expr2 = x * sv.sym.constant(0.0)
    simplified2 = sv.sym.sym_simplify(expr2)
    print(f"simplify(x * 0) = {simplified2}")

    # --- Expand ---
    print("\n--- Expand ---")
    expr3 = (x + sv.sym.constant(1.0)) * (x + sv.sym.constant(1.0))
    expanded = sv.sym.sym_expand(expr3)
    print(f"expand((x+1)^2) = {expanded}")

    # --- Solve ---
    print("\n--- Solve Quadratic ---")
    # x^2 - 3x + 2 = 0
    three = sv.sym.constant(3.0)
    quadratic = x * x - three * x + two
    roots = sv.sym.sym_solve_quadratic(quadratic, "x")
    print(f"x^2 - 3x + 2 = 0: roots = {roots}")


if __name__ == "__main__":
    main()
