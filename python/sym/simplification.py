"""Symbolic simplification and integration with pyscivex."""
import pyscivex as sv

sym = sv.sym

# Create variables
x = sym.var("x")

# Differentiation
expr = sym.sym_sin(x)
d = sym.sym_diff(expr, "x")
print(f"d/dx sin(x) = {d}")

expr2 = x * x * x
d2 = sym.sym_diff(expr2, "x")
print(f"d/dx x^3 = {d2}")

# Simplification
simple1 = sym.sym_simplify(x + sym.sym_zero())
print(f"\nsimplify(x + 0) = {simple1}")

simple2 = sym.sym_simplify(x * sym.sym_one())
print(f"simplify(x * 1) = {simple2}")

# Integration
integral = sym.sym_integrate(x * x, "x")
print(f"\n∫ x^2 dx = {integral}")

integral2 = sym.sym_integrate(sym.sym_sin(x), "x")
print(f"∫ sin(x) dx = {integral2}")

# Definite integral
result = sym.sym_definite_integral(x * x, "x", 0.0, 1.0)
print(f"\n∫₀¹ x^2 dx = {result}")

# Expand and factor
try:
    expanded = sym.sym_expand((x + sym.sym_one()) * (x + sym.sym_one()))
    print(f"\nexpand((x+1)^2) = {expanded}")
except Exception as e:
    print(f"\nexpand: {e}")

# Solve quadratic
try:
    # sym_solve_quadratic takes (expr, variable)
    expr_q = x * x - sym.constant(3.0) * x + sym.constant(2.0)
    roots = sym.sym_solve_quadratic(expr_q, "x")
    print(f"solve x^2 - 3x + 2 = 0: roots = {roots}")
except Exception as e:
    print(f"solve: {e}")
