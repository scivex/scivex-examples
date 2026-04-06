"""Root-finding methods with pyscivex."""
import math
import pyscivex as sv


def main():
    print("=== Root Finding ===\n")

    def f1(x):
        return x ** 2 - 2.0          # root at sqrt(2)

    def f1_deriv(x):
        return 2.0 * x

    def f2(x):
        return math.cos(x) - x       # root near 0.7391

    def f2_deriv(x):
        return -math.sin(x) - 1.0

    # --- Bisection method ---
    print("--- Bisection Method ---")
    result = sv.optim.bisection(f1, 0.0, 2.0)
    root = result['root']
    print(f"f(x) = x^2 - 2")
    print(f"Root:     {root:.10f}")
    print(f"Expected: {math.sqrt(2):.10f}")
    print(f"f(root):  {f1(root):.2e}")
    print()

    # --- Newton's method ---
    print("--- Newton's Method ---")
    result = sv.optim.newton(f1, f1_deriv, 1.0)
    root = result['root']
    print(f"f(x) = x^2 - 2, starting at x0 = 1.0")
    print(f"Root:     {root:.10f}")
    print(f"Expected: {math.sqrt(2):.10f}")
    print(f"f(root):  {f1(root):.2e}")
    print()

    # --- Brent's method ---
    print("--- Brent's Method ---")
    result = sv.optim.brentq(f2, 0.0, 2.0)
    root = result['root']
    print(f"f(x) = cos(x) - x")
    print(f"Root:     {root:.10f}")
    print(f"f(root):  {f2(root):.2e}")
    print()

    # --- Newton on cos(x) - x ---
    print("--- Newton's Method (cos(x) - x) ---")
    result = sv.optim.newton(f2, f2_deriv, 0.5)
    root = result['root']
    print(f"f(x) = cos(x) - x, starting at x0 = 0.5")
    print(f"Root:     {root:.10f}")
    print(f"f(root):  {f2(root):.2e}")

    # --- Summary ---
    print()
    print("--- Summary ---")
    print(f"sqrt(2)          = {math.sqrt(2):.10f}")
    print(f"cos(x)=x fixpt   ~ 0.7390851332")


if __name__ == "__main__":
    main()
