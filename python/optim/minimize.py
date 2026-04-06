"""Optimization and numerical integration with pyscivex."""
import math
import pyscivex as sv


def main():
    print("=== Optimization & Integration ===\n")

    # --- 1D minimization: golden section ---
    print("--- Golden Section (1D) ---")
    def quadratic(x):
        return (x - 3.0) ** 2 + 1.0

    result = sv.optim.golden_section(quadratic, 0.0, 6.0)
    print(f"f(x) = (x - 3)^2 + 1")
    print(f"Minimizer: {result['x_min']:.6f}")
    print(f"f(min):    {result['f_min']:.6f}")
    print(f"Expected:  x = 3.0, f = 1.0")
    print()

    # --- Multidimensional minimization: Rosenbrock ---
    print("--- Minimize Rosenbrock ---")
    def rosenbrock(xy):
        x, y = xy[0], xy[1]
        return (1.0 - x) ** 2 + 100.0 * (y - x ** 2) ** 2

    x0 = sv.Tensor([-1.0, -1.0])
    result = sv.optim.minimize(rosenbrock, x0)
    print(f"f(x, y) = (1 - x)^2 + 100*(y - x^2)^2")
    print(f"Starting point: [-1.0, -1.0]")
    x_min = result['x'].tolist()
    print(f"Minimizer:      [{x_min[0]:.6f}, {x_min[1]:.6f}]")
    print(f"f(min):         {result['fun']:.6e}")
    print(f"Iterations:     {result['iterations']}")
    print(f"Expected:       [1.0, 1.0], f = 0.0")
    print()

    # --- Numerical integration ---
    print("--- Numerical Integration ---")
    def gaussian(x):
        return math.exp(-x ** 2)

    area_simpson = sv.optim.simpson(gaussian, -3.0, 3.0, 100)
    area_quad = sv.optim.quad(gaussian, -3.0, 3.0)
    exact = math.sqrt(math.pi) * math.erf(3.0)

    print(f"Integral of exp(-x^2) from -3 to 3")
    print(f"Simpson (n=100): {area_simpson['value']:.10f}")
    print(f"Adaptive quad:   {area_quad['value']:.10f}")
    print(f"Exact value:     {exact:.10f}")
    print()

    # --- 1D minimization on a trig function ---
    print("--- Golden Section (sin curve) ---")
    def wave(x):
        return math.sin(x) + 0.5 * x

    result = sv.optim.golden_section(wave, -2.0, 0.0)
    print(f"f(x) = sin(x) + 0.5*x on [-2, 0]")
    print(f"Minimizer: {result['x_min']:.6f}")
    print(f"f(min):    {result['f_min']:.6f}")


if __name__ == "__main__":
    main()
