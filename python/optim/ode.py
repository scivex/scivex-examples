"""ODE solving and integration with pyscivex."""
import pyscivex as sv

# Root finding: bisection method
# Find root of x^2 - 2 on [0, 2] (should be sqrt(2))
result = sv.optim.bisection(lambda x: x * x - 2.0, 0.0, 2.0)
print(f"Bisection root of x^2-2: {result['root']:.10f} (sqrt(2) = 1.4142135624)")

# Newton's method: find root of x^2 - 2
result2 = sv.optim.newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.0)
print(f"Newton root of x^2-2:    {result2['root']:.10f}")

# Numerical integration: Simpson's rule
# Integrate x^2 from 0 to 1 (should be 1/3)
result_int = sv.optim.simpson(lambda x: x * x, 0.0, 1.0)
print(f"\n∫₀¹ x² dx = {result_int['value']:.10f} (exact: 0.3333333333)")

# ODE solver: dy/dt = -y, y(0) = 1
# Solution is y = e^(-t)
result3 = sv.optim.solve_ivp(
    lambda t, y: [-y[0]],
    (0.0, 5.0),
    [1.0],
)
print(f"\nODE dy/dt = -y, y(0)=1:")
import math
print(f"  y(5) ≈ {result3['y'][-1][0]:.6f} (exact: {math.exp(-5):.6f})")

# Minimize: Rosenbrock function
result4 = sv.optim.minimize(
    lambda p: (1.0 - p[0]) ** 2 + 100.0 * (p[1] - p[0] ** 2) ** 2,
    sv.Tensor([0.0, 0.0]),
)
print(f"\nMinimize Rosenbrock: x={result4['x']}")
