"""Linear Models — Linear Regression with pyscivex."""
import pyscivex as sv


def lcg_floats(n, seed=12345):
    """Simple LCG pseudo-random number generator returning floats in [-1, 1)."""
    rng = seed
    vals = []
    for _ in range(n):
        rng = (rng * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        vals.append(((rng >> 33) / 2147483647.0) * 2.0 - 1.0)
    return vals


def main():
    print("=== Linear Models ===\n")

    # --- Synthetic Data ---
    print("--- Generating Synthetic Data ---")
    n_samples = 200

    randoms = lcg_floats(n_samples * 3, seed=42)
    x1_vals = [r * 5.0 for r in randoms[:n_samples]]
    x2_vals = [r * 5.0 for r in randoms[n_samples:2*n_samples]]
    noise = [r * 0.5 for r in randoms[2*n_samples:]]

    # y = 2*x1 + 3*x2 + noise
    x_data = []
    y_data = []
    for i in range(n_samples):
        x_data.append([x1_vals[i], x2_vals[i]])
        y_data.append(2.0 * x1_vals[i] + 3.0 * x2_vals[i] + noise[i])

    X = sv.Tensor(x_data)
    y = sv.Tensor(y_data)
    print(f"X shape: {X.shape()}")
    print(f"y length: {len(y_data)}")
    print(f"True weights: [2.0, 3.0]\n")

    # --- OLS Regression ---
    print("--- OLS Regression ---")
    result = sv.stats.ols(X, y)
    coeffs = result['coefficients']
    print(f"Coefficients: {coeffs}")
    print(f"R-squared:    {result['r_squared']:.4f}")
    print(f"F-statistic:  {result['f_statistic']:.4f}\n")

    # --- Descriptive Statistics of y ---
    print("--- y Descriptive Stats ---")
    desc = sv.stats.describe(y_data)
    for k, v in desc.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
