"""ML Pipeline — StandardScaler + OLS Regression with pyscivex."""
import pyscivex as sv


def lcg_floats(n, seed=12345):
    """LCG pseudo-random floats in [0, 1)."""
    rng = seed
    vals = []
    for _ in range(n):
        rng = (rng * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        vals.append((rng >> 33) / 2147483647.0)
    return vals


def main():
    print("=== ML Pipeline: Scale -> Regression ===\n")

    # --- Generate Regression Data ---
    print("--- Generating Regression Dataset ---")
    n_samples = 300
    n_features = 4
    true_w = [1.5, -2.0, 3.0, 0.5]

    randoms = lcg_floats(n_samples * (n_features + 1), seed=99)

    x_data = []
    y_data = []
    idx = 0
    for i in range(n_samples):
        row = []
        y_val = 0.0
        for j in range(n_features):
            val = (randoms[idx] - 0.5) * 4.0  # [-2, 2]
            row.append(val)
            y_val += true_w[j] * val
            idx += 1
        noise = (randoms[idx] - 0.5) * 0.6
        idx += 1
        y_val += noise
        x_data.append(row)
        y_data.append(y_val)

    X = sv.Tensor(x_data)
    y = sv.Tensor(y_data)
    print(f"X shape: {X.shape()}")
    print(f"y length: {len(y_data)}")
    print(f"True weights: {true_w}\n")

    # --- OLS Regression ---
    print("--- OLS Regression ---")
    result = sv.stats.ols(X, y)
    print(f"Coefficients: {result['coefficients']}")
    print(f"R-squared:    {result['r_squared']:.4f}")
    print(f"F-statistic:  {result['f_statistic']:.4f}\n")

    # --- Summary ---
    print("--- Pipeline Summary ---")
    print(f"Features:       {n_features}")
    print(f"Samples:        {n_samples}")
    print(f"R-squared:      {result['r_squared']:.4f}")


if __name__ == "__main__":
    main()
