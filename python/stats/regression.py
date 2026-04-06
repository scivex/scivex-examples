"""Linear regression with pyscivex."""
import pyscivex as sv

# Simple linear regression via OLS
# OLS needs 2D x (n_samples x n_features)
x = sv.Tensor([[float(i)] for i in range(50)])
y = sv.Tensor([3.0 * i + 10.0 + (i % 5) * 0.5 for i in range(50)])

result = sv.stats.ols(x, y)
coeffs = result['coefficients']
print(f"OLS regression: coefficients = {coeffs}")
print(f"  R-squared: {result['r_squared']:.4f}")
print(f"  F-statistic: {result['f_statistic']:.4f}")

# Descriptive statistics
data = [float(i * i) for i in range(100)]
desc = sv.stats.describe(data)
print(f"\nDescriptive stats for x^2 (n=100):")
for k, v in desc.items():
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

# Confidence interval for mean
ci = sv.stats.ci_mean(data, 0.95)
print(f"\n95% CI for mean: ({ci['lower']:.2f}, {ci['upper']:.2f})")

# Skewness and kurtosis
print(f"Skewness: {sv.stats.skewness(data):.4f}")
print(f"Kurtosis: {sv.stats.kurtosis(data):.4f}")
