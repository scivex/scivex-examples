"""Correlation analysis with pyscivex."""
import pyscivex as sv

# Generate sample data
x = [float(i) for i in range(100)]
y = [2.0 * i + 0.5 * (i % 7) for i in range(100)]
z = [100.0 - i + 0.3 * (i % 11) for i in range(100)]

# Pearson correlation
r = sv.pearson(x, y)
print(f"Pearson(x, y)  = {r:.4f}")  # Strong positive

r2 = sv.pearson(x, z)
print(f"Pearson(x, z)  = {r2:.4f}")  # Strong negative

# Spearman rank correlation
rho = sv.stats.spearman(x, y)
print(f"Spearman(x, y) = {rho:.4f}")

# Kendall tau
tau = sv.stats.kendall(x, y)
print(f"Kendall(x, y)  = {tau:.4f}")

# Correlation matrix (needs Tensor input, use small subset)
small_x = [float(i) for i in range(10)]
small_y = [2.0 * i + 0.5 for i in range(10)]
small_z = [10.0 - i for i in range(10)]
data_t = sv.Tensor([small_x, small_y, small_z])
corr = sv.stats.corr_matrix(data_t, "pearson")
print(f"\nCorrelation matrix (3x3):\n{corr}")
