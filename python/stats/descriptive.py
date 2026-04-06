"""Descriptive statistics with pyscivex."""
import pyscivex as sv


def main():
    print("=== Descriptive Statistics ===\n")

    # Create a data list
    data = [2.4, 1.8, 3.5, 4.1, 2.9, 3.7, 5.0, 1.2, 4.6, 3.3,
            2.1, 3.8, 4.4, 2.7, 3.1, 5.2, 1.9, 4.0, 3.6, 2.5]
    print(f"Data ({len(data)} values)\n")

    # --- Central tendency and spread ---
    print("--- Central Tendency & Spread ---")
    print(f"Mean:     {sv.mean(data):.4f}")
    print(f"Variance: {sv.variance(data):.4f}")
    print(f"Std Dev:  {sv.std_dev(data):.4f}")
    print(f"Median:   {sv.median(data):.4f}")
    print()

    # --- Quantiles ---
    print("--- Quantiles ---")
    q25 = sv.stats.quantile(data, 0.25)
    q50 = sv.stats.quantile(data, 0.50)
    q75 = sv.stats.quantile(data, 0.75)
    iqr = q75 - q25
    print(f"Q25:  {q25:.4f}")
    print(f"Q50:  {q50:.4f}")
    print(f"Q75:  {q75:.4f}")
    print(f"IQR:  {iqr:.4f}")
    print()

    # --- Shape of the distribution ---
    print("--- Distribution Shape ---")
    skew = sv.stats.skewness(data)
    kurt = sv.stats.kurtosis(data)
    print(f"Skewness: {skew:.4f}")
    print(f"Kurtosis: {kurt:.4f}")
    if abs(skew) < 0.5:
        print("  -> Distribution is roughly symmetric")
    elif skew > 0:
        print("  -> Distribution is right-skewed")
    else:
        print("  -> Distribution is left-skewed")
    print()

    # --- Full summary ---
    print("--- Describe ---")
    summary = sv.stats.describe(data)
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
