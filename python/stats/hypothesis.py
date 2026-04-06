"""Hypothesis testing with pyscivex."""
import pyscivex as sv


def main():
    print("=== Hypothesis Testing ===\n")

    # Create two sample groups
    group_a = [5.1, 4.8, 5.3, 5.0, 4.9, 5.2, 5.4, 4.7, 5.1, 5.0]
    group_b = [5.5, 5.8, 5.3, 5.7, 5.6, 5.9, 5.4, 5.8, 5.6, 5.7]
    print(f"Group A mean: {sv.mean(group_a):.4f}")
    print(f"Group B mean: {sv.mean(group_b):.4f}")
    print()

    # --- One-sample t-test ---
    print("--- One-Sample t-test (Group A, H0: mu = 5.0) ---")
    result = sv.stats.ttest_1samp(group_a, 5.0)
    print(f"t-statistic: {result['statistic']:.4f}")
    print(f"p-value:     {result['p_value']:.4f}")
    sig = "Reject H0" if result['p_value'] < 0.05 else "Fail to reject H0"
    print(f"Conclusion (alpha=0.05): {sig}")
    print()

    # --- Two-sample t-test ---
    print("--- Two-Sample t-test (Group A vs Group B) ---")
    result = sv.stats.ttest_ind(group_a, group_b)
    print(f"t-statistic: {result['statistic']:.4f}")
    print(f"p-value:     {result['p_value']:.4f}")
    sig = "Reject H0" if result['p_value'] < 0.05 else "Fail to reject H0"
    print(f"Conclusion (alpha=0.05): {sig}")
    print()

    # --- Chi-squared test ---
    print("--- Chi-Squared Test ---")
    observed = [50.0, 30.0, 20.0]
    expected = [40.0, 35.0, 25.0]
    result = sv.stats.chi2_test(observed, expected)
    print(f"Chi2 statistic: {result['statistic']:.4f}")
    print(f"p-value:        {result['p_value']:.4f}")
    sig = "Reject H0" if result['p_value'] < 0.05 else "Fail to reject H0"
    print(f"Conclusion (alpha=0.05): {sig}")
    print()

    # --- Correlation ---
    print("--- Correlation ---")
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.3, 13.9, 16.0]

    r_pearson = sv.pearson(x, y)
    r_spearman = sv.stats.spearman(x, y)
    print(f"Pearson r:  {r_pearson:.4f}")
    print(f"Spearman r: {r_spearman:.4f}")
    print("  -> Strong positive linear relationship")


if __name__ == "__main__":
    main()
