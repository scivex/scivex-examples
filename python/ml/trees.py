"""Tree Models — Decision Tree and Random Forest Classification with pyscivex."""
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
    print("=== Tree-Based Classifiers ===\n")

    # --- Synthetic Classification Data ---
    print("--- Generating Synthetic Data (2 classes, 2 features) ---")
    n_per_class = 150

    # Class 0: centered around (-1, -1)
    r0 = lcg_floats(n_per_class * 2, seed=7)
    # Class 1: centered around (1, 1)
    r1 = lcg_floats(n_per_class * 2, seed=77)

    x_data = []
    y_data = []
    for i in range(n_per_class):
        x_data.append([-1.0 + (r0[i*2] - 0.5) * 2.0, -1.0 + (r0[i*2+1] - 0.5) * 2.0])
        y_data.append(0.0)
    for i in range(n_per_class):
        x_data.append([1.0 + (r1[i*2] - 0.5) * 2.0, 1.0 + (r1[i*2+1] - 0.5) * 2.0])
        y_data.append(1.0)

    X = sv.Tensor(x_data)
    y = sv.Tensor(y_data)
    print(f"X shape: {X.shape()}")
    print(f"y length: {len(y_data)}")
    print(f"Class distribution: 0 -> {n_per_class}, 1 -> {n_per_class}\n")

    # --- Decision Tree ---
    print("--- Decision Tree ---")
    dt = sv.ml.DecisionTreeClassifier(5, 2)  # max_depth, min_samples_split
    dt.fit(X, y)
    y_pred_dt = dt.predict(X)

    pred_list = y_pred_dt.tolist()
    correct = sum(1 for a, b in zip(y_data, pred_list) if int(a) == int(b))
    acc_dt = correct / len(y_data)
    print(f"Training accuracy: {acc_dt:.4f}\n")

    # --- Random Forest ---
    print("--- Random Forest (n_estimators=10) ---")
    rf = sv.ml.RandomForestClassifier(10, 5, 3, 42)  # n_trees, max_depth, min_samples, seed
    rf.fit(X, y)
    y_pred_rf = rf.predict(X)

    pred_list_rf = y_pred_rf.tolist()
    correct_rf = sum(1 for a, b in zip(y_data, pred_list_rf) if int(a) == int(b))
    acc_rf = correct_rf / len(y_data)
    print(f"Training accuracy: {acc_rf:.4f}\n")

    # --- Comparison ---
    print("--- Comparison ---")
    print(f"{'Model':<30} {'Accuracy':>10}")
    print("-" * 42)
    print(f"{'Decision Tree':<30} {acc_dt:>10.4f}")
    print(f"{'Random Forest (10 trees)':<30} {acc_rf:>10.4f}")


if __name__ == "__main__":
    main()
