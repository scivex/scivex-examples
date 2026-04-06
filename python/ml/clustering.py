"""Clustering — KMeans on synthetic 2D clusters with pyscivex."""
import pyscivex as sv


def lcg_floats(n, seed=12345):
    """Simple LCG pseudo-random number generator returning floats in [0, 1)."""
    rng = seed
    vals = []
    for _ in range(n):
        rng = (rng * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        vals.append((rng >> 33) / 2147483647.0)
    return vals


def main():
    print("=== KMeans Clustering ===\n")

    # --- Generate 3 Clusters ---
    print("--- Generating 3 Clusters of 2D Data ---")
    n_per_cluster = 100
    n_total = n_per_cluster * 3

    # Generate cluster data using LCG (pyscivex Rng has limited API)
    randoms = lcg_floats(n_total * 2, seed=42)

    # Build 2D feature matrix as flat list, then reshape
    x_data = []
    # Cluster A: centered at (0, 5)
    for i in range(n_per_cluster):
        x_data.append(0.0 + (randoms[i * 2] - 0.5) * 1.6)
        x_data.append(5.0 + (randoms[i * 2 + 1] - 0.5) * 1.6)
    # Cluster B: centered at (4, 0)
    off = n_per_cluster * 2
    for i in range(n_per_cluster):
        x_data.append(4.0 + (randoms[off + i * 2] - 0.5) * 1.6)
        x_data.append(0.0 + (randoms[off + i * 2 + 1] - 0.5) * 1.6)
    # Cluster C: centered at (-4, 0)
    off = n_per_cluster * 4
    r2 = lcg_floats(n_per_cluster * 2, seed=999)
    for i in range(n_per_cluster):
        x_data.append(-4.0 + (r2[i * 2] - 0.5) * 1.6)
        x_data.append(0.0 + (r2[i * 2 + 1] - 0.5) * 1.6)

    X = sv.Tensor(x_data).reshape([n_total, 2])
    print(f"X shape: {X.shape()}")
    print(f"Total samples: {n_total}\n")

    # --- Fit KMeans ---
    print("--- Fitting KMeans (k=3) ---")
    km = sv.ml.KMeans(3)
    km.fit(X)
    labels = km.predict(X)
    print(f"Fitted KMeans with 3 clusters")

    # --- Cluster Sizes ---
    print("\n--- Cluster Sizes ---")
    label_list = labels.tolist()
    for k in range(3):
        count = sum(1 for l in label_list if int(l) == k)
        print(f"  Cluster {k}: {count} samples")

    # --- Sample Predictions ---
    print("\n--- Sample Predictions (first 5 points) ---")
    x_list = X.tolist()
    for i in range(5):
        label = int(label_list[i])
        print(f"  Point ({x_list[i][0]:+.2f}, {x_list[i][1]:+.2f}) -> Cluster {label}")


if __name__ == "__main__":
    main()
