"""DataFrame basics with pyscivex."""
import pyscivex as sv


def main():
    print("=== DataFrame Basics ===\n")

    # 1. Creation
    print("--- Create DataFrame ---")
    df = sv.DataFrame({
        "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
        "age": [30, 25, 35, 28, 32],
        "score": [85.5, 92.0, 78.3, 95.1, 88.7],
    })
    print(f"  Shape: {df.shape()}")
    print(f"  Columns: {df.column_names()}")
    print(f"  Dtypes: {df.dtypes()}")

    # 2. Head and tail
    print("\n--- Head & Tail ---")
    print(f"  Head(2): {df.head(2).nrows()} rows")
    print(f"  Tail(2): {df.tail(2).nrows()} rows")

    # 3. Column access (column() returns a list directly)
    print("\n--- Column Access ---")
    ages = df.column("age")
    print(f"  Ages: {ages}")
    scores = df.column("score")
    print(f"  Scores: {scores}")

    # 4. Describe
    print("\n--- Describe ---")
    desc = df.describe()
    print(f"  Describe: {desc}")

    # 5. Filter
    print("\n--- Filter (age > 28) ---")
    ages_list = df.column("age")
    mask = [a > 28 for a in ages_list]
    filtered = df.filter(mask)
    print(f"  Filtered rows: {filtered.nrows()}")

    # 6. Sort
    print("\n--- Sort by score (descending) ---")
    sorted_df = df.sort_values("score")
    names = sorted_df.column_str("name")
    print(f"  Top scorer: {names[-1]}")

    # 7. Select columns
    print("\n--- Select Columns ---")
    subset = df.select(["name", "score"])
    print(f"  Selected columns: {subset.column_names()}")


if __name__ == "__main__":
    main()
