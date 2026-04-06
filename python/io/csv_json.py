"""IO operations with pyscivex: CSV and JSON."""
import pyscivex as sv


def main():
    print("=== IO: CSV & JSON ===\n")

    # Create a DataFrame
    df = sv.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "value": [10.5, 20.3, 30.1, 40.7, 50.2],
        "label": ["cat", "dog", "cat", "bird", "dog"],
    })
    print(f"Original DataFrame: {df.nrows()} rows, {df.ncols()} cols")

    # 1. CSV round-trip
    print("\n--- CSV Round-trip ---")
    csv_path = "/tmp/scivex_example.csv"
    sv.io.write_csv(df, csv_path)
    print(f"  Written to {csv_path}")

    df_csv = sv.io.read_csv(csv_path)
    print(f"  Read back: {df_csv.nrows()} rows, {df_csv.ncols()} cols")
    print(f"  Columns: {df_csv.column_names()}")

    # 2. JSON round-trip
    print("\n--- JSON Round-trip ---")
    json_path = "/tmp/scivex_example.json"
    sv.io.write_json(df, json_path)
    print(f"  Written to {json_path}")

    df_json = sv.io.read_json(json_path)
    print(f"  Read back: {df_json.nrows()} rows, {df_json.ncols()} cols")
    print(f"  Columns: {df_json.column_names()}")

    # 3. Verify (column() returns a list directly)
    print("\n--- Verification ---")
    orig_vals = df.column("value")
    csv_vals = df_csv.column("value")
    match = all(abs(a - b) < 1e-10 for a, b in zip(orig_vals, csv_vals))
    print(f"  CSV values match: {match}")


if __name__ == "__main__":
    main()
