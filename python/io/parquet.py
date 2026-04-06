"""IO operations with pyscivex: CSV and JSON."""
import pyscivex as sv
import os
import tempfile

tmp_dir = tempfile.mkdtemp(prefix="scivex_io_")

# Create a DataFrame
df = sv.DataFrame({
    "name": ["Alice", "Bob", "Charlie", "Diana"],
    "age": [30, 25, 35, 28],
    "score": [92.5, 88.0, 95.3, 91.7],
})
print(f"DataFrame: {df.nrows()} rows x {df.ncols()} cols")
print(df)

# Write CSV
csv_path = os.path.join(tmp_dir, "data.csv")
sv.io.write_csv(df, csv_path)
print(f"\nWrote CSV to {csv_path}")

# Read CSV back
df2 = sv.io.read_csv(csv_path)
print(f"Read CSV: {df2.nrows()} rows x {df2.ncols()} cols")

# Write JSON
json_path = os.path.join(tmp_dir, "data.json")
sv.io.write_json(df, json_path)
print(f"\nWrote JSON to {json_path}")

# Read JSON back
df3 = sv.io.read_json(json_path)
print(f"Read JSON: {df3.nrows()} rows x {df3.ncols()} cols")

# Cleanup
for f in os.listdir(tmp_dir):
    os.remove(os.path.join(tmp_dir, f))
os.rmdir(tmp_dir)
print("\nCleaned up temp files")
