"""GroupBy and Join with pyscivex."""
import pyscivex as sv


def main():
    print("=== GroupBy & Join ===\n")

    # 1. GroupBy
    print("--- GroupBy ---")
    sales = sv.DataFrame({
        "region": ["East", "West", "East", "West", "East", "West"],
        "product": ["A", "A", "B", "B", "A", "B"],
        "revenue": [100.0, 150.0, 200.0, 120.0, 180.0, 90.0],
        "units": [10, 15, 20, 12, 18, 9],
    })
    print(f"  Sales table: {sales.nrows()} rows")

    by_region = sales.groupby(["region"])
    region_sum = by_region.sum()
    print(f"  Revenue by region (sum): {region_sum.nrows()} groups")

    region_mean = by_region.mean()
    print(f"  Revenue by region (mean): {region_mean.nrows()} groups")

    region_count = by_region.count()
    print(f"  Count by region: {region_count.nrows()} groups")

    # 2. Join
    print("\n--- Join ---")
    employees = sv.DataFrame({
        "emp_id": [1, 2, 3, 4],
        "name": ["Alice", "Bob", "Charlie", "Diana"],
        "dept_id": [10, 20, 10, 30],
    })

    departments = sv.DataFrame({
        "dept_id": [10, 20, 40],
        "dept_name": ["Engineering", "Marketing", "Sales"],
    })

    print(f"  Employees: {employees.nrows()} rows")
    print(f"  Departments: {departments.nrows()} rows")

    joined = employees.join(departments, ["dept_id"], "inner")
    print(f"  Inner join result: {joined.nrows()} rows, {joined.ncols()} cols")
    print(f"  Columns: {joined.column_names()}")


if __name__ == "__main__":
    main()
