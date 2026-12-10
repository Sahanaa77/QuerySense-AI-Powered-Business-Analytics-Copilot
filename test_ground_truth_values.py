from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"

def check(condition, description):
    status = "PASS" if condition else "FAIL"
    print(f"{status}: {description}")
    return condition

def main():
    all_passed = True

    # 1. Verify total order count from the status-count reference file.
    status_file = EVALUATION_DIR / "order_status_counts.csv"

    if status_file.exists():
        df = pd.read_csv(status_file)
        total_orders = pd.to_numeric(
            df["total_orders"], errors="coerce"
        ).sum()

        all_passed &= check(
            total_orders == 99441,
            f"Total order count is 99,441 (actual: {total_orders})"
        )
    else:
        print("SKIP: order_status_counts.csv not found")
        print("We will verify this check using the database instead.")

    # 2. Verify the average delivery delay.
    delay_file = EVALUATION_DIR / "average_delivery_delay.csv"

    if delay_file.exists():
        df = pd.read_csv(delay_file)
        actual = float(df["avg_delay_days"].iloc[0])

        all_passed &= check(
            abs(actual - (-11.1781)) < 0.001,
            f"Average delivery delay matches reference (actual: {actual})"
        )

    # 3. Verify product category revenue reference values.
    category_file = EVALUATION_DIR / "revenue_by_product_category.csv"

    if category_file.exists():
        df = pd.read_csv(category_file)
        expected = {
            "health_beauty": 1258681.34,
            "watches_gifts": 1205005.68,
            "bed_bath_table": 1036988.68,
        }

        for category, expected_revenue in expected.items():
            matching = df[df["product_category"] == category]

            passed = (
                not matching.empty
                and abs(
                    float(matching["total_revenue"].iloc[0])
                    - expected_revenue
                ) < 0.02
            )

            all_passed &= check(
                passed,
                f"{category} revenue matches reference"
            )

    # 4. Verify delivered-order average review score.
    review_file = EVALUATION_DIR / "average_review_score_by_order_status.csv"

    if review_file.exists():
        df = pd.read_csv(review_file)
        matching = df[df["order_status"] == "delivered"]

        passed = (
            not matching.empty
            and abs(
                float(matching["avg_review_score"].iloc[0]) - 4.1562
            ) < 0.001
        )

        all_passed &= check(
            passed,
            "Delivered-order average review score matches reference"
        )

        
    # 5. Verify total order count directly from DuckDB.
    import duckdb

    database_path = PROJECT_DIR / "querysense.duckdb"
    connection = duckdb.connect(str(database_path), read_only=True)

    try:
        actual_total = connection.execute(
            "SELECT COUNT(*) FROM order_analytics"
        ).fetchone()[0]

        all_passed &= check(
            actual_total == 99441,
            f"Database contains 99,441 orders (actual: {actual_total})"
        )
    finally:
        connection.close()


    print("\nFINAL RESULT:", "ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED")

if __name__ == "__main__":
    main()
