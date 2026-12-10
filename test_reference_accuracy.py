
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"

def check_equal(actual, expected, description):
    passed = actual == expected
    print(f"{'PASS' if passed else 'FAIL'}: {description}")
    if not passed:
        print(f"  Expected: {expected}")
        print(f"  Actual:   {actual}")
    return passed

def main():
    all_passed = True

    # 1. Order counts must sum to the full dataset.
    df = pd.read_csv(EVALUATION_DIR / "order_status_counts.csv")
    all_passed &= check_equal(
        int(df["total_orders"].sum()),
        99441,
        "Order-status counts sum to 99,441"
    )

    # 2. Revenue by state: 27 states and correct leading state.
    df = pd.read_csv(EVALUATION_DIR / "revenue_by_customer_state.csv")
    all_passed &= check_equal(
        len(df), 27, "Revenue reference contains 27 states"
    )
    all_passed &= check_equal(
        df.iloc[0]["customer_state"], "SP",
        "SP is the highest-revenue state"
    )
    all_passed &= check_equal(
        round(float(df.iloc[0]["total_revenue"]), 2),
        5202955.05,
        "SP revenue matches the reference"
    )

    # 3. Average delivery delay.
    df = pd.read_csv(EVALUATION_DIR / "average_delivery_delay.csv")
    actual_delay = float(df.iloc[0]["avg_delay_days"])
    all_passed &= check_equal(
        round(actual_delay, 4), -11.1781,
        "Average delivery delay matches the reference"
    )

    # 4. Top product category.
    df = pd.read_csv(EVALUATION_DIR / "revenue_by_product_category.csv")
    all_passed &= check_equal(
        df.iloc[0]["product_category"], "health_beauty",
        "Health and beauty is the top-revenue category"
    )
    all_passed &= check_equal(
        round(float(df.iloc[0]["total_revenue"]), 2),
        1258681.34,
        "Top-category revenue matches the reference"
    )

    # 5. Delivered-order average review score.
    df = pd.read_csv(
        EVALUATION_DIR / "average_review_score_by_order_status.csv"
    )
    delivered = df[df["order_status"] == "delivered"]

    passed = (
        not delivered.empty
        and round(float(delivered.iloc[0]["avg_review_score"]), 4) == 4.1562
    )
    all_passed &= check_equal(
        passed, True,
        "Delivered-order average review score matches the reference"
    )

    print(
        "\nFINAL RESULT:",
        "ALL REFERENCE ACCURACY CHECKS PASSED"
        if all_passed else "SOME CHECKS FAILED"
    )

if __name__ == "__main__":
    main()
