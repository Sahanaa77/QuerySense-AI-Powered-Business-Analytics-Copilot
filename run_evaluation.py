
from pathlib import Path
import pandas as pd

from evaluation_questions import EVALUATION_QUESTIONS
from sql_validator import validate_sql
from query_executor import execute_query

PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"
RESULTS_FILE = EVALUATION_DIR / "evaluation_results.csv"

REFERENCE_QUERIES = {
    "Which order statuses have highest number of orders?": """
        SELECT order_status, COUNT(*) AS total_orders
        FROM order_analytics
        GROUP BY order_status
        ORDER BY total_orders DESC
    """,
    "Total item revenue by customer state?": """
        SELECT customer_state,
               ROUND(SUM(item_revenue), 2) AS total_revenue
        FROM order_analytics
        GROUP BY customer_state
        ORDER BY total_revenue DESC
    """,
    "Average delivery delay for delivered orders?": """
        SELECT ROUND(AVG(delivery_delay_days), 4) AS avg_delay_days
        FROM order_analytics
        WHERE order_status = 'delivered'
          AND delivery_delay_days IS NOT NULL
    """,
    "Which product categories generate highest revenue?": """
        SELECT product_category,
               ROUND(item_revenue, 2) AS total_revenue
        FROM category_analytics
        ORDER BY total_revenue DESC
        LIMIT 10
    """,
    "Average review score by order status?": """
        SELECT order_status,
               ROUND(AVG(average_review_score), 4) AS avg_review_score
        FROM order_analytics
        WHERE average_review_score IS NOT NULL
        GROUP BY order_status
        ORDER BY order_status
    """,
    "How many orders are there in total?": """
        SELECT COUNT(*) AS total_orders
        FROM order_analytics
    """,
    "How many orders were delivered?": """
        SELECT COUNT(*) AS delivered_orders
        FROM order_analytics
        WHERE order_status = 'delivered'
    """,
    "What is the total payment amount by order status?": """
        SELECT order_status,
               ROUND(SUM(payment_total), 2) AS total_payment
        FROM order_analytics
        GROUP BY order_status
        ORDER BY total_payment DESC
    """,
    "How many orders are there in each customer state?": """
        SELECT customer_state,
               COUNT(*) AS total_orders
        FROM order_analytics
        GROUP BY customer_state
        ORDER BY total_orders DESC
    """,
    "What is the average number of items per order by status?": """
        SELECT order_status,
               ROUND(AVG(item_count), 2) AS avg_items
        FROM order_analytics
        WHERE item_count IS NOT NULL
        GROUP BY order_status
        ORDER BY order_status
    """,
    "What is the average freight cost by customer state?": """
        SELECT customer_state,
               ROUND(AVG(total_freight), 2) AS avg_freight
        FROM order_analytics
        WHERE total_freight IS NOT NULL
        GROUP BY customer_state
        ORDER BY avg_freight DESC
    """,
    "Which customer states have the most unique customers?": """
        SELECT customer_state,
               COUNT(DISTINCT customer_unique_id) AS unique_customers
        FROM order_analytics
        WHERE customer_unique_id IS NOT NULL
        GROUP BY customer_state
        ORDER BY unique_customers DESC
    """,
    "What is the average review score by customer state?": """
        SELECT customer_state,
               ROUND(AVG(average_review_score), 2) AS avg_review_score
        FROM order_analytics
        WHERE average_review_score IS NOT NULL
        GROUP BY customer_state
        ORDER BY avg_review_score DESC
    """,
    "Which order statuses have the highest average delivery delay?": """
        SELECT order_status,
               ROUND(AVG(delivery_delay_days), 2) AS avg_delay_days
        FROM order_analytics
        WHERE delivery_delay_days IS NOT NULL
        GROUP BY order_status
        ORDER BY avg_delay_days DESC
        LIMIT 1
    """,
    "What is the total item revenue by order status?": """
        SELECT order_status,
               ROUND(SUM(item_revenue), 2) AS total_revenue
        FROM order_analytics
        GROUP BY order_status
        ORDER BY total_revenue DESC
    """,
    "What are the top 10 product categories by revenue?": """
        SELECT product_category,
               ROUND(item_revenue, 2) AS total_revenue
        FROM category_analytics
        ORDER BY total_revenue DESC
        LIMIT 10
    """,
    "Which categories have the highest number of items sold?": """
        SELECT product_category,
               item_count AS total_items
        FROM category_analytics
        ORDER BY total_items DESC, product_category ASC
    """,
    "What is the revenue contribution of each product category?": """
        SELECT product_category,
               ROUND(item_revenue, 2) AS total_revenue,
               ROUND(revenue_share_pct, 2) AS revenue_share_pct
        FROM category_analytics
        ORDER BY revenue_share_pct DESC, product_category ASC
    """,
}


def compare_results(actual, expected, expected_columns):
    actual = actual.copy()
    expected = expected.copy()

    actual.columns = [str(c).lower() for c in actual.columns]
    expected.columns = [str(c).lower() for c in expected.columns]

    columns = sorted(str(c).lower() for c in expected_columns)

    if not set(columns).issubset(actual.columns):
        return False, "Actual result is missing expected columns"

    if not set(columns).issubset(expected.columns):
        return False, "Reference file is missing expected columns"

    actual = actual[columns].copy()
    expected = expected[columns].copy()

    if len(actual) != len(expected):
        return False, (
            f"Row count differs: actual={len(actual)}, "
            f"reference={len(expected)}"
        )

    # Identify numeric columns, including columns containing NULL values.
    numeric_columns = []

    for column in columns:
        actual_numeric = pd.to_numeric(
            actual[column], errors="coerce"
        )
        expected_numeric = pd.to_numeric(
            expected[column], errors="coerce"
        )

        actual_valid = actual_numeric.notna() | actual[column].isna()
        expected_valid = (
            expected_numeric.notna() | expected[column].isna()
        )

        if actual_valid.all() and expected_valid.all():
            numeric_columns.append(column)

    # Sort by categorical columns to align corresponding rows.
    sort_columns = [
        column for column in columns
        if column not in numeric_columns
    ]

    if sort_columns:
        actual = actual.sort_values(
            sort_columns,
            kind="mergesort",
            na_position="last",
        ).reset_index(drop=True)

        expected = expected.sort_values(
            sort_columns,
            kind="mergesort",
            na_position="last",
        ).reset_index(drop=True)

    # Compare each column.
    for column in columns:
        if column in numeric_columns:
            actual_numeric = pd.to_numeric(
                actual[column], errors="coerce"
            )
            expected_numeric = pd.to_numeric(
                expected[column], errors="coerce"
            )

            # NULL positions must match.
            if not actual_numeric.isna().equals(
                expected_numeric.isna()
            ):
                return False, f"NULL values differ in column: {column}"

            valid = actual_numeric.notna()

            differences = (
                actual_numeric[valid] - expected_numeric[valid]
            ).abs()

            if not (differences <= 0.02).all():
                return False, (
                    f"Numeric values differ in column: {column}"
                )

        else:
            actual_text = (
                actual[column].fillna("<NULL>").astype(str)
            )
            expected_text = (
                expected[column].fillna("<NULL>").astype(str)
            )

            if not actual_text.equals(expected_text):
                return False, f"Values differ in column: {column}"

    return True, "Results match reference"


def check_expected_top_result(actual, expected_top):
    if actual.empty:
        return False, "Query returned no rows"

    if not expected_top:
        return True, "Skipped - no expected top result configured"

    matching_rows = actual.copy()

    for column, expected_value in expected_top.items():
        if column not in matching_rows.columns:
            return False, f"Missing column: {column}"

        if isinstance(expected_value, str):
            matching_rows = matching_rows[
                matching_rows[column].astype(str) == expected_value
            ]

    if matching_rows.empty:
        return False, "Expected result row was not found"

    row = matching_rows.iloc[0]

    for column, expected_value in expected_top.items():
        actual_value = row[column]

        if isinstance(expected_value, (int, float)):
            if pd.isna(actual_value) or abs(
                float(actual_value) - float(expected_value)
            ) > 0.02:
                return False, (
                    f"{column}: expected {expected_value}, got {actual_value}"
                )

        elif str(actual_value) != str(expected_value):
            return False, (
                f"{column}: expected {expected_value}, got {actual_value}"
            )

    return True, "Expected result row matches"


def main():
    results = []

    print("=" * 65)
    print("QUERYSENSE - LOCAL SQL ACCURACY EVALUATION")
    print("No Gemini API calls will be made.")
    print("=" * 65)

    for index, test_case in enumerate(EVALUATION_QUESTIONS, start=1):
        question = test_case["question"]

        record = {
            "question": question,
            "validation_passed": False,
            "execution_passed": False,
            "columns_passed": False,
            "row_count_passed": False,
            "accuracy_passed": False,
            "top_result_passed": False,
            "status": "FAILED",
            "error": "",
        }

        print(f"\nTest {index}/{len(EVALUATION_QUESTIONS)}")
        print(f"Question: {question}")

        try:
            if question not in REFERENCE_QUERIES:
                raise ValueError("No local reference query configured")

            reference_path = EVALUATION_DIR / test_case["reference_file"]

            if not reference_path.exists():
                raise FileNotFoundError(
                    f"Missing reference file: {reference_path.name}"
                )

            safe_sql = validate_sql(REFERENCE_QUERIES[question])
            record["validation_passed"] = True
            print("SQL validation: PASS")

            actual = execute_query(safe_sql)
            record["execution_passed"] = True
            print("Query execution: PASS")

            expected_columns = {
                str(c).lower() for c in test_case["expected_columns"]
            }
            actual_columns = {
                str(c).lower() for c in actual.columns
            }

            record["columns_passed"] = expected_columns.issubset(
                actual_columns
            )
            print(
                "Expected columns:",
                "PASS" if record["columns_passed"] else "FAIL",
            )

            expected_row_count = test_case.get("expected_row_count")
            record["row_count_passed"] = (
                expected_row_count is None
                or len(actual) == expected_row_count
            )

            print(
                f"Expected row count: "
                f"{'PASS' if record['row_count_passed'] else 'FAIL'}"
            )

            expected = pd.read_csv(reference_path)

            accuracy_passed, message = compare_results(
                actual,
                expected,
                test_case["expected_columns"],
            )

            record["accuracy_passed"] = accuracy_passed

            print(
                f"Reference comparison: "
                f"{'PASS' if accuracy_passed else 'FAIL'} - {message}"
            )

            top_passed, top_message = check_expected_top_result(
                actual,
                test_case.get("expected_top_result", {}),
            )

            record["top_result_passed"] = top_passed

            print(
                f"Top-result check: "
                f"{'PASS' if top_passed else 'FAIL'} - {top_message}"
            )

            checks = [
                "validation_passed",
                "execution_passed",
                "columns_passed",
                "row_count_passed",
                "accuracy_passed",
                "top_result_passed",
            ]

            if all(record[key] for key in checks):
                record["status"] = "PASS"

        except Exception as error:
            record["error"] = str(error)
            print(f"Test error: {error}")

        results.append(record)

    summary = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print(
        summary[
            [
                "validation_passed",
                "execution_passed",
                "columns_passed",
                "row_count_passed",
                "accuracy_passed",
                "top_result_passed",
                "status",
            ]
        ].to_string(index=False)
    )

    passed = (summary["status"] == "PASS").sum()
    total = len(summary)

    print(f"\nPassed: {passed}/{total}")
    print(f"Pass rate: {passed / total * 100:.1f}%")

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_FILE, index=False)

    print(f"Detailed results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
