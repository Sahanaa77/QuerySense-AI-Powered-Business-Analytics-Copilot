
import pandas as pd
from pathlib import Path

from sql_generator import generate_sql
from sql_validator import validate_sql
from query_executor import execute_query


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = PROJECT_DIR / "evaluation" / "unseen_accuracy_results.csv"


# Independently written reference SQL queries.
TEST_CASES = [
    {
        "question": "What percentage of all orders were delivered?",
        "reference_sql": """
            SELECT
                SUM(CASE WHEN order_status = 'delivered' THEN 1 ELSE 0 END)
                * 100.0 / COUNT(order_id) AS delivered_percentage
            FROM order_analytics
        """
    },
    {
        "question": "Which customer state has the highest total freight cost?",
        "reference_sql": """
            SELECT customer_state
            FROM order_analytics
            WHERE total_freight IS NOT NULL
            GROUP BY customer_state
            ORDER BY SUM(total_freight) DESC
            LIMIT 1
        """
    },
    {
        "question": "What is the minimum and maximum review score?",
        "reference_sql": """
            SELECT
                MIN(average_review_score) AS min_review_score,
                MAX(average_review_score) AS max_review_score
            FROM order_analytics
            WHERE average_review_score IS NOT NULL
        """
    },
    {
        "question": "How many orders were cancelled?",
        "reference_sql": """
            SELECT COUNT(order_id) AS total_orders
            FROM order_analytics
            WHERE order_status = 'canceled'
        """
    },
    {
        "question": "What are the top five customer states by total revenue?",
        "reference_sql": """
            SELECT
                customer_state,
                SUM(item_revenue) AS total_revenue
            FROM order_analytics
            GROUP BY customer_state
            ORDER BY total_revenue DESC
            LIMIT 5
        """
    },
    {
        "question": "What is the average payment amount per order?",
        "reference_sql": """
            SELECT AVG(payment_total) AS avg_payment
            FROM order_analytics
            WHERE payment_total IS NOT NULL
        """
    },
    {
        "question": "How many orders have a delivery delay greater than 7 days?",
        "reference_sql": """
            SELECT COUNT(order_id) AS total_orders
            FROM order_analytics
            WHERE delivery_delay_days > 7
        """
    },
    {
        "question": "What percentage of orders received a review?",
        "reference_sql": """
            SELECT
                SUM(CASE WHEN review_count > 0 THEN 1 ELSE 0 END)
                * 100.0 / COUNT(order_id) AS percentage_with_review
            FROM order_analytics
        """
    },
    {
        "question": "Which order status has the highest average payment amount?",
        "reference_sql": """
            SELECT
                order_status,
                AVG(payment_total) AS avg_payment
            FROM order_analytics
            WHERE payment_total IS NOT NULL
            GROUP BY order_status
            ORDER BY avg_payment DESC
        """
    },
    {
        "question": "How many distinct customers are present in the dataset?",
        "reference_sql": """
            SELECT COUNT(DISTINCT customer_unique_id) AS distinct_customers
            FROM order_analytics
        """
    }
]


def compare_results(actual, expected, tolerance=0.02):
    """
    Compare query results by shape and cell values.
    Column aliases are ignored, but values and row order
    must match.
    """

    if actual is None or expected is None:
        return False, "Missing query result"

    if actual.shape != expected.shape:
        return False, (
            f"Shape mismatch: actual {actual.shape}, "
            f"expected {expected.shape}"
        )

    for row_index in range(actual.shape[0]):
        for col_index in range(actual.shape[1]):

            actual_value = actual.iloc[row_index, col_index]
            expected_value = expected.iloc[row_index, col_index]

            if pd.isna(actual_value) and pd.isna(expected_value):
                continue

            if pd.isna(actual_value) or pd.isna(expected_value):
                return False, (
                    f"NULL mismatch at row {row_index}, "
                    f"column {col_index}"
                )

            if isinstance(actual_value, (int, float)) and isinstance(
                expected_value, (int, float)
            ):
                if abs(float(actual_value) - float(expected_value)) > tolerance:
                    return False, (
                        f"Numeric mismatch at row {row_index}, "
                        f"column {col_index}: "
                        f"{actual_value} != {expected_value}"
                    )
            else:
                if str(actual_value) != str(expected_value):
                    return False, (
                        f"Value mismatch at row {row_index}, "
                        f"column {col_index}: "
                        f"{actual_value} != {expected_value}"
                    )

    return True, "Results match"


def run_evaluation():
    results = []

    print("=" * 65)
    print("QUERYSENSE - UNSEEN QUESTION ACCURACY EVALUATION")
    print("=" * 65)
    print(f"Questions: {len(TEST_CASES)}")
    print("Gemini API calls will be made.")

    for index, test in enumerate(TEST_CASES, start=1):
        question = test["question"]
        reference_sql = test["reference_sql"]

        generated_sql = ""
        status = "ERROR"
        details = ""

        print(f"\nTest {index}/{len(TEST_CASES)}")
        print("Question:", question)

        try:
            print("Generating SQL...")
            generated_sql = generate_sql(question)

            if generated_sql.strip().upper() == "INVALID":
                status = "ABSTAINED"
                details = "Question was unexpectedly rejected."

            else:
                validated_sql = validate_sql(generated_sql)

                if not validated_sql:
                    status = "VALIDATION_FAILED"
                    details = "Generated SQL failed validation."

                else:
                    validated_reference_sql = validate_sql(reference_sql)
                    actual_result = execute_query(validated_sql)
                    expected_result = execute_query(validated_reference_sql)

                    passed, details = compare_results(
                        actual_result,
                        expected_result
                    )

                    if passed:
                        status = "PASS"
                    else:
                        status = "ACCURACY_FAILED"

                    print("Generated SQL:")
                    print(generated_sql)

                    print("\nActual result:")
                    print(actual_result)

                    print("\nReference result:")
                    print(expected_result)

        except Exception as error:
            status = "ERROR"
            details = str(error)

        print("\nStatus:", status)
        print("Details:", details)

        results.append({
            "question": question,
            "generated_sql": generated_sql,
            "status": status,
            "details": details
        })

    results_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)

    passed_count = (results_df["status"] == "PASS").sum()
    total_count = len(results_df)
    accuracy = (passed_count / total_count) * 100

    print("\n" + "=" * 65)
    print("UNSEEN QUESTION ACCURACY SUMMARY")
    print("=" * 65)

    print(results_df[["question", "status"]].to_string(index=False))

    print(f"\nPassed: {passed_count}/{total_count}")
    print(f"Accuracy: {accuracy:.1f}%")
    print("\nReport saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    run_evaluation()
