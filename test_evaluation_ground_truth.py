
from pathlib import Path

import duckdb
from evaluation_ground_truth import GROUND_TRUTH

DATABASE_PATH = Path(__file__).resolve().parent / "querysense.duckdb"


def main():
    expected = GROUND_TRUTH["order_status_counts"]

    connection = duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    )

    try:
        rows = connection.execute(
            """
            SELECT order_status, COUNT(*) AS total_orders
            FROM order_analytics
            GROUP BY order_status
            """
        ).fetchall()

        actual = dict(rows)

        print("Order Status Ground-Truth Evaluation")
        print("-" * 40)

        all_passed = True

        for status, expected_count in expected.items():
            actual_count = actual.get(status)

            if actual_count == expected_count:
                print(f"PASS: {status} = {actual_count}")
            else:
                print(
                    f"FAIL: {status} | Expected: {expected_count}, "
                    f"Actual: {actual_count}"
                )
                all_passed = False

        unexpected_statuses = set(actual) - set(expected)

        if unexpected_statuses:
            print(f"FAIL: Unexpected statuses: {unexpected_statuses}")
            all_passed = False

        print("-" * 40)
        print("RESULT:", "ALL TESTS PASSED" if all_passed else "TESTS FAILED")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
