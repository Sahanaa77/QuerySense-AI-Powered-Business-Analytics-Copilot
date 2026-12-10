
from pathlib import Path

import duckdb

DATABASE_PATH = Path(__file__).resolve().parent / "querysense.duckdb"


def run_test(name, actual, expected):
    if actual == expected:
        print(f"PASS: {name} | Actual: {actual}")
    else:
        print(
            f"FAIL: {name} | "
            f"Expected: {expected}, Actual: {actual}"
        )


def main():
    connection = duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    )

    try:
        # Test 1: Total number of orders
        total_orders = connection.execute(
            "SELECT COUNT(*) FROM order_analytics"
        ).fetchone()[0]

        run_test(
            "Total orders",
            total_orders,
            99441,
        )

        # Test 2: Number of delivered orders
        delivered_orders = connection.execute(
            """
            SELECT COUNT(*)
            FROM order_analytics
            WHERE order_status = 'delivered'
            """
        ).fetchone()[0]

        run_test(
            "Delivered orders",
            delivered_orders,
            96478,
        )

        # Test 3: Order status counts add up to the total
        status_total = connection.execute(
            """
            SELECT SUM(status_count)
            FROM (
                SELECT COUNT(*) AS status_count
                FROM order_analytics
                GROUP BY order_status
            ) AS status_counts
            """
        ).fetchone()[0]

        run_test(
            "Status counts sum to total orders",
            status_total,
            99441,
        )

        # Test 4: Average delivery delay for delivered orders
        avg_delay = connection.execute(
            """
            SELECT AVG(delivery_delay_days)
            FROM order_analytics
            WHERE order_status = 'delivered'
              AND delivery_delay_days IS NOT NULL
            """
        ).fetchone()[0]

        expected_avg_delay = -11.1781
        tolerance = 0.001

        if (
            avg_delay is not None
            and abs(avg_delay - expected_avg_delay) < tolerance
        ):
            print(
                "PASS: Average delivery delay | "
                f"Actual: {avg_delay:.4f} days"
            )
        else:
            print(
                "FAIL: Average delivery delay | "
                f"Expected approximately {expected_avg_delay}, "
                f"Actual: {avg_delay}"
            )

        # Test 5: No duplicate order IDs in the analytics table
        duplicate_orders = connection.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT order_id
                FROM order_analytics
                GROUP BY order_id
                HAVING COUNT(*) > 1
            ) AS duplicates
            """
        ).fetchone()[0]

        run_test(
            "Duplicate order IDs",
            duplicate_orders,
            0,
        )

    finally:
        connection.close()


if __name__ == "__main__":
    main()
