from pathlib import Path
import duckdb

DATABASE_PATH = Path(__file__).resolve().parent / "querysense.duckdb"

REFERENCE_QUERIES = {
    "Order status counts": """
        SELECT order_status, COUNT(*) AS total_orders
        FROM order_analytics
        GROUP BY order_status
        ORDER BY total_orders DESC
    """,
    "Revenue by customer state": """
        SELECT customer_state,
               ROUND(SUM(item_revenue), 2) AS total_revenue
        FROM order_analytics
        GROUP BY customer_state
        ORDER BY total_revenue DESC
    """,
    "Average delivery delay": """
        SELECT ROUND(AVG(delivery_delay_days), 4) AS avg_delay_days
        FROM order_analytics
        WHERE order_status = 'delivered'
          AND delivery_delay_days IS NOT NULL
    """,
    "Revenue by product category": """
        SELECT COALESCE(p.product_category_english, 'unknown') AS product_category,
               ROUND(SUM(oi.price), 2) AS total_revenue
        FROM order_items AS oi
        JOIN products AS p ON oi.product_id = p.product_id
        GROUP BY p.product_category_english
        ORDER BY total_revenue DESC
        LIMIT 10
    """,
    "Average review score by order status": """
        SELECT order_status,
               ROUND(AVG(average_review_score), 4) AS avg_review_score
        FROM order_analytics
        WHERE average_review_score IS NOT NULL
        GROUP BY order_status
        ORDER BY order_status
    """,
}


def main():
    connection = duckdb.connect(str(DATABASE_PATH), read_only=True)
    all_passed = True

    try:
        for name, sql in REFERENCE_QUERIES.items():
            try:
                result = connection.execute(sql).fetchdf()

                if result.empty:
                    print(f"FAIL: {name} returned no rows")
                    all_passed = False
                else:
                    print(f"PASS: {name} ({len(result)} rows)")
                    print(result.head(3).to_string(index=False))
                    print()

            except Exception as error:
                print(f"FAIL: {name}: {error}")
                all_passed = False

    finally:
        connection.close()

    print("FINAL RESULT:", "ALL REFERENCE QUERIES PASSED" if all_passed else "SOME QUERIES FAILED")


if __name__ == "__main__":
    main()