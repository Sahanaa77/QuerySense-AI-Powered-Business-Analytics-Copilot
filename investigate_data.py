
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

con = duckdb.connect()

files = {
    "orders": "olist_orders_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
}

for table, filename in files.items():
    path = (DATA_DIR / filename).as_posix().replace("'", "''")
    con.execute(
        f"CREATE VIEW {table} AS "
        f"SELECT * FROM read_csv_auto('{path}')"
    )

print("\n========== 1. ORDER STATUS COUNTS ==========")

print(
    con.execute("""
        SELECT order_status, COUNT(*) AS total_orders
        FROM orders
        GROUP BY order_status
        ORDER BY total_orders DESC
    """).df().to_string(index=False)
)

print("\n========== 2. MISSING DELIVERY DATES BY STATUS ==========")

print(
    con.execute("""
        SELECT
            order_status,
            COUNT(*) AS total_orders,
            SUM(
                CASE
                    WHEN order_delivered_customer_date IS NULL
                    THEN 1 ELSE 0
                END
            ) AS missing_delivery_dates
        FROM orders
        GROUP BY order_status
        ORDER BY total_orders DESC
    """).df().to_string(index=False)
)

print("\n========== 3. REPEATED REVIEW IDS ==========")

print(
    con.execute("""
        SELECT
            review_id,
            COUNT(*) AS occurrences,
            COUNT(DISTINCT order_id) AS distinct_orders
        FROM order_reviews
        GROUP BY review_id
        HAVING COUNT(*) > 1
        ORDER BY occurrences DESC
        LIMIT 10
    """).df().to_string(index=False)
)

print("\n========== 4. REPEATED REVIEW ID SUMMARY ==========")

print(
    con.execute("""
        SELECT
            COUNT(*) AS repeated_id_groups,
            SUM(occurrences) AS rows_in_repeated_groups,
            SUM(occurrences - 1) AS extra_rows_beyond_one_per_id
        FROM (
            SELECT review_id, COUNT(*) AS occurrences
            FROM order_reviews
            GROUP BY review_id
            HAVING COUNT(*) > 1
        ) AS repeated
    """).df().to_string(index=False)
)

con.close()
