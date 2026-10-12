
from pathlib import Path
import duckdb

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

# Connect to an in-memory DuckDB database
con = duckdb.connect()

# Load CSV files as temporary views
tables = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

for table, filename in tables.items():
    csv_path = (DATA_DIR / filename).as_posix().replace("'", "''")
    con.execute(
        f"CREATE VIEW {table} AS "
        f"SELECT * FROM read_csv_auto('{csv_path}')"
    )

print("\n========== 1. ROW COUNTS ==========")

for table in tables:
    count = con.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]
    print(f"{table}: {count:,} rows")

print("\n========== 2. MISSING VALUES ==========")

checks = {
    "customers": ["customer_id", "customer_unique_id", "customer_state"],
    "orders": [
        "order_id", "customer_id", "order_status",
        "order_purchase_timestamp", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["order_id", "product_id", "seller_id", "price"],
    "order_payments": ["order_id", "payment_type", "payment_value"],
    "order_reviews": ["review_id", "order_id", "review_score"],
    "products": ["product_id", "product_category_name"],
    "sellers": ["seller_id", "seller_state"],
}

for table, columns in checks.items():
    print(f"\n{table}:")
    for column in columns:
        # Quote identifiers to handle column names safely
        result = con.execute(
            f'SELECT COUNT(*) FROM "{table}" '
            f'WHERE "{column}" IS NULL'
        ).fetchone()[0]
        print(f"  {column}: {result:,} missing")

print("\n========== 3. DUPLICATE KEY CHECKS ==========")

duplicate_checks = {
    "customers": ("customer_id",),
    "orders": ("order_id",),
    "products": ("product_id",),
    "sellers": ("seller_id",),
    "order_reviews": ("review_id",),
    "order_items": ("order_id", "order_item_id"),
    "order_payments": ("order_id", "payment_sequential"),
}

for table, columns in duplicate_checks.items():
    keys = ", ".join(f'"{column}"' for column in columns)
    duplicate_count = con.execute(
        f"""
        SELECT COUNT(*)
        FROM (
            SELECT {keys}
            FROM "{table}"
            GROUP BY {keys}
            HAVING COUNT(*) > 1
        ) AS duplicates
        """
    ).fetchone()[0]

    print(f"{table} ({', '.join(columns)}): "
          f"{duplicate_count:,} duplicated key groups")

print("\n========== 4. BROKEN RELATIONSHIPS ==========")

relationships = [
    ("orders", "customer_id", "customers", "customer_id"),
    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
    ("order_items", "seller_id", "sellers", "seller_id"),
    ("order_payments", "order_id", "orders", "order_id"),
    ("order_reviews", "order_id", "orders", "order_id"),
]

for child, child_key, parent, parent_key in relationships:
    query = f"""
        SELECT COUNT(*)
        FROM "{child}" AS c
        LEFT JOIN "{parent}" AS p
          ON c."{child_key}" = p."{parent_key}"
        WHERE p."{parent_key}" IS NULL
    """

    unmatched = con.execute(query).fetchone()[0]

    print(
        f"{child}.{child_key} -> {parent}.{parent_key}: "
        f"{unmatched:,} unmatched rows"
    )

print("\n========== QUALITY CHECKS COMPLETE ==========")

con.close()
