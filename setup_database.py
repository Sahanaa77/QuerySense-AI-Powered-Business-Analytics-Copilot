
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
DB_PATH = BASE_DIR / "querysense.duckdb"

con = duckdb.connect(str(DB_PATH))

tables = [
    "orders",
    "customers",
    "order_items",
    "order_payments",
    "order_reviews",
    "products",
    "sellers",
    "category_translation",
    "order_analytics",
    "category_analytics",
    "category_monthly_analytics",
]

for table in tables:
    csv_path = (DATA_DIR / f"{table}.csv").as_posix()
    csv_path = csv_path.replace("'", "''")

    con.execute(f"""
        CREATE OR REPLACE TABLE "{table}" AS
        SELECT *
        FROM read_csv_auto('{csv_path}')
    """)

    count = con.execute(
        f'SELECT COUNT(*) FROM "{table}"'
    ).fetchone()[0]

    print(f"{table}: {count:,} rows loaded")

con.close()

print(f"\nDatabase created at: {DB_PATH}")
print("Database setup complete!")
