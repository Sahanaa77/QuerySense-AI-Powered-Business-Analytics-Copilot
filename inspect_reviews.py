
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent
csv_path = (
    BASE_DIR / "data" / "raw" / "olist_order_reviews_dataset.csv"
).as_posix().replace("'", "''")

con = duckdb.connect()

con.execute(f"""
    CREATE VIEW reviews AS
    SELECT * FROM read_csv_auto('{csv_path}')
""")

print("\n========== 1. SAMPLE REPEATED REVIEW IDs ==========")

print(con.execute("""
    SELECT
        review_id,
        order_id,
        review_score,
        review_comment_title,
        review_comment_message,
        review_creation_date
    FROM reviews
    WHERE review_id IN (
        SELECT review_id
        FROM reviews
        GROUP BY review_id
        HAVING COUNT(*) > 1
        LIMIT 5
    )
    ORDER BY review_id, order_id
""").df().to_string(index=False))

print("\n========== 2. REVIEW SCORE DISTRIBUTION ==========")

print(con.execute("""
    SELECT review_score, COUNT(*) AS total
    FROM reviews
    GROUP BY review_score
    ORDER BY review_score
""").df().to_string(index=False))

print("\n========== 3. DUPLICATE REVIEW ROWS ==========")

print(con.execute("""
    SELECT COUNT(*) AS exact_duplicate_groups
    FROM (
        SELECT
            review_id,
            order_id,
            review_score,
            review_comment_title,
            review_comment_message,
            review_creation_date,
            review_answer_timestamp
        FROM reviews
        GROUP BY ALL
        HAVING COUNT(*) > 1
    ) AS duplicate_rows
""").df().to_string(index=False))

con.close()
