
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from google import genai

if TYPE_CHECKING:
    from planner_agent import AnalysisPlan

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"

client = (
    genai.Client(api_key=API_KEY, http_options={"timeout": 60000})
    if API_KEY
    else None
)

SCHEMA = """
Table: order_analytics (one row per order)

Columns:
- order_id
- customer_id
- order_status
- order_purchase_timestamp
- order_approved_at
- order_delivered_carrier_date
- order_delivered_customer_date
- order_estimated_delivery_date
- delivery_delay_days
- customer_unique_id
- customer_state
- item_count
- unique_products
- unique_sellers
- item_revenue
- total_freight
- payment_total
- payment_record_count
- payment_methods
- review_count
- average_review_score
- delivery_outcome

Table: category_analytics (one row per translated product category)

Columns:
- product_category
- product_category_name
- item_count
- order_count
- unique_products
- unique_sellers
- item_revenue
- total_freight
- average_item_price
- average_freight
- revenue_share_pct

Table: category_monthly_analytics (one row per product category, purchase_month YYYY-MM, and customer_state)

Columns:
- product_category
- product_category_name
- purchase_month
- customer_state
- order_count
- item_quantity
- item_revenue
- total_freight
"""

PROMPT_TEMPLATE = """
You are QuerySense, an expert SQL generator.

Your task is to convert the user's natural-language question into
a valid DuckDB SQL query using only the available schema.

AVAILABLE DATABASE SCHEMA:
{schema}

STRICT RULES:

1. Use only the tables and columns listed in the schema.
2. Generate only one SELECT statement.
3. Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE or other
   data-modification statements.
4. Never use SELECT *.
5. Use order_analytics for order, status, customer state, delivery, payment,
   review, or order time-trend questions; use category_analytics for overall
   product-category questions; use category_monthly_analytics for product
   category trends by purchase_month or customer_state.
6. Add LIMIT 100 unless the query already contains a LIMIT.
7. For AVG calculations, exclude NULL values using
   WHERE column_name IS NOT NULL.
8. For average delivery delay of delivered orders:
   - Use AVG(delivery_delay_days).
   - Use the alias avg_delay_days.
   - Exclude NULL delivery_delay_days.
   - Filter order_status = 'delivered'.
9. For average number of items per order, always use the alias avg_items.
10. For the number of delivered orders, always use the alias delivered_orders.
11. For total order counts, use the alias total_orders.
12. For total revenue calculations, use the alias total_revenue (from
    item_revenue only; keep freight separate and never add total_freight to
    item_revenue).
13. For total payment calculations, use the alias total_payment.
14. For category items sold from category_analytics, use item_count AS total_items.
15. For category revenue contribution/share from category_analytics, use
    ROUND(revenue_share_pct, 2) AS revenue_share_pct.
16. If the question cannot be answered using the available schema,
    return exactly INVALID.
17. Return SQL only, without Markdown or explanation.

IMPORTANT ALIAS RULES:
- Number of delivered orders: COUNT(order_id) AS delivered_orders.
- Total number of orders: COUNT(order_id) AS total_orders.
- Average delivery delay: AVG(delivery_delay_days) AS avg_delay_days.
- Average items per order: AVG(item_count) AS avg_items.
- Category revenue: ROUND(item_revenue, 2) AS total_revenue (or ROUND(SUM(item_revenue), 2) AS total_revenue).
- Category items sold: item_count AS total_items.
- Category revenue share: ROUND(revenue_share_pct, 2) AS revenue_share_pct.

USER QUESTION:
{question}
"""


def generate_sql(
    question: str,
    plan: "AnalysisPlan | None" = None,
) -> str:
    if plan is not None and not plan.answerable:
        return "INVALID"

    if client is None:
        raise ValueError("GEMINI_API_KEY not found in .env file.")

    prompt = PROMPT_TEMPLATE.format(
        schema=SCHEMA,
        question=question
    )

    if plan is not None:
        plan_json = json.dumps(plan.to_dict(), indent=2)
        prompt = (
            f"{prompt}\n"
            "STRUCTURED ANALYSIS PLAN (use as guidance while obeying all "
            "rules above):\n"
            f"{plan_json}\n"
        )

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
    )

    raw_text = getattr(response, "output_text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("SQL generator returned an empty response.")

    sql = raw_text.strip()

    # Remove Markdown code fences if the model returns them.
    if sql.startswith("```"):
        sql = sql.replace("```sql", "").replace("```", "").strip()

    return sql
