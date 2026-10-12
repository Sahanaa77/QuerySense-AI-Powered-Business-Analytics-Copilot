
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = DATA_DIR / "order_analytics.csv"


def load_csv(filename):
    return pd.read_csv(DATA_DIR / filename)


def main():
    print("========== BUILD ORDER ANALYTICS ==========\n")

    # 1. Load prepared tables
    orders = load_csv("orders.csv")
    customers = load_csv("customers.csv")
    items = load_csv("order_items.csv")
    payments = load_csv("order_payments.csv")
    reviews = load_csv("order_reviews.csv")

    # 2. Aggregate item-level data to one row per order
    item_summary = (
        items.groupby("order_id", as_index=False)
        .agg(
            item_count=("order_item_id", "count"),
            unique_products=("product_id", "nunique"),
            unique_sellers=("seller_id", "nunique"),
            item_revenue=("price", "sum"),
            total_freight=("freight_value", "sum"),
        )
    )

    # 3. Aggregate payments to one row per order
    payment_summary = (
        payments.groupby("order_id", as_index=False)
        .agg(
            payment_total=("payment_value", "sum"),
            payment_record_count=("payment_sequential", "count"),
            payment_methods=("payment_type", "nunique"),
        )
    )

    # 4. Aggregate reviews to one row per order
    review_summary = (
        reviews.groupby("order_id", as_index=False)
        .agg(
            review_count=("review_id", "count"),
            average_review_score=("review_score", "mean"),
        )
    )

    # 5. Attach customer identifiers
    customer_lookup = customers[
        ["customer_id", "customer_unique_id", "customer_state"]
    ].copy()

    # 6. Join one-row-per-order summaries
    analytics = (
        orders
        .merge(
            customer_lookup,
            on="customer_id",
            how="left",
            validate="many_to_one",
        )
        .merge(
            item_summary,
            on="order_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            payment_summary,
            on="order_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            review_summary,
            on="order_id",
            how="left",
            validate="one_to_one",
        )
    )

    # 7. Calculate a readable delivery outcome
    analytics["delivery_outcome"] = "unknown"

    has_delay = analytics["delivery_delay_days"].notna()

    analytics.loc[
        has_delay & (analytics["delivery_delay_days"] > 0),
        "delivery_outcome",
    ] = "late"

    analytics.loc[
        has_delay & (analytics["delivery_delay_days"] < 0),
        "delivery_outcome",
    ] = "early"

    analytics.loc[
        has_delay & (analytics["delivery_delay_days"] == 0),
        "delivery_outcome",
    ] = "on_time"

    # 8. Save the analytical dataset
    analytics.to_csv(OUTPUT_FILE, index=False)

    # 9. Validate the result
    print(f"Orders in source: {len(orders):,}")
    print(f"Rows in analytics: {len(analytics):,}")
    print(f"Unique order IDs: {analytics['order_id'].nunique():,}")
    print(f"Duplicate order IDs: {analytics['order_id'].duplicated().sum():,}")

    print("\nDelivery outcomes:")
    print(analytics["delivery_outcome"].value_counts().to_string())

    print("\nSaved:", OUTPUT_FILE)
    print("\n========== ANALYTICS BUILD COMPLETE ==========")


if __name__ == "__main__":
    main()
