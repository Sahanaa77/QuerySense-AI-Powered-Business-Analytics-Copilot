
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = DATA_DIR / "order_analytics.csv"
CATEGORY_OUTPUT_FILE = DATA_DIR / "category_analytics.csv"
CATEGORY_MONTHLY_OUTPUT_FILE = DATA_DIR / "category_monthly_analytics.csv"


def load_csv(filename):
    return pd.read_csv(DATA_DIR / filename)


def build_category_analytics(items: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Aggregate item-level sales to one row per translated product category."""
    product_lookup = products[
        ["product_id", "product_category_name", "product_category_english"]
    ].copy()

    product_lookup["product_category_name"] = (
        product_lookup["product_category_name"].fillna("unknown")
    )
    product_lookup["product_category"] = (
        product_lookup["product_category_english"]
        .fillna(product_lookup["product_category_name"])
        .fillna("unknown")
    )

    merged = items.merge(
        product_lookup[["product_id", "product_category", "product_category_name"]],
        on="product_id",
        how="left",
        validate="many_to_one",
    )

    merged["product_category_name"] = merged["product_category_name"].fillna(
        "unknown"
    )
    merged["product_category"] = merged["product_category"].fillna("unknown")

    category_analytics = (
        merged.groupby("product_category", as_index=False)
        .agg(
            product_category_name=("product_category_name", "first"),
            item_count=("order_item_id", "count"),
            order_count=("order_id", "nunique"),
            unique_products=("product_id", "nunique"),
            unique_sellers=("seller_id", "nunique"),
            item_revenue=("price", "sum"),
            total_freight=("freight_value", "sum"),
            average_item_price=("price", "mean"),
            average_freight=("freight_value", "mean"),
        )
    )

    total_revenue = float(category_analytics["item_revenue"].sum())
    if total_revenue > 0:
        category_analytics["revenue_share_pct"] = (
            category_analytics["item_revenue"] / total_revenue
        ) * 100.0
    else:
        category_analytics["revenue_share_pct"] = 0.0

    category_analytics = category_analytics.sort_values(
        by=["item_revenue", "product_category"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    return category_analytics


def build_category_monthly_analytics(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    items: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate item-level sales by product category, purchase month, and customer state."""
    order_lookup = orders[["order_id", "customer_id", "order_purchase_timestamp"]].copy()
    order_lookup["purchase_month"] = (
        pd.to_datetime(order_lookup["order_purchase_timestamp"], errors="coerce")
        .dt.to_period("M")
        .astype(str)
    )
    order_lookup.loc[order_lookup["purchase_month"] == "NaT", "purchase_month"] = "unknown"

    customer_lookup = customers[["customer_id", "customer_state"]].copy()
    customer_lookup["customer_state"] = customer_lookup["customer_state"].fillna("unknown")

    order_geo = order_lookup.merge(
        customer_lookup,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    order_geo["customer_state"] = order_geo["customer_state"].fillna("unknown")

    product_lookup = products[
        ["product_id", "product_category_name", "product_category_english"]
    ].copy()
    product_lookup["product_category_name"] = (
        product_lookup["product_category_name"].fillna("unknown")
    )
    product_lookup["product_category"] = (
        product_lookup["product_category_english"]
        .fillna(product_lookup["product_category_name"])
        .fillna("unknown")
    )

    merged = (
        items.merge(
            order_geo[["order_id", "purchase_month", "customer_state"]],
            on="order_id",
            how="left",
            validate="many_to_one",
        )
        .merge(
            product_lookup[["product_id", "product_category", "product_category_name"]],
            on="product_id",
            how="left",
            validate="many_to_one",
        )
    )
    merged["purchase_month"] = merged["purchase_month"].fillna("unknown")
    merged["customer_state"] = merged["customer_state"].fillna("unknown")
    merged["product_category_name"] = merged["product_category_name"].fillna("unknown")
    merged["product_category"] = merged["product_category"].fillna("unknown")

    monthly_cat = (
        merged.groupby(
            ["product_category", "purchase_month", "customer_state"],
            as_index=False,
        )
        .agg(
            product_category_name=("product_category_name", "first"),
            order_count=("order_id", "nunique"),
            item_quantity=("order_item_id", "count"),
            item_revenue=("price", "sum"),
            total_freight=("freight_value", "sum"),
        )
        .sort_values(
            by=["purchase_month", "item_revenue", "product_category", "customer_state"],
            ascending=[True, False, True, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    return monthly_cat


def main():
    print("========== BUILD ORDER ANALYTICS ==========\n")

    # 1. Load prepared tables
    orders = load_csv("orders.csv")
    customers = load_csv("customers.csv")
    items = load_csv("order_items.csv")
    payments = load_csv("order_payments.csv")
    reviews = load_csv("order_reviews.csv")
    products = load_csv("products.csv")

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

    # 10. Build and validate category-level analytics
    category_analytics = build_category_analytics(items, products)
    category_analytics.to_csv(CATEGORY_OUTPUT_FILE, index=False)

    print(f"\nCategory rows: {len(category_analytics):,}")
    print(
        "Duplicate categories: "
        f"{category_analytics['product_category'].duplicated().sum():,}"
    )
    print(
        "Category item revenue matches order_items: "
        f"{abs(category_analytics['item_revenue'].sum() - items['price'].sum()) < 0.01}"
    )
    print(
        "Category freight matches order_items: "
        f"{abs(category_analytics['total_freight'].sum() - items['freight_value'].sum()) < 0.01}"
    )
    print("Saved:", CATEGORY_OUTPUT_FILE)

    # 11. Build and validate monthly category-by-state analytics
    category_monthly = build_category_monthly_analytics(
        orders, customers, items, products
    )
    category_monthly.to_csv(CATEGORY_MONTHLY_OUTPUT_FILE, index=False)
    print(f"\nCategory monthly rows: {len(category_monthly):,}")
    print(
        "Category monthly revenue matches category_analytics: "
        f"{abs(category_monthly['item_revenue'].sum() - category_analytics['item_revenue'].sum()) < 0.01}"
    )
    print(
        "Category monthly item_quantity matches category_analytics item_count: "
        f"{int(category_monthly['item_quantity'].sum()) == int(category_analytics['item_count'].sum())}"
    )
    print("Saved:", CATEGORY_MONTHLY_OUTPUT_FILE)
    print("\n========== ANALYTICS BUILD COMPLETE ==========")


if __name__ == "__main__":
    main()
