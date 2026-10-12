
from pathlib import Path
import pandas as pd

# Project directories
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(filename):
    """Load a CSV file from the raw data directory."""
    path = RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def save_csv(df, filename):
    """Save a prepared DataFrame to the processed directory."""
    output_path = PROCESSED_DIR / filename
    df.to_csv(output_path, index=False)

    print(
        f"Saved {filename}: "
        f"{len(df):,} rows, {len(df.columns)} columns"
    )


def main():
    print("========== QUERY SENSE DATA PREPARATION ==========\n")

    # 1. Load the main tables
    orders = load_csv("olist_orders_dataset.csv")
    customers = load_csv("olist_customers_dataset.csv")
    order_items = load_csv("olist_order_items_dataset.csv")
    payments = load_csv("olist_order_payments_dataset.csv")
    reviews = load_csv("olist_order_reviews_dataset.csv")
    products = load_csv("olist_products_dataset.csv")
    sellers = load_csv("olist_sellers_dataset.csv")
    translations = load_csv("product_category_name_translation.csv")

    print("Loaded all eight analytical tables.")

    # 2. Convert date columns to proper datetime types
    date_columns = {
        "orders": (
            orders,
            [
                "order_purchase_timestamp",
                "order_approved_at",
                "order_delivered_carrier_date",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
        ),
        "order_items": (
            order_items,
            ["shipping_limit_date"],
        ),
        "reviews": (
            reviews,
            ["review_creation_date", "review_answer_timestamp"],
        ),
    }

    for table_name, (df, columns) in date_columns.items():
        for column in columns:
            df[column] = pd.to_datetime(
                df[column], errors="coerce"
            )

    # 3. Standardize missing product categories
    # Preserve missing categories explicitly rather than dropping products.
    products["product_category_name"] = (
        products["product_category_name"]
        .fillna("unknown")
    )

    # 4. Translate category names into English where available
    products = products.merge(
        translations,
        on="product_category_name",
        how="left",
        validate="many_to_one",
    )

    products["product_category_english"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
    )

    products.drop(
        columns=["product_category_name_english"],
        inplace=True,
    )

    # 5. Create a delivery-delay column
    # Positive = late; negative = early; zero = on time.
    valid_delivery = (
        orders["order_status"].eq("delivered")
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    )

    orders["delivery_delay_days"] = pd.NA

    delay = (
        orders.loc[valid_delivery, "order_delivered_customer_date"]
        - orders.loc[valid_delivery, "order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400

    orders.loc[valid_delivery, "delivery_delay_days"] = delay

    # 6. Remove exact duplicate rows only.
    # Do not deduplicate review IDs: the audit showed they can
    # legitimately appear across different orders.
    tables = {
        "orders": orders,
        "customers": customers,
        "order_items": order_items,
        "order_payments": payments,
        "order_reviews": reviews,
        "products": products,
        "sellers": sellers,
        "category_translation": translations,
    }

    for name, df in tables.items():
        before = len(df)
        df.drop_duplicates(inplace=True)
        removed = before - len(df)

        if removed:
            print(
                f"{name}: removed {removed:,} exact duplicate rows"
            )

    # 7. Save prepared tables
    for name, df in tables.items():
        save_csv(df, f"{name}.csv")

    print("\n========== PREPARATION COMPLETE ==========")
    print(
        "Delivered orders with valid delivery timestamps: "
        f"{valid_delivery.sum():,}"
    )
    print(
        "Orders without a calculated delivery delay: "
        f"{orders['delivery_delay_days'].isna().sum():,}"
    )


if __name__ == "__main__":
    main()
