
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

print("========== VERIFY PREPARED DATA ==========\n")

# 1. Verify all eight files exist and can be read
for path in sorted(DATA_DIR.glob("*.csv")):
    df = pd.read_csv(path)
    print(f"{path.name}: {len(df):,} rows, {len(df.columns)} columns")

# 2. Verify delivery-delay calculations
orders = pd.read_csv(
    DATA_DIR / "orders.csv",
    parse_dates=[
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
)

valid = (
    orders["order_status"].eq("delivered")
    & orders["order_delivered_customer_date"].notna()
    & orders["order_estimated_delivery_date"].notna()
)

expected_delay = (
    orders.loc[valid, "order_delivered_customer_date"]
    - orders.loc[valid, "order_estimated_delivery_date"]
).dt.total_seconds() / 86400

stored_delay = pd.to_numeric(
    orders.loc[valid, "delivery_delay_days"],
    errors="coerce",
)

print("\n========== DELIVERY DELAY VALIDATION ==========")
print(f"Eligible delivered orders: {valid.sum():,}")
print(f"Calculated delay values: {stored_delay.notna().sum():,}")
print(f"Missing delay values among eligible orders: {stored_delay.isna().sum():,}")

if stored_delay.notna().all():
    matches = (
        (expected_delay - stored_delay).abs() < 0.000001
    ).all()
    print(f"Stored delays match recalculation: {matches}")

# 3. Verify missing category handling
products = pd.read_csv(DATA_DIR / "products.csv")

print("\n========== PRODUCT CATEGORY VALIDATION ==========")
print(
    "Products labeled unknown:",
    (products["product_category_name"] == "unknown").sum(),
)
print(
    "Missing English-friendly categories:",
    products["product_category_english"].isna().sum(),
)

# 4. Confirm order IDs remain unique
print("\n========== KEY VALIDATION ==========")
print("Duplicate order IDs:", orders["order_id"].duplicated().sum())

print("\nVerification complete.")
