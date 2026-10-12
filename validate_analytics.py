
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

analytics = pd.read_csv(DATA_DIR / "order_analytics.csv")
items = pd.read_csv(DATA_DIR / "order_items.csv")
payments = pd.read_csv(DATA_DIR / "order_payments.csv")
reviews = pd.read_csv(DATA_DIR / "order_reviews.csv")

print("========== ANALYTICS VALIDATION ==========")

# 1. Check row and key integrity
print("\n1. ORDER INTEGRITY")
print("Analytics rows:", len(analytics))
print("Unique order IDs:", analytics["order_id"].nunique())
print("Duplicate order IDs:", analytics["order_id"].duplicated().sum())

# 2. Check item revenue against the source
source_item_revenue = items["price"].sum()
analytics_item_revenue = analytics["item_revenue"].sum()

print("\n2. ITEM REVENUE")
print(f"Source item revenue:    {source_item_revenue:,.2f}")
print(f"Analytics item revenue: {analytics_item_revenue:,.2f}")
print(
    "Revenue totals match:",
    abs(source_item_revenue - analytics_item_revenue) < 0.01,
)

# 3. Check payment totals independently
source_payment_total = payments["payment_value"].sum()
analytics_payment_total = analytics["payment_total"].sum()

print("\n3. PAYMENT TOTAL")
print(f"Source payments:    {source_payment_total:,.2f}")
print(f"Analytics payments: {analytics_payment_total:,.2f}")
print(
    "Payment totals match:",
    abs(source_payment_total - analytics_payment_total) < 0.01,
)

# 4. Check review records independently
print("\n4. REVIEW RECORDS")
print("Source review rows:", len(reviews))
print("Source orders with reviews:", reviews["order_id"].nunique())
print("Analytics orders with reviews:", analytics["review_count"].notna().sum())

# 5. Check delivery outcomes
print("\n5. DELIVERY OUTCOMES")
print(analytics["delivery_outcome"].value_counts(dropna=False).to_string())

# 6. Show key summary metrics
print("\n6. BASIC BUSINESS METRICS")
print("Orders:", len(analytics))
print("Customers:", analytics["customer_unique_id"].nunique())
print("Item revenue:", f"{analytics['item_revenue'].sum():,.2f}")
print("Freight total:", f"{analytics['total_freight'].sum():,.2f}")
print("Payment total:", f"{analytics['payment_total'].sum():,.2f}")
print(
    "Average review score:",
    f"{analytics['average_review_score'].mean():.2f}",
)

print("\n========== VALIDATION COMPLETE ==========")
