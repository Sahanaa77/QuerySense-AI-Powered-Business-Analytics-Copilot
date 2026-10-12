
# QuerySense — Olist Data Dictionary

## 1. Dataset Overview

Source: Olist Brazilian E-Commerce Public Dataset

The dataset contains e-commerce orders, customers, products,
payments, reviews, sellers, and geographic information.

All nine CSV files were inspected using inspect_data.py.

## 2. Tables and Their Purposes

| Table | Purpose | Important Columns |
|---|---|---|
| customers | Customer identifiers and location | customer_id, customer_unique_id, customer_state |
| orders | Order status and timestamps | order_id, customer_id, order_status |
| order_items | Products purchased in each order | order_id, order_item_id, product_id, seller_id, price, freight_value |
| order_payments | Payment details | order_id, payment_sequential, payment_type, payment_value |
| order_reviews | Customer review scores and comments | review_id, order_id, review_score |
| products | Product details and categories | product_id, product_category_name |
| sellers | Seller identifiers and location | seller_id, seller_state |
| geolocation | Geographic coordinates by ZIP prefix | geolocation_zip_code_prefix, geolocation_lat, geolocation_lng |
| category_translation | Portuguese-to-English category names | product_category_name, product_category_name_english |

## 3. Important Table Relationships

1. customers.customer_id → orders.customer_id
2. orders.order_id → order_items.order_id
3. orders.order_id → order_payments.order_id
4. orders.order_id → order_reviews.order_id
5. order_items.product_id → products.product_id
6. order_items.seller_id → sellers.seller_id
7. products.product_category_name → category_translation.product_category_name

The geolocation table can be associated with customer or seller
ZIP prefixes, but a ZIP prefix may have multiple coordinate rows.
It must not be assumed to be a unique key.

## 4. Important Analytical Decisions

- Use customer_unique_id to identify repeat customers.
- One order may contain multiple order items.
- One order may have multiple payment records.
- Aggregate data at the correct level before joining tables
  to avoid double-counting.
- Use delivered orders with valid delivery timestamps when
  calculating actual delivery delays.
- Delivery delay in days = actual delivery timestamp minus
  estimated delivery timestamp.
- A positive delivery delay means the order arrived late.
- Missing values must be investigated before deciding how to
  handle them.
- Product category names can be translated using the translation
  table where a matching category exists.

## 5. Initial Data Inspection

The inspection script reported:

- Customers: 99,441 rows
- Orders: 99,441 rows
- Order items: 112,650 rows
- Payments: 103,886 rows
- Reviews: 99,224 rows
- Products: 32,951 rows
- Sellers: 3,095 rows
- Geolocation: 1,000,163 rows
- Category translations: 71 rows

These counts describe the inspected CSV files. They do not
guarantee that every key is unique or that all relationships
are complete.

## 6. Next Data Quality Checks

- Check missing values in important columns.
- Check uniqueness of expected keys.
- Check whether foreign keys match existing records.
- Inspect order statuses and date completeness.
- Verify joins before calculating business metrics.
