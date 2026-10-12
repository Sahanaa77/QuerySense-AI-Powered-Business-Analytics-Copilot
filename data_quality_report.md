# QuerySense — Data Quality Report

## 1. Dataset Integrity

- Inspected the eight primary analytical tables.
- Verified expected row counts against the initial inspection.
- Checked primary and composite keys for duplicates.
- Checked six foreign-key relationships; all had zero unmatched rows.

## 2. Missing Values

- **Delivery timestamps:** 2,965 orders lack an actual delivery timestamp. Most are not marked as delivered. Eight delivered orders also lack this timestamp.
- **Product categories:** 610 products have a missing category.
- Missing values will be handled according to the analytical task rather than deleting entire records.

## 3. Review Records

- Total review records: 99,224.
- Repeated review ID groups: 789.
- Rows in repeated-ID groups: 1,603.
- Extra rows beyond one per repeated ID group: 814.
- Exact duplicate groups across the seven inspected review fields: 0.
- Repeated review IDs occur across different orders in the inspected examples.

**Decision:** Preserve review records until a suitable review-level key and aggregation strategy are established. Do not assume `review_id` alone uniquely identifies a row.

## 4. Review Score Distribution

| Score | Records |
|---:|---:|
| 1 | 11,424 |
| 2 | 3,151 |
| 3 | 8,179 |
| 4 | 19,142 |
| 5 | 57,328 |

Five-star reviews are the most common score in the dataset.

## 5. Analytical Rules

- Calculate delivery delays only for delivered orders with valid actual and estimated delivery timestamps.
- Retain products with missing categories and label them as Unknown in category-based reports where appropriate.
- Aggregate order items and payments carefully to prevent inflated totals from one-to-many joins.
- Avoid deleting records without evidence that they are invalid.
- Distinguish observed associations from causal explanations.

## 6. Remaining Work

- Investigate other missing values and date consistency.
- Define reliable metrics and aggregation rules.
- Build analytical tables and validate SQL results before using them in QuerySense.
