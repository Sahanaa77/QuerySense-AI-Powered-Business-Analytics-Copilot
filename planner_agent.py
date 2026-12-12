from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
from google import genai

from sql_validator import ALLOWED_TABLE_COLUMNS, MAX_RESULT_ROWS


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"

client = (
    genai.Client(api_key=API_KEY, http_options={"timeout": 60000})
    if API_KEY
    else None
)

EXPOSED_TABLE = "order_analytics"
EXPOSED_TABLES = ("order_analytics", "category_analytics", "category_monthly_analytics")
EXPOSED_TABLE_COLUMNS = {
    table: frozenset(ALLOWED_TABLE_COLUMNS[table])
    for table in EXPOSED_TABLES
}
EXPOSED_COLUMNS = frozenset().union(*EXPOSED_TABLE_COLUMNS.values())
MAX_RESULT_LIMIT = MAX_RESULT_ROWS

ALLOWED_AGGREGATIONS = frozenset({
    "none",
    "count",
    "count_distinct",
    "sum",
    "avg",
    "min",
    "max",
    "mixed",
})
ALLOWED_SORT_DIRECTIONS = frozenset({"asc", "desc"})
ALLOWED_FILTER_OPERATORS = frozenset({
    "=",
    "!=",
    ">",
    ">=",
    "<",
    "<=",
    "in",
    "not_in",
    "is_null",
    "is_not_null",
    "between",
    "like",
})

SCHEMA = """
Table: order_analytics (one row per order; statuses, customer states, timestamps, delays, payments, reviews)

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

Table: category_analytics (one row per translated product category; category revenue, item counts, freight, revenue share)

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

PLANNER_PROMPT_TEMPLATE = """
You are QuerySense Planner, an analytics planning agent.

Your task is to analyze the user's natural-language question and return ONLY
a valid JSON object describing the structured analysis plan using ONLY the
currently exposed schema below.

AVAILABLE SCHEMA:
{schema}

REQUIRED JSON STRUCTURE:
{{
  "objective": "concise description of the user's analytical goal",
  "answerable": true,
  "reason": "brief explanation if answerable is false, else empty string",
  "table": "order_analytics | category_analytics",
  "metrics": ["column_name_from_selected_table"],
  "dimensions": ["column_name_from_selected_table"],
  "filters": [
    {{
      "column": "column_name_from_selected_table",
      "operator": "= | != | > | >= | < | <= | in | not_in | is_null | is_not_null | between | like",
      "value": "filter value or null for is_null/is_not_null"
    }}
  ],
  "aggregation": "none | count | count_distinct | sum | avg | min | max | mixed",
  "sort_by": "column_name_from_selected_table or 'metric' or null",
  "sort_direction": "asc | desc | null",
  "limit": {max_rows}
}}

STRICT RULES:
1. Return ONLY raw JSON (no Markdown fences, no prose).
2. Choose "table": "category_monthly_analytics" when a question asks about
   product categories over time, by purchase_month, or by customer_state.
   Choose "table": "category_analytics" for overall product-category
   rankings, totals, or revenue share. Choose "table": "order_analytics" for
   order, status, customer state, delivery delay, payment, review, or
   time-trend questions.
3. Never invent tables or columns outside the selected table's schema.
4. Keep item_revenue separate from total_freight; do not mix freight into
   category revenue.
5. If the question cannot be answered using order_analytics or
   category_analytics (for example, individual product names/weights, seller
   cities/states, customer names/emails, geolocation coordinates, or unrelated
   topics), set "answerable" to false, explain why in "reason", and leave
   "metrics", "dimensions", and "filters" as empty lists.
6. Set "limit" to an integer between 1 and {max_rows} (default {max_rows}).
7. Include NULL-exclusion filters when computing averages if appropriate.

USER QUESTION:
{question}
"""


class PlannerError(ValueError):
    """Raised when the planner model returns malformed or invalid plan output."""


@dataclass(frozen=True)
class PlanFilter:
    """Validated filter condition referencing an exposed schema column."""

    column: str
    operator: str
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisPlan:
    """Validated structured analysis plan produced by the Planner Agent."""

    objective: str
    answerable: bool
    reason: str = ""
    table: str = EXPOSED_TABLE
    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    filters: list[PlanFilter] = field(default_factory=list)
    aggregation: str = "none"
    sort_by: str | None = None
    sort_direction: str | None = None
    limit: int = MAX_RESULT_LIMIT

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "answerable": self.answerable,
            "reason": self.reason,
            "table": self.table,
            "metrics": list(self.metrics),
            "dimensions": list(self.dimensions),
            "filters": [item.to_dict() for item in self.filters],
            "aggregation": self.aggregation,
            "sort_by": self.sort_by,
            "sort_direction": self.sort_direction,
            "limit": self.limit,
        }


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _validate_column_list(
    value: Any,
    field_name: str,
    allowed_columns: frozenset[str] = EXPOSED_COLUMNS,
) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise PlannerError(f"Field '{field_name}' must be a list.")

    validated: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise PlannerError(
                f"Entries in '{field_name}' must be non-empty column names."
            )
        col = item.strip().lower()
        if col not in allowed_columns:
            raise PlannerError(
                f"Unsupported column '{item}' in '{field_name}'."
            )
        if col not in validated:
            validated.append(col)
    return validated


def _validate_filters(
    value: Any,
    allowed_columns: frozenset[str] = EXPOSED_COLUMNS,
) -> list[PlanFilter]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise PlannerError("Field 'filters' must be a list.")

    validated: list[PlanFilter] = []
    for entry in value:
        if not isinstance(entry, dict):
            raise PlannerError("Each filter must be a JSON object.")

        raw_col = entry.get("column")
        raw_op = entry.get("operator")

        if not isinstance(raw_col, str) or not raw_col.strip():
            raise PlannerError("Each filter must specify a column name.")
        col = raw_col.strip().lower()
        if col not in allowed_columns:
            raise PlannerError(f"Unsupported filter column '{raw_col}'.")

        if not isinstance(raw_op, str) or not raw_op.strip():
            raise PlannerError("Each filter must specify an operator.")
        op = raw_op.strip().lower()
        if op not in ALLOWED_FILTER_OPERATORS:
            raise PlannerError(f"Unsupported filter operator '{raw_op}'.")

        validated.append(
            PlanFilter(column=col, operator=op, value=entry.get("value"))
        )
    return validated


def _validate_limit(value: Any) -> int:
    if value is None:
        return MAX_RESULT_LIMIT
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlannerError("Field 'limit' must be an integer.")
    if value < 1:
        raise PlannerError("Field 'limit' must be at least 1.")
    return min(value, MAX_RESULT_LIMIT)


def parse_plan_response(raw_text: str) -> AnalysisPlan:
    """Parse and strictly validate a JSON analysis plan against the schema."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise PlannerError("Planner returned an empty response.")

    cleaned = _strip_markdown_fences(raw_text)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise PlannerError("Planner response is not valid JSON.") from error

    if not isinstance(payload, dict):
        raise PlannerError("Planner response JSON must be an object.")

    objective = payload.get("objective")
    if not isinstance(objective, str) or not objective.strip():
        raise PlannerError("Planner response must include a non-empty 'objective'.")
    objective = objective.strip()

    answerable = payload.get("answerable")
    if not isinstance(answerable, bool):
        raise PlannerError("Planner response must include a boolean 'answerable'.")

    raw_reason = payload.get("reason")
    if raw_reason is None:
        reason = ""
    elif isinstance(raw_reason, str):
        reason = raw_reason.strip()
    else:
        raise PlannerError("Field 'reason' must be a string.")

    raw_limit = payload.get("limit")
    limit = _validate_limit(raw_limit)

    raw_aggregation = payload.get("aggregation")
    if raw_aggregation is None:
        aggregation = "none"
    elif isinstance(raw_aggregation, str):
        aggregation = raw_aggregation.strip().lower()
        if aggregation not in ALLOWED_AGGREGATIONS:
            raise PlannerError(f"Unsupported aggregation '{raw_aggregation}'.")
    else:
        raise PlannerError("Field 'aggregation' must be a string.")

    if not answerable:
        # Unanswerable questions must never retain invented tables/columns.
        return AnalysisPlan(
            objective=objective,
            answerable=False,
            reason=reason
            or "Question cannot be answered using order_analytics or category_analytics.",
            table=EXPOSED_TABLE,
            metrics=[],
            dimensions=[],
            filters=[],
            aggregation=aggregation,
            sort_by=None,
            sort_direction=None,
            limit=limit,
        )

    raw_table = payload.get("table", EXPOSED_TABLE)
    if not isinstance(raw_table, str):
        raise PlannerError(
            f"Unsupported table '{raw_table}'. Allowed tables: {', '.join(EXPOSED_TABLES)}."
        )
    selected_table = raw_table.strip().lower()
    if selected_table not in EXPOSED_TABLE_COLUMNS:
        raise PlannerError(
            f"Unsupported table '{raw_table}'. Allowed tables: {', '.join(EXPOSED_TABLES)}."
        )

    table_columns = EXPOSED_TABLE_COLUMNS[selected_table]
    metrics = _validate_column_list(
        payload.get("metrics"), "metrics", allowed_columns=table_columns
    )
    dimensions = _validate_column_list(
        payload.get("dimensions"), "dimensions", allowed_columns=table_columns
    )
    filters = _validate_filters(
        payload.get("filters"), allowed_columns=table_columns
    )

    raw_sort_by = payload.get("sort_by")
    if raw_sort_by is None or raw_sort_by == "":
        sort_by = None
    elif isinstance(raw_sort_by, str):
        candidate = raw_sort_by.strip().lower()
        if candidate != "metric" and candidate not in table_columns:
            raise PlannerError(
                f"Unsupported sort_by target '{raw_sort_by}'."
            )
        sort_by = candidate
    else:
        raise PlannerError("Field 'sort_by' must be a string or null.")

    raw_sort_dir = payload.get("sort_direction")
    if raw_sort_dir is None or raw_sort_dir == "":
        sort_direction = None
    elif isinstance(raw_sort_dir, str):
        sort_direction = raw_sort_dir.strip().lower()
        if sort_direction not in ALLOWED_SORT_DIRECTIONS:
            raise PlannerError(
                f"Unsupported sort_direction '{raw_sort_dir}'."
            )
    else:
        raise PlannerError("Field 'sort_direction' must be a string or null.")

    return AnalysisPlan(
        objective=objective,
        answerable=True,
        reason=reason,
        table=selected_table,
        metrics=metrics,
        dimensions=dimensions,
        filters=filters,
        aggregation=aggregation,
        sort_by=sort_by,
        sort_direction=sort_direction,
        limit=limit,
    )


def plan_analysis(question: str) -> AnalysisPlan:
    """Generate and validate a structured analysis plan for a user question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if client is None:
        raise ValueError("GEMINI_API_KEY not found in .env file.")

    prompt = PLANNER_PROMPT_TEMPLATE.format(
        schema=SCHEMA,
        max_rows=MAX_RESULT_LIMIT,
        question=question.strip(),
    )

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
    )

    raw_text = getattr(response, "output_text", None)
    return parse_plan_response(raw_text)
