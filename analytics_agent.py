from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
import pandas as pd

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

PII_COLUMN_NAMES = frozenset({
    "customer_id",
    "customer_unique_id",
    "customer_name",
    "customer_email",
    "email",
    "phone",
})

TEMPORAL_CLAIM_PATTERNS = (
    re.compile(r"\bover time\b", re.IGNORECASE),
    re.compile(r"\btime[- ]series\b", re.IGNORECASE),
    re.compile(r"\bmonth-over-month\b", re.IGNORECASE),
    re.compile(r"\bweek-over-week\b", re.IGNORECASE),
    re.compile(r"\byear-over-year\b", re.IGNORECASE),
    re.compile(r"\bseasonal(?:ity|ly)?\b", re.IGNORECASE),
    re.compile(r"\bhistorical trend\b", re.IGNORECASE),
)

_NEGATION_CUE_RE = re.compile(
    r"\b(?:no|not|without|lack(?:s|ing)?|cannot|can't|unable to|does not|doesn't|absence of)\b",
    re.IGNORECASE,
)

_UNIT_MULTIPLIERS: dict[str, float] = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
    "b": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
}

_NUMBER_WITH_UNIT_RE = re.compile(
    r"(?<![A-Za-z_\d.])"
    r"([-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?)"
    r"(?:\s*(thousand|million|billion|[KMBkmb]))?"
    r"(?![A-Za-z_\d])"
)

_ORDINAL_OR_RANK_RE = re.compile(
    r"(?:#\s*(\d+)|\b(?:rank|ranked|position)\s+#?(\d+)|\b(\d+)(?:st|nd|rd|th)(?:\s*-?\s*ranked)?\b|\b(?:top|bottom)\s+(\d+)\b)",
    re.IGNORECASE,
)

_EXPLICIT_RANK_RE = re.compile(
    r"(?:#\s*(\d+)|\b(?:rank|ranked|position)\s+#?(\d+)|\b(\d+)(?:st|nd|rd|th)\s*-?\s*ranked\b)",
    re.IGNORECASE,
)

INSIGHTS_PROMPT_TEMPLATE = """
You are QuerySense Analytics, a senior business intelligence analyst.

Interpret the actual SQL query results below and produce structured,
evidence-grounded business insights in plain English.

USER QUESTION:
{question}

ANALYSIS OBJECTIVE:
{objective}

ANALYSIS TYPE:
{analysis_type}

ANALYSIS GUIDANCE:
{analysis_guidance}

EXECUTED SQL:
{sql}

DATA PROFILE & VERIFIED STATISTICS:
{data_context}

RESULT ROWS (up to 100 rows; customer identifiers redacted):
{rows_json}

STRICT GROUNDING RULES:
1. Return ONLY raw JSON (no Markdown fences, no prose outside JSON).
2. Base EVERY numerical claim strictly on the actual DataFrame values or
   verified statistics provided above. Never invent statistics, sample sizes,
   dollar amounts, percentages, or counts not derivable from the DataFrame.
3. Time-series flag is {has_time_series}.
   - If True: describe chronological patterns across the time dimension.
   - If False: focus on cross-sectional comparisons (rankings, spreads,
     concentration, category/status/state differences) and do NOT claim
     over-time, month-over-month, seasonal, or historical trends.
4. Distinguish correlation from causation; never claim causal proof from
   descriptive query results.
5. Never expose customer personal information or raw customer IDs.
6. Provide 3 to 5 concise items in "key_findings" (or 1 to 3 if the table
   only has 1 or 2 rows).
7. Mention concrete caveats in "data_limitations" (e.g., descriptive nature,
   missing values, small row counts, or truncation if truncated={truncated}).

REQUIRED JSON STRUCTURE:
{{
  "executive_summary": "2-3 sentence plain-English summary grounded in the results",
  "key_findings": ["finding 1", "finding 2", "finding 3"],
  "patterns_and_trends": ["cross-sectional pattern or time-series trend"],
  "highest_and_lowest": {{
    "highest": "highest performing category/value or null if not applicable",
    "lowest": "lowest performing category/value or null if not applicable",
    "summary": "short comparison or 'Not applicable for single-row/scalar result'"
  }},
  "numerical_observations": ["numerical observation grounded in the table"],
  "business_implications": ["business implication distinguishing correlation from causation"],
  "recommendations": ["actionable recommendation 1"],
  "data_limitations": ["limitation or caveat 1"]
}}
"""


class AnalyticsError(ValueError):
    """Raised when the Analytics Agent receives invalid input or output."""


@dataclass(frozen=True)
class AnalyticsInsights:
    """Validated structured business insights derived from query results."""

    executive_summary: str
    key_findings: list[str] = field(default_factory=list)
    patterns_and_trends: list[str] = field(default_factory=list)
    highest_and_lowest: dict[str, str | None] = field(
        default_factory=lambda: {
            "highest": None,
            "lowest": None,
            "summary": "Not applicable.",
        }
    )
    numerical_observations: list[str] = field(default_factory=list)
    business_implications: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    data_limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "executive_summary": self.executive_summary,
            "key_findings": list(self.key_findings),
            "patterns_and_trends": list(self.patterns_and_trends),
            "highest_and_lowest": dict(self.highest_and_lowest),
            "numerical_observations": list(self.numerical_observations),
            "business_implications": list(self.business_implications),
            "recommendations": list(self.recommendations),
            "data_limitations": list(self.data_limitations),
        }


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _sanitize_dataframe_for_llm(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with potential customer PII columns masked."""
    sanitized = dataframe.copy()
    for index, column in enumerate(sanitized.columns):
        col_lower = str(column).strip().lower()
        if col_lower in PII_COLUMN_NAMES or col_lower.startswith("customer_id"):
            sanitized.iloc[:, index] = sanitized.iloc[:, index].where(
                sanitized.iloc[:, index].isna(), "[REDACTED]"
            )
    return sanitized


def _has_time_series_column(dataframe: pd.DataFrame) -> bool:
    """Return True if the DataFrame contains a datetime or time-bucket column."""
    if dataframe.empty:
        return False

    time_keywords = ("date", "time", "timestamp", "month", "year", "week", "day")
    for index, column in enumerate(dataframe.columns):
        series = dataframe.iloc[:, index]
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        col_lower = str(column).strip().lower()
        # Exclude duration/count metrics like delivery_delay_days.
        if any(
            kw == col_lower or col_lower.endswith(f"_{kw}")
            for kw in time_keywords
        ) and not pd.api.types.is_numeric_dtype(series):
            return True
    return False


def _add_rounded_variants(target: set[float], value: float) -> None:
    if not math.isfinite(value):
        return
    target.add(value)
    target.add(abs(value))
    for decimals in range(0, 5):
        rounded = round(value, decimals)
        target.add(rounded)
        target.add(abs(rounded))


def _extract_supported_numbers(
    dataframe: pd.DataFrame,
    plan: AnalysisPlan | None = None,
    truncated: bool = False,
) -> tuple[set[float], set[float]]:
    """Collect base supported numbers and percentage-specific supported numbers."""
    supported: set[float] = set()
    pct_supported: set[float] = set()

    _add_rounded_variants(supported, float(len(dataframe)))
    _add_rounded_variants(supported, float(len(dataframe.columns)))

    if plan is not None and isinstance(plan.limit, int):
        _add_rounded_variants(supported, float(plan.limit))
    if truncated:
        _add_rounded_variants(supported, 100.0)

    for index in range(len(dataframe.columns)):
        col_name = str(dataframe.columns[index]).strip().lower()
        series = dataframe.iloc[:, index]
        null_count = int(series.isna().sum())
        _add_rounded_variants(supported, float(null_count))

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if numeric.empty:
                continue

            values = [float(v) for v in numeric.tolist()]
            is_pct_col = "pct" in col_name or "percent" in col_name or "share" in col_name
            for val in values:
                _add_rounded_variants(supported, val)
                if is_pct_col:
                    _add_rounded_variants(pct_supported, val)

            col_sum = float(numeric.sum())
            col_min = float(numeric.min())
            col_max = float(numeric.max())
            col_mean = float(numeric.mean())
            col_median = float(numeric.median())

            stats = [
                col_sum,
                col_min,
                col_max,
                col_mean,
                col_median,
                col_max - col_min,
                float(len(numeric)),
            ]
            if col_min != 0:
                stats.append(col_max / col_min)

            for stat in stats:
                _add_rounded_variants(supported, stat)

            if col_sum != 0:
                for val in values:
                    pct = (val / col_sum) * 100.0
                    _add_rounded_variants(supported, pct)
                    _add_rounded_variants(pct_supported, pct)

                # Cumulative top-k sums and percentage shares (k up to 10).
                running_sum = 0.0
                for val in values[: min(10, len(values))]:
                    running_sum += val
                    _add_rounded_variants(supported, running_sum)
                    cum_pct = (running_sum / col_sum) * 100.0
                    _add_rounded_variants(supported, cum_pct)
                    _add_rounded_variants(pct_supported, cum_pct)

            # Clean order-of-magnitude threshold benchmarks within observed range.
            if col_max > 0:
                power = 10.0
                while power <= col_max:
                    if power >= col_min or col_max >= power:
                        supported.add(power)
                    power *= 10.0
        else:
            # Extract numeric literals (e.g. years/months in date labels) from text cells.
            for raw_val in series.dropna().astype(str).tolist():
                for match in re.findall(
                    r"(?<!\d)-\d+(?:\.\d+)?|\d+(?:\.\d+)?", raw_val
                ):
                    try:
                        _add_rounded_variants(supported, float(match))
                    except ValueError:
                        continue

    return supported, pct_supported


def _find_mentioned_row_indices(
    text: str,
    dataframe: pd.DataFrame,
) -> list[int]:
    """Return DataFrame row positions whose label strings appear in text."""
    text_lower = text.lower()
    matched: list[int] = []
    label_cols = [
        i
        for i in range(len(dataframe.columns))
        if not pd.api.types.is_numeric_dtype(dataframe.iloc[:, i])
        or pd.api.types.is_bool_dtype(dataframe.iloc[:, i])
    ]
    if not label_cols:
        return matched

    for row_idx in range(len(dataframe)):
        for col_idx in label_cols:
            raw_label = dataframe.iloc[row_idx, col_idx]
            if pd.isna(raw_label):
                continue
            label_str = str(raw_label).strip().lower()
            if len(label_str) >= 2 and label_str in text_lower:
                matched.append(row_idx)
                break
    return matched


def _contextual_supported_numbers(
    text: str,
    dataframe: pd.DataFrame,
) -> tuple[set[float], set[float]]:
    """Compute differences, ratios, and combined shares only for rows named in text."""
    extra_supported: set[float] = set()
    extra_pct: set[float] = set()
    matched_rows = _find_mentioned_row_indices(text, dataframe)
    if not matched_rows:
        return extra_supported, extra_pct

    for col_idx in range(len(dataframe.columns)):
        series = dataframe.iloc[:, col_idx]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(
            series
        ):
            continue

        numeric = pd.to_numeric(series, errors="coerce")
        col_sum = float(numeric.dropna().sum()) if numeric.notna().any() else 0.0

        row_vals: list[float] = []
        for r_idx in matched_rows:
            val = numeric.iloc[r_idx]
            if pd.notna(val):
                row_vals.append(float(val))

        if len(row_vals) >= 2:
            combined = sum(row_vals)
            _add_rounded_variants(extra_supported, combined)
            if col_sum != 0:
                combined_pct = (combined / col_sum) * 100.0
                _add_rounded_variants(extra_supported, combined_pct)
                _add_rounded_variants(extra_pct, combined_pct)

            for i in range(len(row_vals)):
                for j in range(i + 1, len(row_vals)):
                    a, b = row_vals[i], row_vals[j]
                    _add_rounded_variants(extra_supported, abs(a - b))
                    if b != 0:
                        _add_rounded_variants(extra_supported, a / b)
                    if a != 0:
                        _add_rounded_variants(extra_supported, b / a)

    return extra_supported, extra_pct


def _validate_rank_claims(text: str, dataframe: pd.DataFrame) -> None:
    """Validate explicit rank mentions against DataFrame row count and ordering."""
    if dataframe.empty:
        return

    ranks: list[int] = []
    for match in _EXPLICIT_RANK_RE.finditer(text):
        for group_val in match.groups():
            if group_val is not None:
                rank_num = int(group_val)
                if rank_num < 1 or rank_num > len(dataframe):
                    raise AnalyticsError(
                        f"Insights claim out-of-range rank #{rank_num} "
                        f"for {len(dataframe)} result row(s)."
                    )
                ranks.append(rank_num)

    if len(ranks) == 1:
        matched_rows = _find_mentioned_row_indices(text, dataframe)
        if len(matched_rows) == 1:
            expected_rank = matched_rows[0] + 1
            if ranks[0] != expected_rank:
                raise AnalyticsError(
                    f"Insights claim rank #{ranks[0]} for row at position #{expected_rank}."
                )


def _extract_numbers_from_text(text: str) -> list[tuple[float, bool]]:
    """Extract (numeric_value, is_percentage) pairs from prose."""
    cleaned = re.sub(r"[A-Za-z_]+_\d+", " ", text)
    cleaned = _ORDINAL_OR_RANK_RE.sub(" ", cleaned)

    numbers: list[tuple[float, bool]] = []
    for match in _NUMBER_WITH_UNIT_RE.finditer(cleaned):
        raw_num = match.group(1).replace(",", "")
        unit = match.group(2)
        try:
            value = float(raw_num)
        except ValueError:
            continue
        if unit:
            value *= _UNIT_MULTIPLIERS[unit.lower()]
        trailing = cleaned[match.end() : match.end() + 10].lstrip().lower()
        is_pct = trailing.startswith("%") or trailing.startswith("percent")
        numbers.append((value, is_pct))
    return numbers


def _is_rounded_summary_number(value: float) -> bool:
    """Return True if value is a clean rounded multiple (e.g. 1,200,000 or 4,400)."""
    abs_val = abs(value)
    if abs_val < 100:
        return False
    for step in (1_000_000.0, 100_000.0, 10_000.0, 1_000.0, 100.0):
        if abs_val >= step and abs(abs_val % step) < 1e-6:
            return True
    return False


def _is_number_supported(value: float, supported_numbers: set[float]) -> bool:
    rel_tol = 0.015 if _is_rounded_summary_number(value) else 0.005
    for candidate in supported_numbers:
        tolerance = max(0.05, abs(candidate) * rel_tol)
        if abs(value - candidate) <= tolerance:
            return True
    return False


def _validate_numerical_claims(
    texts: list[str],
    dataframe: pd.DataFrame,
    plan: AnalysisPlan | None = None,
    truncated: bool = False,
) -> None:
    base_supported, base_pct_supported = _extract_supported_numbers(
        dataframe, plan=plan, truncated=truncated
    )
    unsupported: list[float] = []

    for text in texts:
        _validate_rank_claims(text, dataframe)
        ctx_supported, ctx_pct = _contextual_supported_numbers(text, dataframe)
        allowed_general = base_supported | ctx_supported
        allowed_pct = base_pct_supported | ctx_pct

        for num, is_pct in _extract_numbers_from_text(text):
            target_set = allowed_pct if (is_pct and allowed_pct) else allowed_general
            if not _is_number_supported(num, target_set):
                unsupported.append(num)

    if unsupported:
        formatted = ", ".join(str(n) for n in unsupported[:5])
        raise AnalyticsError(
            "Insights contain numerical claims unsupported by the query "
            f"results: {formatted}"
        )


def _validate_string_list(
    value: Any,
    field_name: str,
    min_items: int = 0,
    max_items: int | None = None,
) -> list[str]:
    if value is None:
        items: list[str] = []
    elif isinstance(value, list):
        items = []
        for entry in value:
            if not isinstance(entry, str) or not entry.strip():
                raise AnalyticsError(
                    f"Entries in '{field_name}' must be non-empty strings."
                )
            items.append(entry.strip())
    else:
        raise AnalyticsError(f"Field '{field_name}' must be a list of strings.")

    if len(items) < min_items:
        raise AnalyticsError(
            f"Field '{field_name}' must contain at least {min_items} item(s)."
        )

    if max_items is not None and len(items) > max_items:
        items = items[:max_items]

    return items


def _infer_analysis_focus(
    question: str,
    plan: AnalysisPlan | None,
    dataframe: pd.DataFrame,
    has_time_series: bool,
) -> tuple[str, str]:
    """Classify the result shape to guide result-aware insight generation."""
    if has_time_series:
        return (
            "time_series",
            "Analyze chronological progression, peaks, troughs, and period changes across the time column.",
        )

    cols_lower = {str(col).strip().lower() for col in dataframe.columns}
    q_lower = question.strip().lower() if isinstance(question, str) else ""

    if "product_category" in cols_lower or (
        plan is not None and plan.table == "category_analytics"
    ):
        if "revenue_share_pct" in cols_lower or any(
            kw in q_lower for kw in ("contribution", "share", "percentage")
        ):
            return (
                "category_revenue_contribution",
                "Highlight the highest- and lowest-performing categories, revenue contribution percentages, concentration across top categories, and differences between categories. Keep item revenue separate from freight.",
            )
        if any(col in cols_lower for col in ("item_count", "total_items", "items_sold")) and not any(
            col in cols_lower for col in ("item_revenue", "total_revenue")
        ):
            return (
                "category_item_sales",
                "Highlight categories with the highest and lowest item sales volume, volume differences across categories, and inventory/fulfillment implications.",
            )
        return (
            "category_ranking_and_revenue",
            "Highlight the highest- and lowest-performing categories in the table, revenue differences between categories, concentration, and business implications. Keep item revenue separate from freight.",
        )

    if any(col == "customer_state" or col.endswith("_state") for col in cols_lower):
        return (
            "regional_analysis",
            "Compare top and bottom states/regions, highlight geographic concentration and spreads, and note operational or logistics implications.",
        )

    if "order_status" in cols_lower or "delivery_outcome" in cols_lower:
        return (
            "order_status_analysis",
            "Compare dominant and smaller order status/delivery outcome groups, highlight counts or averages, and note fulfillment implications.",
        )

    if any(col in cols_lower for col in ("item_revenue", "total_revenue", "payment_total")):
        return (
            "revenue_analysis",
            "Summarize revenue/payment totals, highest and lowest rows, and concentration without conflating item revenue with freight.",
        )

    return (
        "general_comparison",
        "Summarize the returned metric values, compare highest and lowest rows where multiple rows exist, and provide grounded business implications.",
    )


def _has_unnegated_temporal_claim(text: str) -> bool:
    """Return True if text asserts a temporal trend rather than a caveat/disclaimer."""
    for pattern in TEMPORAL_CLAIM_PATTERNS:
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 48) : match.start()]
            if not _NEGATION_CUE_RE.search(prefix):
                return True
    return False


def _build_data_context(
    dataframe: pd.DataFrame,
    has_time_series: bool,
    truncated: bool,
    analysis_type: str = "general_comparison",
) -> dict[str, Any]:
    numeric_stats: dict[str, dict[str, float | int]] = {}
    missing_counts: dict[str, int] = {}

    for index, column in enumerate(dataframe.columns):
        col_name = str(column)
        series = dataframe.iloc[:, index]
        missing_counts[col_name] = int(series.isna().sum())

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                numeric_stats[col_name] = {
                    "count": int(len(numeric)),
                    "sum": round(float(numeric.sum()), 4),
                    "mean": round(float(numeric.mean()), 4),
                    "min": round(float(numeric.min()), 4),
                    "max": round(float(numeric.max()), 4),
                }

    return {
        "analysis_type": analysis_type,
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "columns": [str(c) for c in dataframe.columns],
        "has_time_series": has_time_series,
        "truncated_at_100_rows": truncated,
        "missing_values": missing_counts,
        "numeric_summary": numeric_stats,
    }


def parse_insights_response(
    raw_text: str,
    dataframe: pd.DataFrame,
    plan: AnalysisPlan | None = None,
    truncated: bool = False,
) -> AnalyticsInsights:
    """Parse and validate structured insights against the query DataFrame."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise AnalyticsError("Analytics Agent returned an empty response.")

    cleaned = _strip_markdown_fences(raw_text)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise AnalyticsError(
            "Analytics Agent response is not valid JSON."
        ) from error

    if not isinstance(payload, dict):
        raise AnalyticsError(
            "Analytics Agent response JSON must be an object."
        )

    executive_summary = payload.get("executive_summary")
    if not isinstance(executive_summary, str) or not executive_summary.strip():
        raise AnalyticsError(
            "Analytics Agent response must include a non-empty "
            "'executive_summary'."
        )
    executive_summary = executive_summary.strip()

    min_findings = 1 if len(dataframe) <= 2 else 3
    key_findings = _validate_string_list(
        payload.get("key_findings"),
        "key_findings",
        min_items=min_findings,
        max_items=5,
    )
    patterns_and_trends = _validate_string_list(
        payload.get("patterns_and_trends"),
        "patterns_and_trends",
        min_items=0,
    )
    numerical_observations = _validate_string_list(
        payload.get("numerical_observations"),
        "numerical_observations",
        min_items=0,
    )
    business_implications = _validate_string_list(
        payload.get("business_implications"),
        "business_implications",
        min_items=1,
    )
    recommendations = _validate_string_list(
        payload.get("recommendations"),
        "recommendations",
        min_items=1,
    )
    data_limitations = _validate_string_list(
        payload.get("data_limitations"),
        "data_limitations",
        min_items=1,
    )

    raw_hl = payload.get("highest_and_lowest")
    if raw_hl is None:
        highest_and_lowest: dict[str, str | None] = {
            "highest": None,
            "lowest": None,
            "summary": "Not applicable.",
        }
    elif isinstance(raw_hl, dict):
        highest = raw_hl.get("highest")
        lowest = raw_hl.get("lowest")
        summary = raw_hl.get("summary")
        if highest is not None and not isinstance(highest, str):
            raise AnalyticsError(
                "Field 'highest_and_lowest.highest' must be a string or null."
            )
        if lowest is not None and not isinstance(lowest, str):
            raise AnalyticsError(
                "Field 'highest_and_lowest.lowest' must be a string or null."
            )
        if summary is not None and not isinstance(summary, str):
            raise AnalyticsError(
                "Field 'highest_and_lowest.summary' must be a string or null."
            )
        highest_and_lowest = {
            "highest": highest.strip() if isinstance(highest, str) and highest.strip() else None,
            "lowest": lowest.strip() if isinstance(lowest, str) and lowest.strip() else None,
            "summary": summary.strip() if isinstance(summary, str) and summary.strip() else "Not applicable.",
        }
    else:
        raise AnalyticsError(
            "Field 'highest_and_lowest' must be an object or null."
        )

    all_non_limitation_texts = [
        executive_summary,
        *key_findings,
        *patterns_and_trends,
        *numerical_observations,
        *business_implications,
        *recommendations,
    ]
    for hl_val in highest_and_lowest.values():
        if isinstance(hl_val, str):
            all_non_limitation_texts.append(hl_val)

    all_texts = [*all_non_limitation_texts, *data_limitations]

    has_time_series = _has_time_series_column(dataframe)
    if not has_time_series:
        for text in all_non_limitation_texts:
            if _has_unnegated_temporal_claim(text):
                raise AnalyticsError(
                    "Insights cannot claim time-series trends when the "
                    "result DataFrame has no time-series dimension."
                )

    _validate_numerical_claims(
        all_texts,
        dataframe=dataframe,
        plan=plan,
        truncated=truncated,
    )

    return AnalyticsInsights(
        executive_summary=executive_summary,
        key_findings=key_findings,
        patterns_and_trends=patterns_and_trends,
        highest_and_lowest=highest_and_lowest,
        numerical_observations=numerical_observations,
        business_implications=business_implications,
        recommendations=recommendations,
        data_limitations=data_limitations,
    )


def _empty_result_insights(question: str) -> AnalyticsInsights:
    return AnalyticsInsights(
        executive_summary=(
            "The query returned 0 rows, so there is insufficient matching "
            f"data to answer '{question.strip()}'."
        ),
        key_findings=[
            "No records matched the applied query filters."
        ],
        patterns_and_trends=[
            "No patterns can be observed because the result set is empty."
        ],
        highest_and_lowest={
            "highest": None,
            "lowest": None,
            "summary": "Not applicable because 0 rows were returned.",
        },
        numerical_observations=[
            "Row count returned: 0."
        ],
        business_implications=[
            "Current filter criteria may be overly restrictive or reflect "
            "an absence of matching transactions."
        ],
        recommendations=[
            "Broaden or verify filter thresholds (such as status or date "
            "conditions) and re-run the analysis."
        ],
        data_limitations=[
            "Result set contains 0 rows; no quantitative comparisons or "
            "causal conclusions can be drawn."
        ],
    )


def _insufficient_data_insights(
    question: str,
    dataframe: pd.DataFrame,
) -> AnalyticsInsights:
    return AnalyticsInsights(
        executive_summary=(
            f"The query returned {len(dataframe)} row(s), but all numeric values "
            f"are missing/NULL, so there is insufficient quantitative data to "
            f"generate reliable insights for '{question.strip()}'."
        ),
        key_findings=[
            f"Query returned {len(dataframe)} row(s) with no non-null numeric metrics."
        ],
        patterns_and_trends=[
            "No quantitative patterns can be established because numeric fields are NULL."
        ],
        highest_and_lowest={
            "highest": None,
            "lowest": None,
            "summary": "Not applicable because no valid numeric values were returned.",
        },
        numerical_observations=[
            f"Row count returned: {len(dataframe)}; valid numeric values: 0."
        ],
        business_implications=[
            "Missing or unpopulated metric values prevent reliable performance comparisons."
        ],
        recommendations=[
            "Check NULL-handling filters or inspect the underlying records for missing values."
        ],
        data_limitations=[
            "Returned numeric columns contain only NULL/NaN values."
        ],
    )


def _deterministic_fallback_insights(
    question: str,
    dataframe: pd.DataFrame,
    analysis_type: str,
    truncated: bool,
) -> AnalyticsInsights:
    """Build grounded insights from DataFrame stats if LLM output fails grounding."""
    numeric_cols = [
        str(dataframe.columns[i])
        for i in range(len(dataframe.columns))
        if pd.api.types.is_numeric_dtype(dataframe.iloc[:, i])
        and not pd.api.types.is_bool_dtype(dataframe.iloc[:, i])
        and pd.to_numeric(dataframe.iloc[:, i], errors="coerce").notna().any()
    ]
    label_cols = [
        str(col) for col in dataframe.columns if str(col) not in numeric_cols
    ]

    if not numeric_cols:
        return _insufficient_data_insights(question, dataframe)

    metric_col = numeric_cols[0]
    numeric_series = pd.to_numeric(dataframe[metric_col], errors="coerce")
    valid_df = dataframe[numeric_series.notna()].copy()
    valid_series = pd.to_numeric(valid_df[metric_col], errors="coerce")

    col_max = float(valid_series.max())
    col_min = float(valid_series.min())
    col_mean = float(valid_series.mean())
    col_sum = float(valid_series.sum())

    if label_cols and len(valid_df) >= 2:
        label_col = label_cols[0]
        max_idx = valid_series.idxmax()
        min_idx = valid_series.idxmin()
        top_label = str(valid_df.loc[max_idx, label_col])
        bottom_label = str(valid_df.loc[min_idx, label_col])
        spread = round(col_max - col_min, 2)

        highest_str = f"{top_label}: {round(col_max, 2)}"
        lowest_str = f"{bottom_label}: {round(col_min, 2)}"
        summary_str = (
            f"Spread between {top_label} and {bottom_label} is {spread}."
        )
        exec_summary = (
            f"Across {len(valid_df)} rows ({analysis_type.replace('_', ' ')}), "
            f"{top_label} leads on {metric_col} at {round(col_max, 2)}, while "
            f"{bottom_label} is lowest at {round(col_min, 2)}."
        )
        findings = [
            f"Highest {metric_col}: {top_label} ({round(col_max, 2)}).",
            f"Lowest {metric_col}: {bottom_label} ({round(col_min, 2)}).",
            f"Spread across listed rows is {spread}, with a mean of {round(col_mean, 2)}.",
        ]
    else:
        highest_str = None
        lowest_str = None
        summary_str = "Single-row or unlabeled numeric summary."
        exec_summary = (
            f"Query returned {len(valid_df)} row(s) with {metric_col} "
            f"averaging {round(col_mean, 2)} (total {round(col_sum, 2)})."
        )
        findings = [
            f"Reported {metric_col} value: {round(col_max, 2)} across {len(valid_df)} row(s)."
        ]

    limitations = [
        "Descriptive query results show observed associations rather than causal proof."
    ]
    if truncated:
        limitations.append(
            "Results were truncated at 100 rows; totals reflect only the displayed subset."
        )

    return AnalyticsInsights(
        executive_summary=exec_summary,
        key_findings=findings,
        patterns_and_trends=[
            f"Cross-sectional comparison across {len(valid_df)} returned row(s)."
        ],
        highest_and_lowest={
            "highest": highest_str,
            "lowest": lowest_str,
            "summary": summary_str,
        },
        numerical_observations=[
            f"Total {metric_col} across returned rows: {round(col_sum, 2)}; mean: {round(col_mean, 2)}."
        ],
        business_implications=[
            "Observed differences highlight where volume or performance concentrates without establishing causation."
        ],
        recommendations=[
            "Prioritize operational review on the highest-impact segments shown in the results table."
        ],
        data_limitations=limitations,
    )


def generate_insights(
    question: str,
    plan: AnalysisPlan | None,
    dataframe: pd.DataFrame,
    sql: str | None = None,
    truncated: bool = False,
) -> AnalyticsInsights:
    """Interpret SQL query results into structured, grounded business insights."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if not isinstance(dataframe, pd.DataFrame):
        raise AnalyticsError("Query results must be a pandas DataFrame.")

    if plan is not None and not plan.answerable:
        raise AnalyticsError(
            "Cannot generate insights for an unanswerable analysis plan."
        )

    if dataframe.empty:
        return _empty_result_insights(question)

    has_valid_numeric = any(
        pd.api.types.is_numeric_dtype(dataframe.iloc[:, i])
        and not pd.api.types.is_bool_dtype(dataframe.iloc[:, i])
        and pd.to_numeric(dataframe.iloc[:, i], errors="coerce").notna().any()
        for i in range(len(dataframe.columns))
    )
    if not has_valid_numeric:
        return _insufficient_data_insights(question, dataframe)

    if client is None:
        raise ValueError("GEMINI_API_KEY not found in .env file.")

    sanitized_df = _sanitize_dataframe_for_llm(dataframe)
    has_time_series = _has_time_series_column(sanitized_df)
    analysis_type, analysis_guidance = _infer_analysis_focus(
        question, plan, sanitized_df, has_time_series
    )
    data_context = _build_data_context(
        sanitized_df,
        has_time_series=has_time_series,
        truncated=truncated,
        analysis_type=analysis_type,
    )

    prompt = INSIGHTS_PROMPT_TEMPLATE.format(
        question=question.strip(),
        objective=plan.objective if plan is not None else question.strip(),
        analysis_type=analysis_type,
        analysis_guidance=analysis_guidance,
        sql=sql.strip() if isinstance(sql, str) and sql.strip() else "N/A",
        data_context=json.dumps(data_context, indent=2),
        rows_json=sanitized_df.to_json(orient="records", date_format="iso"),
        has_time_series=has_time_series,
        truncated=truncated,
    )

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
    )

    raw_text = getattr(response, "output_text", None)
    try:
        return parse_insights_response(
            raw_text,
            dataframe=sanitized_df,
            plan=plan,
            truncated=truncated,
        )
    except AnalyticsError as error:
        error_msg = str(error).lower()
        # Recover gracefully with grounded fallback when LLM slips temporal or
        # numerical grounding on an otherwise valid DataFrame.
        if (
            ("time-series" in error_msg and not has_time_series)
            or "numerical claims unsupported" in error_msg
            or "claim rank" in error_msg
            or "out-of-range rank" in error_msg
        ):
            return _deterministic_fallback_insights(
                question=question,
                dataframe=sanitized_df,
                analysis_type=analysis_type,
                truncated=truncated,
            )
        raise
