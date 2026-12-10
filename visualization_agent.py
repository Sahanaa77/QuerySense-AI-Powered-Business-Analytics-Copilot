from dataclasses import dataclass
import re
from typing import Any

import pandas as pd

from planner_agent import AnalysisPlan
from result_presenter import MAX_CHART_CATEGORIES, humanize_column_name


ALLOWED_CHART_TYPES = frozenset({
    "horizontal_bar",
    "vertical_bar",
    "line",
    "pie",
    "scatter",
    "none",
})

MAX_PIE_CATEGORIES = 6
MAX_SCATTER_POINTS = 100
MAX_CHART_METRICS = 4
SCALE_RATIO_THRESHOLD = 10.0

TIME_COLUMN_EXACT_NAMES = frozenset({
    "date",
    "day",
    "month",
    "week",
    "year",
    "purchase_month",
    "order_month",
    "order_date",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "shipping_limit_date",
})

TIME_COLUMN_SUFFIXES = ("_date", "_month", "_year", "_week", "_timestamp")

PART_TO_WHOLE_KEYWORDS = (
    "share",
    "percentage",
    "percent",
    "proportion",
    "breakdown",
    "composition",
    "split by",
    "part of",
)

SCATTER_KEYWORDS = (
    "relationship",
    "correlation",
    "correlate",
    "scatter",
    "versus",
    " vs ",
    "against",
)

RATE_OR_AVERAGE_PREFIXES = ("avg_", "average_", "mean_", "rate_", "pct_", "ratio_")

_ISO_DATE_OR_PERIOD_RE = re.compile(
    r"^\d{4}(?:-\d{2}(?:-\d{2})?(?:[T ]\d{2}:\d{2}(?::\d{2})?)?)?$"
)


@dataclass(frozen=True)
class VisualizationDecision:
    """Structured recommendation produced by the Visualization Agent."""

    should_display: bool
    chart_type: str
    x_column: str | None = None
    y_column: str | None = None
    y_columns: tuple[str, ...] = ()
    aggregation: str | None = None
    title: str = ""
    x_title: str = ""
    y_title: str = ""
    category_order: list[str] | None = None
    orientation: str | None = None
    scale_mode: str = "single"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_display": self.should_display,
            "chart_type": self.chart_type,
            "x_column": self.x_column,
            "y_column": self.y_column,
            "y_columns": list(self.y_columns),
            "aggregation": self.aggregation,
            "title": self.title,
            "x_title": self.x_title,
            "y_title": self.y_title,
            "category_order": (
                list(self.category_order)
                if self.category_order is not None
                else None
            ),
            "orientation": self.orientation,
            "scale_mode": self.scale_mode,
            "reason": self.reason,
        }


def _no_chart(reason: str, aggregation: str | None = None) -> VisualizationDecision:
    return VisualizationDecision(
        should_display=False,
        chart_type="none",
        aggregation=aggregation,
        reason=reason,
    )


def _is_genuine_time_series(column_name: str, series: pd.Series) -> bool:
    """Return True only when a column contains genuine date/time values."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return bool(series.notna().any())

    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False

    col_lower = str(column_name).strip().lower()
    is_time_named = (
        col_lower in TIME_COLUMN_EXACT_NAMES
        or col_lower.endswith(TIME_COLUMN_SUFFIXES)
    )
    if not is_time_named:
        return False

    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return False

    if not non_null.map(lambda val: bool(_ISO_DATE_OR_PERIOD_RE.match(val))).all():
        return False

    parsed = pd.to_datetime(non_null, errors="coerce")
    return bool(parsed.notna().all())


def _is_average_or_rate_metric(column_name: str, plan: AnalysisPlan | None) -> bool:
    col_lower = str(column_name).strip().lower()
    if col_lower.startswith(RATE_OR_AVERAGE_PREFIXES):
        return True
    if "avg" in col_lower or "average" in col_lower or "delay" in col_lower:
        return True
    if plan is not None and plan.aggregation in {"avg", "min", "max"}:
        return True
    return False


def _deduplicate_column_names(columns: Any) -> list[str]:
    """Ensure column names are unique while keeping distinct names unchanged."""
    seen: set[str] = set()
    unique: list[str] = []
    for raw_col in columns:
        col = str(raw_col)
        candidate = col
        suffix = 1
        while candidate in seen:
            candidate = f"{col}_{suffix}"
            suffix += 1
        seen.add(candidate)
        unique.append(candidate)
    return unique


def _order_metric_positions(
    dedup_columns: list[str],
    numeric_positions: list[int],
    plan: AnalysisPlan | None,
) -> list[int]:
    """Return up to MAX_CHART_METRICS numeric column positions, prioritizing plan metrics."""
    if plan is not None and plan.metrics:
        metric_names = [m.lower() for m in plan.metrics]
        prioritized: list[int] = []
        remaining: list[int] = []
        for pos in numeric_positions:
            if dedup_columns[pos].strip().lower() in metric_names:
                prioritized.append(pos)
            else:
                remaining.append(pos)
        ordered = prioritized + remaining
    else:
        ordered = list(numeric_positions)

    return ordered[:MAX_CHART_METRICS]


def _detect_scale_mode(
    dataframe: pd.DataFrame,
    metric_positions: list[int],
) -> str:
    """Return 'single', 'shared_axis', or 'separate_axes' based on metric scales."""
    if len(metric_positions) <= 1:
        return "single"

    magnitudes: list[float] = []
    for pos in metric_positions:
        series = pd.to_numeric(dataframe.iloc[:, pos], errors="coerce").dropna()
        if series.empty:
            continue
        magnitudes.append(float(series.abs().max()))

    if len(magnitudes) <= 1:
        return "shared_axis"

    max_mag = max(magnitudes)
    min_mag = min(magnitudes)

    if max_mag == 0:
        return "shared_axis"

    if min_mag == 0:
        return "separate_axes" if max_mag > SCALE_RATIO_THRESHOLD else "shared_axis"

    if (max_mag / min_mag) > SCALE_RATIO_THRESHOLD:
        return "separate_axes"

    return "shared_axis"


def _format_multi_metric_title(
    metric_titles: list[str],
    connector: str,
    dimension_title: str,
    scale_mode: str,
) -> str:
    metrics_part = ", ".join(metric_titles)
    base = f"{metrics_part} {connector} {dimension_title}"
    if scale_mode == "separate_axes":
        suffix = " (Dual Axis)" if len(metric_titles) == 2 else " (Separate Scales)"
        return f"{base}{suffix}"
    return base


def select_visualization(
    question: str,
    plan: AnalysisPlan | None,
    dataframe: pd.DataFrame,
) -> VisualizationDecision:
    """Select the most appropriate chart deterministically from plan & DataFrame."""
    aggregation = plan.aggregation if plan is not None else None

    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        return _no_chart("Result DataFrame is empty.", aggregation=aggregation)

    if len(dataframe) < 2:
        return _no_chart(
            "Single-row or scalar results are best shown as a table/metric.",
            aggregation=aggregation,
        )

    dedup_columns = _deduplicate_column_names(dataframe.columns)

    numeric_positions: list[int] = []
    time_positions: list[int] = []
    categorical_positions: list[int] = []

    for index in range(len(dataframe.columns)):
        col_name = dedup_columns[index]
        series = dataframe.iloc[:, index]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            numeric_series = pd.to_numeric(series, errors="coerce")
            if numeric_series.notna().any():
                numeric_positions.append(index)
        elif _is_genuine_time_series(col_name, series):
            time_positions.append(index)
        else:
            categorical_positions.append(index)

    if not numeric_positions:
        return _no_chart(
            "No valid numeric column is available to plot.",
            aggregation=aggregation,
        )

    ordered_metric_positions = _order_metric_positions(
        dedup_columns, numeric_positions, plan
    )
    question_lower = question.strip().lower() if isinstance(question, str) else ""

    # 1. Time-based trend when a genuine date/time column is present.
    if time_positions:
        time_pos = time_positions[0]
        time_col = dedup_columns[time_pos]
        metric_cols = [dedup_columns[pos] for pos in ordered_metric_positions]

        numeric_frame = dataframe.iloc[:, ordered_metric_positions].apply(
            pd.to_numeric, errors="coerce"
        )
        valid_mask = dataframe.iloc[:, time_pos].notna() & numeric_frame.notna().any(
            axis=1
        )
        if int(valid_mask.sum()) < 2:
            return _no_chart(
                "Insufficient non-null rows for a time-series line chart.",
                aggregation=aggregation,
            )

        x_title = humanize_column_name(time_col)
        metric_titles = [humanize_column_name(col) for col in metric_cols]
        scale_mode = _detect_scale_mode(
            dataframe.loc[valid_mask], ordered_metric_positions
        )

        if len(metric_cols) == 1:
            value_col = metric_cols[0]
            y_title = metric_titles[0]
            return VisualizationDecision(
                should_display=True,
                chart_type="line",
                x_column=time_col,
                y_column=value_col,
                y_columns=(value_col,),
                aggregation=aggregation,
                title=f"{y_title} Over {x_title}",
                x_title=x_title,
                y_title=y_title,
                category_order=None,
                orientation=None,
                scale_mode="single",
                reason="Genuine date/time dimension detected.",
            )

        y_title = "Value" if scale_mode == "shared_axis" else metric_titles[0]
        title = _format_multi_metric_title(
            metric_titles, "Over", x_title, scale_mode
        )
        reason = (
            "Multi-metric time series with separate scales."
            if scale_mode == "separate_axes"
            else "Multi-metric time series with compatible scales."
        )
        return VisualizationDecision(
            should_display=True,
            chart_type="line",
            x_column=time_col,
            y_column=metric_cols[0],
            y_columns=tuple(metric_cols),
            aggregation=aggregation,
            title=title,
            x_title=x_title,
            y_title=y_title,
            category_order=None,
            orientation=None,
            scale_mode=scale_mode,
            reason=reason,
        )

    # 2. Scatter plot for numeric-vs-numeric relationships.
    wants_scatter = any(kw in question_lower for kw in SCATTER_KEYWORDS)
    if len(numeric_positions) >= 2 and (
        not categorical_positions or wants_scatter
    ):
        x_pos = numeric_positions[0]
        y_pos = numeric_positions[1]
        x_col = dedup_columns[x_pos]
        y_col = dedup_columns[y_pos]

        valid_rows = dataframe.iloc[:, [x_pos, y_pos]].dropna()
        if 2 <= len(valid_rows) <= MAX_SCATTER_POINTS:
            x_title = humanize_column_name(x_col)
            y_title = humanize_column_name(y_col)
            return VisualizationDecision(
                should_display=True,
                chart_type="scatter",
                x_column=x_col,
                y_column=y_col,
                y_columns=(y_col,),
                aggregation=aggregation,
                title=f"{y_title} vs {x_title}",
                x_title=x_title,
                y_title=y_title,
                category_order=None,
                orientation=None,
                scale_mode="single",
                reason="Numeric relationship detected across two numeric columns.",
            )

    if not categorical_positions:
        return _no_chart(
            "No categorical or time dimension available for charting.",
            aggregation=aggregation,
        )

    label_pos = categorical_positions[0]
    label_col = dedup_columns[label_pos]
    metric_cols = [dedup_columns[pos] for pos in ordered_metric_positions]

    numeric_frame = dataframe.iloc[:, ordered_metric_positions].apply(
        pd.to_numeric, errors="coerce"
    )
    valid_mask = numeric_frame.notna().any(axis=1)
    if int(valid_mask.sum()) < 2:
        return _no_chart(
            "Fewer than 2 valid numeric rows remain after excluding NULLs.",
            aggregation=aggregation,
        )

    labels_series = (
        dataframe.iloc[:, label_pos][valid_mask]
        .where(lambda s: s.notna(), "Unknown")
        .astype(str)
    )
    row_count = len(labels_series)

    if row_count > MAX_CHART_CATEGORIES:
        return _no_chart(
            f"Too many categories ({row_count}) to plot cleanly (max {MAX_CHART_CATEGORIES}).",
            aggregation=aggregation,
        )

    label_title = humanize_column_name(label_col)
    metric_titles = [humanize_column_name(col) for col in metric_cols]
    categories = labels_series.tolist()

    # 3. Pie chart only for single-metric small part-to-whole comparisons.
    if len(metric_cols) == 1:
        value_col = metric_cols[0]
        value_title = metric_titles[0]
        numeric_valid = numeric_frame.iloc[:, 0][valid_mask].dropna()
        wants_part_to_whole = any(
            kw in question_lower for kw in PART_TO_WHOLE_KEYWORDS
        )
        if (
            wants_part_to_whole
            and 2 <= row_count <= MAX_PIE_CATEGORIES
            and bool((numeric_valid >= 0).all())
            and float(numeric_valid.sum()) > 0
            and not _is_average_or_rate_metric(value_col, plan)
            and len(set(categories)) == len(categories)
        ):
            return VisualizationDecision(
                should_display=True,
                chart_type="pie",
                x_column=label_col,
                y_column=value_col,
                y_columns=(value_col,),
                aggregation=aggregation,
                title=f"{value_title} Share by {label_title}",
                x_title=label_title,
                y_title=value_title,
                category_order=categories,
                orientation=None,
                scale_mode="single",
                reason="Small non-negative part-to-whole comparison detected.",
            )

    # 4. Categorical bar chart (grouped when multiple metrics are present).
    max_label_length = int(labels_series.map(len).max())
    use_horizontal = row_count > 5 or max_label_length > 12

    if len(metric_cols) == 1:
        value_col = metric_cols[0]
        value_title = metric_titles[0]
        if use_horizontal:
            return VisualizationDecision(
                should_display=True,
                chart_type="horizontal_bar",
                x_column=value_col,
                y_column=label_col,
                y_columns=(value_col,),
                aggregation=aggregation,
                title=f"{value_title} by {label_title}",
                x_title=value_title,
                y_title=label_title,
                category_order=categories,
                orientation="h",
                scale_mode="single",
                reason="Categorical comparison with many categories or long labels.",
            )

        return VisualizationDecision(
            should_display=True,
            chart_type="vertical_bar",
            x_column=label_col,
            y_column=value_col,
            y_columns=(value_col,),
            aggregation=aggregation,
            title=f"{value_title} by {label_title}",
            x_title=label_title,
            y_title=value_title,
            category_order=categories,
            orientation="v",
            scale_mode="single",
            reason="Compact categorical comparison.",
        )

    scale_mode = _detect_scale_mode(
        dataframe.loc[valid_mask], ordered_metric_positions
    )
    title = _format_multi_metric_title(
        metric_titles, "by", label_title, scale_mode
    )
    reason = (
        "Grouped multi-metric comparison with separate axes for incompatible scales."
        if scale_mode == "separate_axes"
        else "Grouped multi-metric comparison with compatible scales."
    )

    if use_horizontal:
        return VisualizationDecision(
            should_display=True,
            chart_type="horizontal_bar",
            x_column=metric_cols[0],
            y_column=label_col,
            y_columns=tuple(metric_cols),
            aggregation=aggregation,
            title=title,
            x_title=(
                "Value" if scale_mode == "shared_axis" else metric_titles[0]
            ),
            y_title=label_title,
            category_order=categories,
            orientation="h",
            scale_mode=scale_mode,
            reason=reason,
        )

    return VisualizationDecision(
        should_display=True,
        chart_type="vertical_bar",
        x_column=label_col,
        y_column=metric_cols[0],
        y_columns=tuple(metric_cols),
        aggregation=aggregation,
        title=title,
        x_title=label_title,
        y_title="Value" if scale_mode == "shared_axis" else metric_titles[0],
        category_order=categories,
        orientation="v",
        scale_mode=scale_mode,
        reason=reason,
    )
