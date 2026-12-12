from dataclasses import dataclass
import hashlib
import re
from typing import TYPE_CHECKING, Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if TYPE_CHECKING:
    from visualization_agent import VisualizationDecision


BRAZILIAN_STATES: dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AP": "Amapá",
    "AM": "Amazonas",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul",
    "MG": "Minas Gerais",
    "PA": "Pará",
    "PB": "Paraíba",
    "PR": "Paraná",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul",
    "RO": "Rondônia",
    "RR": "Roraima",
    "SC": "Santa Catarina",
    "SP": "São Paulo",
    "SE": "Sergipe",
    "TO": "Tocantins",
}

MAX_CHART_CATEGORIES = 30


@dataclass(frozen=True)
class ChartData:
    """Validated chart payload derived directly from the displayed table."""

    dataframe: pd.DataFrame
    label_column: str
    value_column: str
    orientation: str
    title: str
    label_axis_title: str
    value_axis_title: str


def humanize_column_name(column_name: str) -> str:
    """Convert a SQL/DataFrame column name into a readable display label."""
    cleaned = str(column_name).strip().replace("_", " ")
    return cleaned.title() if cleaned else "Value"


def is_state_column(column_name: str) -> bool:
    """Return True if column_name represents a Brazilian state column."""
    normalized = str(column_name).strip().lower()
    # Handle deduplicated suffixes such as customer_state_1.
    base_name = re.sub(r"_\d+$", "", normalized)
    return base_name in {"customer_state", "state", "seller_state"} or (
        base_name.endswith("_state")
    )


def format_brazilian_state(value: Any) -> Any:
    """Map recognized Brazilian state abbreviations to 'Full Name (CODE)'."""
    if value is None or pd.isna(value):
        return value
    if not isinstance(value, str):
        return value

    code = value.strip().upper()
    full_name = BRAZILIAN_STATES.get(code)
    if full_name is None:
        return value

    return f"{full_name} ({code})"


def format_display_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy of dataframe with readable state labels."""
    if dataframe is None:
        return pd.DataFrame()

    display_df = dataframe.copy()

    for index, column in enumerate(display_df.columns):
        series = display_df.iloc[:, index]
        if is_state_column(str(column)) and not pd.api.types.is_numeric_dtype(
            series
        ):
            display_df.iloc[:, index] = series.map(format_brazilian_state)

    return display_df


def prepare_chart_data(
    display_df: pd.DataFrame,
    max_categories: int = MAX_CHART_CATEGORIES,
) -> ChartData | None:
    """Build chart data directly from the already-formatted display table."""
    if display_df is None or display_df.empty:
        return None

    numeric_positions = [
        index
        for index in range(len(display_df.columns))
        if pd.api.types.is_numeric_dtype(display_df.iloc[:, index])
        and not pd.api.types.is_bool_dtype(display_df.iloc[:, index])
    ]

    label_position = next(
        (
            index
            for index in range(len(display_df.columns))
            if index not in numeric_positions
        ),
        None,
    )

    if label_position is None or not numeric_positions:
        return None

    value_position = numeric_positions[0]
    label_column = str(display_df.columns[label_position])
    value_column = str(display_df.columns[value_position])
    if value_column == label_column:
        value_column = f"{value_column}_1"

    chart_df = pd.DataFrame({
        label_column: display_df.iloc[:, label_position],
        value_column: display_df.iloc[:, value_position],
    })

    chart_df[value_column] = pd.to_numeric(
        chart_df[value_column], errors="coerce"
    )
    chart_df = chart_df.dropna(subset=[value_column]).copy()

    if chart_df.empty:
        return None

    chart_df[label_column] = (
        chart_df[label_column]
        .where(chart_df[label_column].notna(), "Unknown")
        .astype(str)
    )
    chart_df = chart_df.reset_index(drop=True)

    if not (1 < len(chart_df) <= max_categories):
        return None

    max_label_length = int(chart_df[label_column].map(len).max())
    orientation = (
        "h" if (len(chart_df) > 5 or max_label_length > 12) else "v"
    )

    label_axis_title = humanize_column_name(label_column)
    value_axis_title = humanize_column_name(value_column)
    title = f"{value_axis_title} by {label_axis_title}"

    return ChartData(
        dataframe=chart_df,
        label_column=label_column,
        value_column=value_column,
        orientation=orientation,
        title=title,
        label_axis_title=label_axis_title,
        value_axis_title=value_axis_title,
    )


def build_bar_chart(chart_data: ChartData) -> go.Figure:
    """Create a readable, theme-compatible Plotly bar chart."""
    df = chart_data.dataframe
    categories = df[chart_data.label_column].tolist()
    values = df[chart_data.value_column]

    is_integer_series = pd.api.types.is_integer_dtype(values) or bool(
        (values.dropna() % 1 == 0).all()
    )
    text_template = "%{text:,.0f}" if is_integer_series else "%{text:,.2f}"

    if chart_data.orientation == "h":
        fig = px.bar(
            df,
            x=chart_data.value_column,
            y=chart_data.label_column,
            orientation="h",
            title=chart_data.title,
            labels={
                chart_data.label_column: chart_data.label_axis_title,
                chart_data.value_column: chart_data.value_axis_title,
            },
            text=chart_data.value_column,
        )
        # Preserve SQL row order from top to bottom on the horizontal y-axis.
        unique_categories = list(dict.fromkeys(categories))
        fig.update_yaxes(
            categoryorder="array",
            categoryarray=list(reversed(unique_categories)),
            title_text=chart_data.label_axis_title,
            automargin=True,
        )
        fig.update_xaxes(
            rangemode="tozero",
            title_text=chart_data.value_axis_title,
        )
        chart_height = max(320, min(760, 36 * len(df) + 120))
    else:
        fig = px.bar(
            df,
            x=chart_data.label_column,
            y=chart_data.value_column,
            orientation="v",
            title=chart_data.title,
            labels={
                chart_data.label_column: chart_data.label_axis_title,
                chart_data.value_column: chart_data.value_axis_title,
            },
            text=chart_data.value_column,
        )
        unique_categories = list(dict.fromkeys(categories))
        fig.update_xaxes(
            categoryorder="array",
            categoryarray=unique_categories,
            title_text=chart_data.label_axis_title,
            automargin=True,
        )
        fig.update_yaxes(
            rangemode="tozero",
            title_text=chart_data.value_axis_title,
        )
        chart_height = 420

    fig.update_traces(
        texttemplate=text_template,
        textposition="outside",
        cliponaxis=False,
        marker_color="#55B7F5",
    )
    fig.update_layout(
        height=chart_height,
        margin=dict(l=16, r=36, t=56, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=["#55B7F5", "#2DD4BF", "#60A5FA", "#94A3B8"],
        font=dict(color="#F1F5F9"),
        hoverlabel=dict(bgcolor="#151F2B", bordercolor="#1E293B", font_color="#F1F5F9"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", tickfont=dict(color="#94A3B8"))
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", tickfont=dict(color="#94A3B8"))

    return fig


def _deduplicate_columns_list(columns: Any) -> list[str]:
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


def _get_column_position(dataframe: pd.DataFrame, column_name: str | None) -> int | None:
    if not column_name:
        return None
    dedup_columns = _deduplicate_columns_list(dataframe.columns)
    for index, col in enumerate(dedup_columns):
        if col == column_name:
            return index
    return None


def _apply_common_layout(fig: go.Figure, height: int = 440) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=24, t=56, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=["#55B7F5", "#2DD4BF", "#60A5FA", "#94A3B8"],
        font=dict(color="#F1F5F9"),
        hoverlabel=dict(bgcolor="#151F2B", bordercolor="#1E293B", font_color="#F1F5F9"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", tickfont=dict(color="#94A3B8"))
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", tickfont=dict(color="#94A3B8"))
    return fig


def _resolve_metric_columns(
    decision: "VisualizationDecision",
    display_df: pd.DataFrame,
    default_metric_col: str,
) -> list[tuple[str, int]]:
    """Return deduplicated (metric_name, position) pairs for decision metrics."""
    raw_metrics = (
        list(decision.y_columns)
        if getattr(decision, "y_columns", ())
        else [default_metric_col]
    )
    resolved: list[tuple[str, int]] = []
    seen_positions: set[int] = set()
    for metric_name in raw_metrics:
        pos = _get_column_position(display_df, metric_name)
        if pos is None or pos in seen_positions:
            continue
        seen_positions.add(pos)
        resolved.append((str(metric_name), pos))
    return resolved


def _build_multi_metric_bar_chart(
    plot_df: pd.DataFrame,
    label_col: str,
    metric_cols: list[str],
    orientation: str,
    scale_mode: str,
    title: str,
    label_title: str,
) -> go.Figure | None:
    for col in metric_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    plot_df = plot_df[plot_df[metric_cols].notna().any(axis=1)].copy()
    if len(plot_df) < 2:
        return None

    plot_df[label_col] = (
        plot_df[label_col]
        .where(plot_df[label_col].notna(), "Unknown")
        .astype(str)
    )
    plot_df = plot_df.reset_index(drop=True)
    unique_categories = list(dict.fromkeys(plot_df[label_col].tolist()))

    if scale_mode == "separate_axes":
        if orientation == "h":
            fig = make_subplots(
                rows=1,
                cols=len(metric_cols),
                shared_yaxes=True,
                horizontal_spacing=0.08,
            )
            for idx, metric_col in enumerate(metric_cols, start=1):
                legend_label = humanize_column_name(metric_col)
                fig.add_trace(
                    go.Bar(
                        x=plot_df[metric_col],
                        y=plot_df[label_col],
                        orientation="h",
                        name=legend_label,
                    ),
                    row=1,
                    col=idx,
                )
                fig.update_xaxes(
                    title_text=legend_label,
                    rangemode="tozero",
                    row=1,
                    col=idx,
                )
            fig.update_yaxes(
                categoryorder="array",
                categoryarray=list(reversed(unique_categories)),
                automargin=True,
            )
            fig.update_yaxes(title_text=label_title, row=1, col=1)
            fig.update_layout(title=title, legend_title_text="Metrics")
            height = max(360, min(800, 40 * len(plot_df) + 140))
            return _apply_common_layout(fig, height=height)

        if len(metric_cols) == 2:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            left_label = humanize_column_name(metric_cols[0])
            right_label = humanize_column_name(metric_cols[1])
            fig.add_trace(
                go.Bar(
                    x=plot_df[label_col],
                    y=plot_df[metric_cols[0]],
                    name=left_label,
                    offsetgroup=0,
                ),
                secondary_y=False,
            )
            fig.add_trace(
                go.Bar(
                    x=plot_df[label_col],
                    y=plot_df[metric_cols[1]],
                    name=right_label,
                    offsetgroup=1,
                ),
                secondary_y=True,
            )
            fig.update_layout(
                barmode="group",
                title=title,
                legend_title_text="Metrics",
            )
            fig.update_xaxes(
                categoryorder="array",
                categoryarray=unique_categories,
                title_text=label_title,
                automargin=True,
            )
            fig.update_yaxes(
                title_text=left_label,
                rangemode="tozero",
                secondary_y=False,
            )
            fig.update_yaxes(
                title_text=right_label,
                rangemode="tozero",
                secondary_y=True,
            )
            return _apply_common_layout(fig, height=460)

        fig = make_subplots(
            rows=len(metric_cols),
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
        )
        for idx, metric_col in enumerate(metric_cols, start=1):
            legend_label = humanize_column_name(metric_col)
            fig.add_trace(
                go.Bar(
                    x=plot_df[label_col],
                    y=plot_df[metric_col],
                    name=legend_label,
                ),
                row=idx,
                col=1,
            )
            fig.update_yaxes(
                title_text=legend_label,
                rangemode="tozero",
                row=idx,
                col=1,
            )
        fig.update_xaxes(
            categoryorder="array",
            categoryarray=unique_categories,
            automargin=True,
        )
        fig.update_xaxes(title_text=label_title, row=len(metric_cols), col=1)
        fig.update_layout(title=title, legend_title_text="Metrics")
        return _apply_common_layout(fig, height=max(460, 220 * len(metric_cols)))

    # Shared axis grouped bar chart.
    fig = go.Figure()
    for metric_col in metric_cols:
        legend_label = humanize_column_name(metric_col)
        if orientation == "h":
            fig.add_trace(
                go.Bar(
                    x=plot_df[metric_col],
                    y=plot_df[label_col],
                    orientation="h",
                    name=legend_label,
                )
            )
        else:
            fig.add_trace(
                go.Bar(
                    x=plot_df[label_col],
                    y=plot_df[metric_col],
                    orientation="v",
                    name=legend_label,
                )
            )

    fig.update_layout(
        barmode="group",
        title=title,
        legend_title_text="Metrics",
    )
    if orientation == "h":
        fig.update_yaxes(
            categoryorder="array",
            categoryarray=list(reversed(unique_categories)),
            title_text=label_title,
            automargin=True,
        )
        fig.update_xaxes(rangemode="tozero", title_text="Value")
        height = max(360, min(820, 48 * len(plot_df) + 140))
    else:
        fig.update_xaxes(
            categoryorder="array",
            categoryarray=unique_categories,
            title_text=label_title,
            automargin=True,
        )
        fig.update_yaxes(rangemode="tozero", title_text="Value")
        height = 460

    return _apply_common_layout(fig, height=height)


_MULTI_LINE_COLORS = ("#55B7F5", "#F59E0B", "#2DD4BF", "#94A3B8")


def _build_multi_metric_line_chart(
    plot_df: pd.DataFrame,
    x_col: str,
    metric_cols: list[str],
    scale_mode: str,
    title: str,
    x_title: str,
) -> go.Figure | None:
    for col in metric_cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    plot_df = plot_df[
        plot_df[x_col].notna() & plot_df[metric_cols].notna().any(axis=1)
    ].copy()
    if len(plot_df) < 2:
        return None

    parsed_time = pd.to_datetime(plot_df[x_col], errors="coerce")
    if parsed_time.notna().all():
        plot_df = (
            plot_df.assign(_sort_time=parsed_time)
            .sort_values("_sort_time", kind="mergesort")
            .drop(columns=["_sort_time"])
            .reset_index(drop=True)
        )
    else:
        plot_df = plot_df.reset_index(drop=True)

    if scale_mode == "separate_axes":
        if len(metric_cols) == 2:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            left_label = humanize_column_name(metric_cols[0])
            right_label = humanize_column_name(metric_cols[1])
            fig.add_trace(
                go.Scatter(
                    x=plot_df[x_col],
                    y=plot_df[metric_cols[0]],
                    mode="lines+markers",
                    name=left_label,
                    line=dict(color=_MULTI_LINE_COLORS[0], width=2.4),
                    marker=dict(color=_MULTI_LINE_COLORS[0], size=6),
                    connectgaps=False,
                ),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=plot_df[x_col],
                    y=plot_df[metric_cols[1]],
                    mode="lines+markers",
                    name=right_label,
                    line=dict(color=_MULTI_LINE_COLORS[1], width=2.4),
                    marker=dict(color=_MULTI_LINE_COLORS[1], size=6),
                    connectgaps=False,
                ),
                secondary_y=True,
            )
            fig.update_layout(title=title, legend_title_text="Metrics")
            fig.update_xaxes(title_text=x_title, automargin=True)

            left_kwargs: dict[str, Any] = {"title_text": left_label}
            if bool((plot_df[metric_cols[0]].dropna() >= 0).all()):
                left_kwargs["rangemode"] = "tozero"
            right_kwargs: dict[str, Any] = {"title_text": right_label}
            if bool((plot_df[metric_cols[1]].dropna() >= 0).all()):
                right_kwargs["rangemode"] = "tozero"

            fig.update_yaxes(secondary_y=False, **left_kwargs)
            fig.update_yaxes(secondary_y=True, **right_kwargs)
            return _apply_common_layout(fig, height=460)

        fig = make_subplots(
            rows=len(metric_cols),
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
        )
        for idx, metric_col in enumerate(metric_cols, start=1):
            legend_label = humanize_column_name(metric_col)
            series_color = _MULTI_LINE_COLORS[(idx - 1) % len(_MULTI_LINE_COLORS)]
            fig.add_trace(
                go.Scatter(
                    x=plot_df[x_col],
                    y=plot_df[metric_col],
                    mode="lines+markers",
                    name=legend_label,
                    line=dict(color=series_color, width=2.4),
                    marker=dict(color=series_color, size=6),
                    connectgaps=False,
                ),
                row=idx,
                col=1,
            )
            y_kwargs: dict[str, Any] = {"title_text": legend_label}
            if bool((plot_df[metric_col].dropna() >= 0).all()):
                y_kwargs["rangemode"] = "tozero"
            fig.update_yaxes(row=idx, col=1, **y_kwargs)

        fig.update_xaxes(automargin=True)
        fig.update_xaxes(title_text=x_title, row=len(metric_cols), col=1)
        fig.update_layout(title=title, legend_title_text="Metrics")
        return _apply_common_layout(fig, height=max(460, 220 * len(metric_cols)))

    # Shared axis multi-line chart.
    fig = go.Figure()
    all_non_negative = True
    for idx, metric_col in enumerate(metric_cols):
        legend_label = humanize_column_name(metric_col)
        series_color = _MULTI_LINE_COLORS[idx % len(_MULTI_LINE_COLORS)]
        non_null = plot_df[metric_col].dropna()
        if not non_null.empty and not bool((non_null >= 0).all()):
            all_non_negative = False
        fig.add_trace(
            go.Scatter(
                x=plot_df[x_col],
                y=plot_df[metric_col],
                mode="lines+markers",
                name=legend_label,
                line=dict(color=series_color, width=2.4),
                marker=dict(color=series_color, size=6),
                connectgaps=False,
            )
        )

    fig.update_layout(title=title, legend_title_text="Metrics")
    fig.update_xaxes(title_text=x_title, automargin=True)
    y_kwargs = {"title_text": "Value"}
    if all_non_negative:
        y_kwargs["rangemode"] = "tozero"
    fig.update_yaxes(**y_kwargs)
    return _apply_common_layout(fig, height=460)


def build_chart(
    decision: "VisualizationDecision",
    display_df: pd.DataFrame,
) -> go.Figure | None:
    """Render a Plotly figure from a VisualizationDecision and display table."""
    if (
        decision is None
        or not decision.should_display
        or decision.chart_type == "none"
        or display_df is None
        or display_df.empty
    ):
        return None

    scale_mode = getattr(decision, "scale_mode", "single")

    if decision.chart_type in {"horizontal_bar", "vertical_bar"}:
        if decision.chart_type == "horizontal_bar":
            label_name, default_metric = decision.y_column, decision.x_column
            label_title = decision.y_title
            orientation = "h"
        else:
            label_name, default_metric = decision.x_column, decision.y_column
            label_title = decision.x_title
            orientation = "v"

        label_pos = _get_column_position(display_df, label_name)
        metric_specs = _resolve_metric_columns(
            decision, display_df, str(default_metric or "")
        )
        if label_pos is None or not metric_specs:
            return None

        label_col = str(label_name)
        metric_cols: list[str] = []
        frame_data: dict[str, Any] = {label_col: display_df.iloc[:, label_pos]}
        for metric_name, pos in metric_specs:
            unique_metric = (
                f"{metric_name}_1" if metric_name == label_col else metric_name
            )
            metric_cols.append(unique_metric)
            frame_data[unique_metric] = display_df.iloc[:, pos]

        plot_df = pd.DataFrame(frame_data)

        if len(metric_cols) > 1:
            return _build_multi_metric_bar_chart(
                plot_df=plot_df,
                label_col=label_col,
                metric_cols=metric_cols,
                orientation=orientation,
                scale_mode=scale_mode if scale_mode != "single" else "shared_axis",
                title=decision.title,
                label_title=label_title or humanize_column_name(label_col),
            )

        value_col = metric_cols[0]
        value_title = (
            decision.x_title if orientation == "h" else decision.y_title
        )
        plot_df[value_col] = pd.to_numeric(plot_df[value_col], errors="coerce")
        plot_df = plot_df.dropna(subset=[value_col]).copy()
        if len(plot_df) < 2:
            return None

        plot_df[label_col] = (
            plot_df[label_col]
            .where(plot_df[label_col].notna(), "Unknown")
            .astype(str)
        )
        plot_df = plot_df[[label_col, value_col]].reset_index(drop=True)

        chart_data = ChartData(
            dataframe=plot_df,
            label_column=label_col,
            value_column=value_col,
            orientation=orientation,
            title=decision.title or f"{value_title} by {label_title}",
            label_axis_title=label_title or humanize_column_name(label_col),
            value_axis_title=value_title or humanize_column_name(value_col),
        )
        return build_bar_chart(chart_data)

    if decision.chart_type == "line":
        x_pos = _get_column_position(display_df, decision.x_column)
        metric_specs = _resolve_metric_columns(
            decision, display_df, str(decision.y_column or "")
        )
        if x_pos is None or not metric_specs:
            return None

        x_col = str(decision.x_column)
        metric_cols = []
        frame_data = {x_col: display_df.iloc[:, x_pos]}
        for metric_name, pos in metric_specs:
            unique_metric = (
                f"{metric_name}_1" if metric_name == x_col else metric_name
            )
            metric_cols.append(unique_metric)
            frame_data[unique_metric] = display_df.iloc[:, pos]

        plot_df = pd.DataFrame(frame_data)

        if len(metric_cols) > 1:
            return _build_multi_metric_line_chart(
                plot_df=plot_df,
                x_col=x_col,
                metric_cols=metric_cols,
                scale_mode=scale_mode if scale_mode != "single" else "shared_axis",
                title=decision.title,
                x_title=decision.x_title or humanize_column_name(x_col),
            )

        y_col = metric_cols[0]
        plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
        plot_df = plot_df.dropna(subset=[x_col, y_col]).copy()
        if len(plot_df) < 2:
            return None

        parsed_time = pd.to_datetime(plot_df[x_col], errors="coerce")
        if parsed_time.notna().all():
            plot_df = (
                plot_df.assign(_sort_time=parsed_time)
                .sort_values("_sort_time", kind="mergesort")
                .drop(columns=["_sort_time"])
                .reset_index(drop=True)
            )
        else:
            plot_df = plot_df.reset_index(drop=True)

        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            markers=True,
            title=decision.title,
            labels={
                x_col: decision.x_title,
                y_col: decision.y_title,
            },
        )
        fig.update_xaxes(title_text=decision.x_title, automargin=True)
        y_kwargs: dict[str, Any] = {"title_text": decision.y_title}
        if bool((plot_df[y_col] >= 0).all()):
            y_kwargs["rangemode"] = "tozero"
        fig.update_yaxes(**y_kwargs)
        return _apply_common_layout(fig)

    x_pos = _get_column_position(display_df, decision.x_column)
    y_pos = _get_column_position(display_df, decision.y_column)
    if x_pos is None or y_pos is None:
        return None

    x_col = str(decision.x_column)
    y_col = str(decision.y_column)
    if x_col == y_col:
        y_col = f"{y_col}_1"

    plot_df = pd.DataFrame({
        x_col: display_df.iloc[:, x_pos],
        y_col: display_df.iloc[:, y_pos],
    })

    if decision.chart_type == "pie":
        plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
        plot_df = plot_df.dropna(subset=[y_col]).copy()
        if (
            len(plot_df) < 2
            or not bool((plot_df[y_col] >= 0).all())
            or float(plot_df[y_col].sum()) <= 0
        ):
            return None

        plot_df[x_col] = (
            plot_df[x_col]
            .where(plot_df[x_col].notna(), "Unknown")
            .astype(str)
        )
        plot_df = plot_df.reset_index(drop=True)

        fig = px.pie(
            plot_df,
            names=x_col,
            values=y_col,
            title=decision.title,
            hole=0.4,
        )
        fig.update_traces(sort=False, textposition="inside", textinfo="percent+label")
        return _apply_common_layout(fig)

    if decision.chart_type == "scatter":
        plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
        plot_df[y_col] = pd.to_numeric(plot_df[y_col], errors="coerce")
        plot_df = plot_df.dropna(subset=[x_col, y_col]).reset_index(drop=True)
        if len(plot_df) < 2:
            return None

        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            title=decision.title,
            labels={
                x_col: decision.x_title,
                y_col: decision.y_title,
            },
        )
        fig.update_xaxes(title_text=decision.x_title, automargin=True)
        fig.update_yaxes(title_text=decision.y_title, automargin=True)
        return _apply_common_layout(fig)

    return None


def make_chart_key(
    sql: str, display_df: pd.DataFrame, question: str = ""
) -> str:
    """Create a deterministic per-query widget key to prevent stale UI state."""
    values_json = display_df.to_json(orient="values", default_handler=str)
    payload = f"{question}|{sql}|{list(display_df.columns)}|{values_json}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"ai_chart_{digest}"
