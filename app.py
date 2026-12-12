from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics_agent import AnalyticsInsights, generate_insights
from investigation_agent import InvestigationReport, run_investigation
from planner_agent import AnalysisPlan, plan_analysis
from query_executor import QueryResult, execute_query_with_metadata
from result_presenter import (
    build_chart,
    format_display_dataframe,
    make_chart_key,
)
from sql_generator import generate_sql
from sql_validator import validate_sql_for_execution
from ui_components import (
    build_insight_cards,
    get_dashboard_css,
    render_brand_header,
    render_data_caveats,
    render_insight_cards,
    render_kpi_cards,
)
from visualization_agent import select_visualization

DB_PATH = Path(__file__).resolve().parent / "querysense.duckdb"

BRAZIL_STATE_NAMES: dict[str, str] = {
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
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "PB": "Paraíba",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "PR": "Paraná",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondônia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "São Paulo",
    "TO": "Tocantins",
}

SUGGESTED_QUESTIONS = [
    "Which product categories generate the highest revenue?",
    "Among late deliveries, which customer states have the highest average delivery delay?",
]

PLOTLY_CHART_CONFIG = {"displayModeBar": False}


st.set_page_config(
    page_title="QuerySense | AI-Powered Business Analytics Copilot",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_state_display_name(state_code: Any) -> str:
    """Map a 2-letter Brazilian state code to its full name safely."""
    if state_code is None or pd.isna(state_code):
        return "Unknown"
    code = str(state_code).strip().upper()
    return BRAZIL_STATE_NAMES.get(code, code)


def get_state_codes_from_names(
    selected_names: list[str], available_codes: list[str]
) -> list[str]:
    """Convert selected state display names back to original database state codes."""
    name_to_code = {
        get_state_display_name(code): code for code in available_codes
    }
    return [name_to_code[name] for name in selected_names if name in name_to_code]


def normalize_delivery_outcome(value: Any) -> str:
    """Normalize raw delivery_outcome values from DuckDB for consistent display."""
    if value is None or pd.isna(value):
        return "Unknown"
    normalized = str(value).strip().lower()
    if normalized == "early":
        return "Early"
    if normalized == "late":
        return "Late"
    if normalized == "unknown" or not normalized:
        return "Unknown"
    return normalized.title()


def _apply_overview_chart_theme(
    fig: go.Figure,
    height: int = 330,
    x_title: str = "",
    y_title: str = "",
    show_x_grid: bool = False,
    show_y_grid: bool = True,
) -> go.Figure:
    """Apply consistent dark SaaS styling to overview Plotly charts."""
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=20, t=14, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
            color="#F1F5F9",
            size=12,
        ),
        hoverlabel=dict(
            bgcolor="#151F2B",
            bordercolor="#1E293B",
            font_color="#F1F5F9",
        ),
        xaxis_title=x_title or None,
        yaxis_title=y_title or None,
        showlegend=False,
    )
    fig.update_xaxes(
        showgrid=show_x_grid,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zeroline=False,
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#94A3B8", size=12),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=show_y_grid,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zeroline=False,
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#94A3B8", size=12),
        automargin=True,
    )
    return fig


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Load order-level analytics data from DuckDB in read-only mode."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        df = con.execute(
            """
            SELECT
                order_id,
                order_status,
                order_purchase_timestamp,
                delivery_delay_days,
                customer_state,
                item_count,
                item_revenue,
                total_freight,
                payment_total,
                average_review_score,
                delivery_outcome
            FROM order_analytics
            """
        ).fetchdf()
    finally:
        con.close()

    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"], errors="coerce"
    )
    df["order_month"] = (
        df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )
    df["delivery_outcome_label"] = df["delivery_outcome"].map(
        normalize_delivery_outcome
    )
    return df


@st.cache_data(show_spinner=False)
def load_category_overview(
    selected_statuses: tuple[str, ...] | None = None,
    selected_states: tuple[str, ...] | None = None,
    month_range: tuple[str, str] | None = None,
    is_filtered: bool = False,
) -> pd.DataFrame:
    """Load top 10 product categories by item revenue, respecting active filters."""
    if is_filtered and (
        not selected_statuses or not selected_states
    ):
        return pd.DataFrame(
            columns=[
                "category_key",
                "item_revenue",
                "item_count",
                "revenue_share_pct",
                "category_label",
            ]
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        if not is_filtered:
            cat_df = con.execute(
                """
                SELECT
                    COALESCE(product_category, product_category_name, 'unknown') AS category_key,
                    COALESCE(item_revenue, 0) AS item_revenue,
                    COALESCE(item_count, 0) AS item_count,
                    COALESCE(revenue_share_pct, 0) AS revenue_share_pct
                FROM category_analytics
                ORDER BY item_revenue DESC
                LIMIT 10
                """
            ).fetchdf()
        else:
            status_placeholders = ", ".join(["?"] * len(selected_statuses))
            state_placeholders = ", ".join(["?"] * len(selected_states))
            params: list[Any] = list(selected_statuses) + list(selected_states)
            month_clause = ""
            if month_range and month_range[0] and month_range[1]:
                month_clause = (
                    " AND strftime(o.order_purchase_timestamp, '%Y-%m') BETWEEN ? AND ?"
                )
                params.extend([month_range[0], month_range[1]])

            query = f"""
                WITH filtered_cats AS (
                    SELECT
                        COALESCE(
                            ct.product_category_name_english,
                            p.product_category_english,
                            p.product_category_name,
                            'unknown'
                        ) AS category_key,
                        COALESCE(SUM(oi.price), 0) AS item_revenue,
                        COUNT(*) AS item_count
                    FROM order_items oi
                    JOIN orders o ON oi.order_id = o.order_id
                    JOIN customers c ON o.customer_id = c.customer_id
                    LEFT JOIN products p ON oi.product_id = p.product_id
                    LEFT JOIN category_translation ct
                        ON p.product_category_name = ct.product_category_name
                    WHERE o.order_status IN ({status_placeholders})
                      AND c.customer_state IN ({state_placeholders})
                      {month_clause}
                    GROUP BY 1
                ),
                totals AS (
                    SELECT NULLIF(SUM(item_revenue), 0) AS grand_total
                    FROM filtered_cats
                )
                SELECT
                    fc.category_key,
                    fc.item_revenue,
                    fc.item_count,
                    COALESCE(fc.item_revenue * 100.0 / t.grand_total, 0) AS revenue_share_pct
                FROM filtered_cats fc
                CROSS JOIN totals t
                ORDER BY fc.item_revenue DESC
                LIMIT 10
            """
            cat_df = con.execute(query, params).fetchdf()
    finally:
        con.close()

    if not cat_df.empty:
        cat_df["category_label"] = (
            cat_df["category_key"]
            .astype(str)
            .str.replace("_", " ", regex=False)
            .str.title()
        )
    return cat_df


def _format_currency_compact(amount: float) -> str:
    if abs(amount) >= 1_000_000:
        return f"R$ {amount / 1_000_000:.2f}M"
    if abs(amount) >= 1_000:
        return f"R$ {amount / 1_000:.1f}K"
    return f"R$ {amount:,.2f}"


def _format_dataset_range(df: pd.DataFrame) -> str:
    valid_dates = df["order_purchase_timestamp"].dropna()
    if valid_dates.empty:
        return "Olist Dataset"
    start = valid_dates.min().strftime("%b %Y")
    end = valid_dates.max().strftime("%b %Y")
    return f"{start} - {end}"


def _format_month_label(month_str: str) -> str:
    try:
        return pd.Period(month_str, freq="M").strftime("%b %Y")
    except Exception:
        return month_str


def _render_section_heading(title: str, subtitle: str, anchor: str = "") -> None:
    anchor_html = (
        f'<div id="{html.escape(anchor, quote=True)}"></div>' if anchor else ""
    )
    st.markdown(
        f"{anchor_html}"
        '<div class="qs-section-head">'
        f'<div class="qs-section-title">{html.escape(title, quote=True)}</div>'
        f'<div class="qs-section-sub">{html.escape(subtitle, quote=True)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def normalize_month_range(
    raw_range: Any, months: list[str]
) -> tuple[str, str]:
    """Normalize a month range into a 2-tuple of complete YYYY-MM strings."""
    default_range = (
        (months[0], months[-1])
        if len(months) >= 2
        else ((months[0], months[0]) if months else ("", ""))
    )
    valid_months = set(months)

    if isinstance(raw_range, str):
        if raw_range and (not valid_months or raw_range in valid_months):
            return (raw_range, raw_range)
        return default_range

    if isinstance(raw_range, (tuple, list)):
        if len(raw_range) == 2 and all(isinstance(item, str) for item in raw_range):
            start, end = raw_range[0], raw_range[1]
            if valid_months and (start not in valid_months or end not in valid_months):
                return default_range
            return (start, end) if start <= end else (end, start)
        if len(raw_range) == 1 and isinstance(raw_range[0], str):
            only = raw_range[0]
            if only and (not valid_months or only in valid_months):
                return (only, only)

    return default_range


def month_indices_to_range(
    idx_range: Any, months: list[str]
) -> tuple[str, str]:
    """Convert a 2-tuple of integer month indices into YYYY-MM strings."""
    if not months:
        return ("", "")
    max_idx = len(months) - 1
    if (
        isinstance(idx_range, (tuple, list))
        and len(idx_range) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in idx_range)
    ):
        i0 = max(0, min(max_idx, idx_range[0]))
        i1 = max(0, min(max_idx, idx_range[1]))
        if i0 > i1:
            i0, i1 = i1, i0
        return (months[i0], months[i1])
    return (months[0], months[-1])


def month_range_to_indices(
    month_range: Any, months: list[str]
) -> tuple[int, int]:
    """Convert a YYYY-MM range tuple into sorted integer indices."""
    if len(months) < 2:
        return (0, 0)
    normalized = normalize_month_range(month_range, months)
    i0 = months.index(normalized[0]) if normalized[0] in months else 0
    i1 = months.index(normalized[1]) if normalized[1] in months else len(months) - 1
    return (i0, i1) if i0 <= i1 else (i1, i0)


def _is_valid_idx_range(value: Any, months: list[str]) -> bool:
    if not months or not isinstance(value, (tuple, list)) or len(value) != 2:
        return False
    max_idx = len(months) - 1
    return all(
        isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= max_idx
        for v in value
    )


def init_filter_state(
    statuses: list[str],
    state_display_options: list[str],
    months: list[str],
    session_state: Any | None = None,
) -> None:
    """Initialize draft and applied filter state before widgets are instantiated."""
    state = st.session_state if session_state is None else session_state
    default_range = normalize_month_range(None, months)
    state.setdefault("draft_statuses", list(statuses))
    state.setdefault("draft_state_names", list(state_display_options))
    if len(months) >= 2:
        if not _is_valid_idx_range(state.get("draft_month_idx_range"), months):
            if "draft_month_range" in state:
                state["draft_month_idx_range"] = month_range_to_indices(
                    state.get("draft_month_range"), months
                )
            else:
                state["draft_month_idx_range"] = (0, len(months) - 1)
        state["draft_month_range"] = month_indices_to_range(
            state["draft_month_idx_range"], months
        )
    applied = state.setdefault(
        "applied_filters",
        {
            "statuses": list(statuses),
            "state_names": list(state_display_options),
            "month_range": default_range,
        },
    )
    applied["month_range"] = normalize_month_range(
        applied.get("month_range", default_range), months
    )


def _set_draft_list_callback(target_key: str, values: list[str]) -> None:
    """Callback to update a draft multiselect list before the next rerun."""
    st.session_state[target_key] = list(values)


def apply_filters_state(
    statuses: list[str],
    state_display_options: list[str],
    months: list[str],
    session_state: Any | None = None,
) -> None:
    """Commit draft filter selections into applied filter state."""
    state = st.session_state if session_state is None else session_state
    if len(months) >= 2 and _is_valid_idx_range(
        state.get("draft_month_idx_range"), months
    ):
        normalized_range = month_indices_to_range(
            state["draft_month_idx_range"], months
        )
    else:
        normalized_range = normalize_month_range(
            state.get("draft_month_range"), months
        )
    state["draft_month_range"] = normalized_range
    state["applied_filters"] = {
        "statuses": list(state.get("draft_statuses", statuses)),
        "state_names": list(state.get("draft_state_names", state_display_options)),
        "month_range": normalized_range,
    }


def reset_filters_state(
    statuses: list[str],
    state_display_options: list[str],
    months: list[str],
    session_state: Any | None = None,
) -> None:
    """Callback-safe reset for both draft and applied filter states."""
    state = st.session_state if session_state is None else session_state
    default_range = normalize_month_range(None, months)
    state["draft_statuses"] = list(statuses)
    state["draft_state_names"] = list(state_display_options)
    if len(months) >= 2:
        state["draft_month_idx_range"] = (0, len(months) - 1)
    state["draft_month_range"] = default_range
    state["applied_filters"] = {
        "statuses": list(statuses),
        "state_names": list(state_display_options),
        "month_range": default_range,
    }


def has_unapplied_filter_changes(
    statuses: list[str],
    state_display_options: list[str],
    months: list[str],
    session_state: Any | None = None,
) -> bool:
    """Return True when draft filter selections differ from applied filters."""
    state = st.session_state if session_state is None else session_state
    applied = state.get("applied_filters", {})
    if len(months) >= 2 and _is_valid_idx_range(
        state.get("draft_month_idx_range"), months
    ):
        draft_range = month_indices_to_range(
            state["draft_month_idx_range"], months
        )
    else:
        draft_range = normalize_month_range(state.get("draft_month_range"), months)
    applied_range = normalize_month_range(applied.get("month_range"), months)
    return (
        list(state.get("draft_statuses", statuses))
        != list(applied.get("statuses", statuses))
        or list(state.get("draft_state_names", state_display_options))
        != list(applied.get("state_names", state_display_options))
        or draft_range != applied_range
    )


def _format_selection_summary(
    selected: list[str],
    total_count: int,
    all_label: str,
) -> str:
    if len(selected) == total_count:
        return f"{all_label} ({total_count})"
    if len(selected) == 0:
        return "None selected"
    return f"{len(selected)} selected"


def _render_inline_filters(
    df: pd.DataFrame,
) -> tuple[list[str], list[str], tuple[str, str]]:
    """Searchable dropdown multiselects with draft vs applied state and safe reset."""
    statuses = sorted(df["order_status"].dropna().unique().tolist())
    state_codes = sorted(
        df["customer_state"].dropna().unique().tolist(),
        key=get_state_display_name,
    )
    state_display_options = [get_state_display_name(code) for code in state_codes]
    months = sorted(
        m for m in df["order_month"].dropna().unique().tolist() if m != "NaT"
    )

    init_filter_state(statuses, state_display_options, months)

    draft_statuses = list(st.session_state["draft_statuses"])
    draft_state_names = list(st.session_state["draft_state_names"])

    status_summary = _format_selection_summary(
        draft_statuses, len(statuses), "All statuses"
    )
    state_summary = _format_selection_summary(
        draft_state_names, len(state_display_options), "All states"
    )

    with st.container(border=True):
        f_col1, f_col2, f_col3, f_col4, f_col5 = st.columns(
            [1.1, 1.25, 1.55, 0.72, 0.72], gap="small"
        )

        with f_col1:
            st.markdown(
                '<div class="qs-filter-label">Order Status</div>',
                unsafe_allow_html=True,
            )
            with st.popover(status_summary, use_container_width=True):
                b1, b2 = st.columns(2, gap="small")
                b1.button(
                    "Select All",
                    key="status_select_all",
                    on_click=_set_draft_list_callback,
                    args=("draft_statuses", statuses),
                    use_container_width=True,
                )
                b2.button(
                    "Clear",
                    key="status_clear_all",
                    on_click=_set_draft_list_callback,
                    args=("draft_statuses", []),
                    use_container_width=True,
                )
                st.multiselect(
                    "Order Status",
                    options=statuses,
                    key="draft_statuses",
                    format_func=lambda s: s.replace("_", " ").title(),
                    placeholder="Search or select order statuses",
                    label_visibility="collapsed",
                )

        with f_col2:
            st.markdown(
                '<div class="qs-filter-label">Customer State</div>',
                unsafe_allow_html=True,
            )
            with st.popover(state_summary, use_container_width=True):
                b1, b2 = st.columns(2, gap="small")
                b1.button(
                    "Select All",
                    key="state_select_all",
                    on_click=_set_draft_list_callback,
                    args=("draft_state_names", state_display_options),
                    use_container_width=True,
                )
                b2.button(
                    "Clear",
                    key="state_clear_all",
                    on_click=_set_draft_list_callback,
                    args=("draft_state_names", []),
                    use_container_width=True,
                )
                st.multiselect(
                    "Customer State",
                    options=state_display_options,
                    key="draft_state_names",
                    placeholder="Search or select customer states",
                    label_visibility="collapsed",
                )

        with f_col3:
            if len(months) >= 2:
                current_range = month_indices_to_range(
                    st.session_state.get("draft_month_idx_range"), months
                )
                st.session_state["draft_month_range"] = current_range
                start_label = html.escape(_format_month_label(current_range[0]))
                end_label = html.escape(_format_month_label(current_range[1]))
                min_bound = html.escape(_format_month_label(months[0]))
                max_bound = html.escape(_format_month_label(months[-1]))
                st.markdown(
                    '<div class="qs-month-header">'
                    '<div class="qs-month-chip">'
                    '<span class="qs-month-kicker">Start Month</span>'
                    f'<span class="qs-month-val">{start_label}</span>'
                    '</div>'
                    '<div class="qs-month-chip qs-month-chip-right">'
                    '<span class="qs-month-kicker">End Month</span>'
                    f'<span class="qs-month-val">{end_label}</span>'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.slider(
                    "Purchase Month Range",
                    min_value=0,
                    max_value=len(months) - 1,
                    key="draft_month_idx_range",
                    label_visibility="collapsed",
                )
                st.markdown(
                    '<div class="qs-month-bounds">'
                    f'<span>{min_bound}</span>'
                    f'<span>{max_bound}</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )

        with f_col4:
            st.markdown(
                '<div class="qs-filter-label">&nbsp;</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Apply Filters",
                key="apply_filters_btn",
                type="primary",
                on_click=apply_filters_state,
                args=(statuses, state_display_options, months),
                use_container_width=True,
            )

        with f_col5:
            st.markdown(
                '<div class="qs-filter-label">&nbsp;</div>',
                unsafe_allow_html=True,
            )
            st.button(
                "Reset Filters",
                key="reset_all_filters",
                type="secondary",
                on_click=reset_filters_state,
                args=(statuses, state_display_options, months),
                use_container_width=True,
            )

        if has_unapplied_filter_changes(statuses, state_display_options, months):
            st.markdown(
                '<div class="qs-pending-badge">Draft filters modified — click Apply Filters to update the dashboard.</div>',
                unsafe_allow_html=True,
            )

    applied = st.session_state["applied_filters"]
    applied_statuses = list(applied["statuses"])
    applied_state_codes = get_state_codes_from_names(
        list(applied["state_names"]), state_codes
    )
    applied_month_range = normalize_month_range(applied.get("month_range"), months)
    return applied_statuses, applied_state_codes, applied_month_range


def _filter_overview_df(
    df: pd.DataFrame,
    selected_statuses: list[str],
    selected_states: list[str],
    month_range: tuple[str, str],
) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    if selected_statuses:
        mask &= df["order_status"].isin(selected_statuses)
    else:
        mask &= False

    if selected_states:
        mask &= df["customer_state"].isin(selected_states)
    else:
        mask &= False

    if month_range[0] and month_range[1]:
        mask &= (df["order_month"] >= month_range[0]) & (
            df["order_month"] <= month_range[1]
        )
    return df.loc[mask].copy()


def _render_overview_charts(
    filtered_df: pd.DataFrame,
    category_df: pd.DataFrame,
    filter_sig: str = "default",
) -> None:
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown(
                '<div class="qs-panel-title">Monthly Orders Trend</div>'
                '<div class="qs-panel-sub">Distinct order volume across selected purchase months</div>',
                unsafe_allow_html=True,
            )
            if filtered_df.empty:
                st.info("No orders match the current filter selection.")
            else:
                monthly_orders = (
                    filtered_df.groupby("order_month", as_index=False)["order_id"]
                    .nunique()
                    .rename(columns={"order_id": "orders"})
                    .sort_values("order_month")
                )
                monthly_orders["month_dt"] = pd.to_datetime(
                    monthly_orders["order_month"] + "-01", errors="coerce"
                )
                fig_orders = go.Figure(
                    go.Scatter(
                        x=monthly_orders["month_dt"],
                        y=monthly_orders["orders"],
                        mode="lines+markers",
                        line=dict(color="#55B7F5", width=2.5),
                        marker=dict(color="#55B7F5", size=5),
                        fill="tozeroy",
                        fillcolor="rgba(85, 183, 245, 0.10)",
                        hovertemplate="<b>%{x|%b %Y}</b><br>Orders: %{y:,}<extra></extra>",
                    )
                )
                _apply_overview_chart_theme(
                    fig_orders, height=330, y_title="Orders"
                )
                fig_orders.update_xaxes(tickformat="%b %Y")
                st.plotly_chart(
                    fig_orders,
                    use_container_width=True,
                    key=f"overview_monthly_orders_{filter_sig}",
                    config=PLOTLY_CHART_CONFIG,
                )

    with col2:
        with st.container(border=True):
            st.markdown(
                '<div class="qs-panel-title">Monthly Item Revenue</div>'
                '<div class="qs-panel-sub">Product revenue in BRL (excluding freight)</div>',
                unsafe_allow_html=True,
            )
            if filtered_df.empty:
                st.info("No revenue records match the current filter selection.")
            else:
                monthly_rev = (
                    filtered_df.groupby("order_month", as_index=False)["item_revenue"]
                    .sum()
                    .sort_values("order_month")
                )
                monthly_rev["month_dt"] = pd.to_datetime(
                    monthly_rev["order_month"] + "-01", errors="coerce"
                )
                fig_rev = go.Figure(
                    go.Scatter(
                        x=monthly_rev["month_dt"],
                        y=monthly_rev["item_revenue"],
                        mode="lines+markers",
                        line=dict(color="#55B7F5", width=2.5),
                        marker=dict(color="#55B7F5", size=5),
                        fill="tozeroy",
                        fillcolor="rgba(85, 183, 245, 0.10)",
                        hovertemplate=(
                            "<b>%{x|%b %Y}</b><br>"
                            "Item Revenue: R$ %{y:,.2f}<extra></extra>"
                        ),
                    )
                )
                if not monthly_rev.empty:
                    peak_idx = monthly_rev["item_revenue"].idxmax()
                    peak_row = monthly_rev.loc[peak_idx]
                    fig_rev.add_trace(
                        go.Scatter(
                            x=[peak_row["month_dt"]],
                            y=[peak_row["item_revenue"]],
                            mode="markers+text",
                            marker=dict(
                                color="#F1F5F9",
                                size=9,
                                line=dict(color="#55B7F5", width=2.5),
                            ),
                            text=[
                                f"Peak: {_format_currency_compact(float(peak_row['item_revenue']))}"
                            ],
                            textposition="top center",
                            textfont=dict(color="#F1F5F9", size=11),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
                _apply_overview_chart_theme(
                    fig_rev, height=330, y_title="Item Revenue (R$)"
                )
                fig_rev.update_xaxes(tickformat="%b %Y")
                fig_rev.update_yaxes(tickprefix="R$ ")
                st.plotly_chart(
                    fig_rev,
                    use_container_width=True,
                    key=f"overview_monthly_revenue_{filter_sig}",
                    config=PLOTLY_CHART_CONFIG,
                )

    col3, col4 = st.columns(2, gap="medium")

    with col3:
        with st.container(border=True):
            st.markdown(
                '<div class="qs-panel-title">Delivery Outcome Distribution</div>'
                '<div class="qs-panel-sub">Share of filtered orders by fulfillment timeliness</div>',
                unsafe_allow_html=True,
            )
            if filtered_df.empty:
                st.info("No delivery outcome data available.")
            else:
                outcome_counts = (
                    filtered_df["delivery_outcome_label"]
                    .value_counts()
                    .reset_index()
                )
                outcome_counts.columns = ["delivery_outcome", "orders"]
                order_priority = {"Early": 0, "Late": 1, "Unknown": 2}
                outcome_counts["_sort"] = outcome_counts["delivery_outcome"].map(
                    lambda x: order_priority.get(x, 3)
                )
                outcome_counts = outcome_counts.sort_values("_sort")

                total_outcome_orders = int(outcome_counts["orders"].sum())
                fig_delivery = px.pie(
                    outcome_counts,
                    names="delivery_outcome",
                    values="orders",
                    hole=0.62,
                    color="delivery_outcome",
                    color_discrete_map={
                        "Early": "#A78BFA",
                        "Late": "#7C3AED",
                        "Unknown": "#4C1D95",
                    },
                )
                fig_delivery.update_traces(
                    sort=False,
                    textposition="inside",
                    textinfo="percent",
                    textfont=dict(color="#F1F5F9", size=12),
                    marker=dict(line=dict(color="#111923", width=2)),
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Orders: %{value:,} (%{percent})<extra></extra>"
                    ),
                )
                fig_delivery.update_layout(
                    height=330,
                    margin=dict(l=12, r=12, t=14, b=40),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(
                        family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
                        color="#F1F5F9",
                        size=12,
                    ),
                    annotations=[
                        dict(
                            text=f"<b>{total_outcome_orders:,}</b><br><span style='font-size:11px;color:#94A3B8'>Orders</span>",
                            x=0.5,
                            y=0.5,
                            font=dict(size=18, color="#F1F5F9"),
                            showarrow=False,
                        )
                    ],
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.04,
                        xanchor="center",
                        x=0.5,
                        font=dict(color="#94A3B8", size=12),
                    ),
                    hoverlabel=dict(
                        bgcolor="#151F2B",
                        bordercolor="#1E293B",
                        font_color="#F1F5F9",
                    ),
                )
                st.plotly_chart(
                    fig_delivery,
                    use_container_width=True,
                    key=f"overview_delivery_outcome_{filter_sig}",
                    config=PLOTLY_CHART_CONFIG,
                )

    with col4:
        with st.container(border=True):
            st.markdown(
                '<div class="qs-panel-title">Top Product Categories by Revenue</div>'
                '<div class="qs-panel-sub">Top 10 categories by BRL item revenue (updates with applied filters)</div>',
                unsafe_allow_html=True,
            )
            if category_df.empty:
                st.info("No product category analytics found.")
            else:
                ordered_cat = category_df.iloc[::-1].copy()
                max_rev = float(ordered_cat["item_revenue"].max())
                bar_colors = [
                    "#55B7F5" if float(val) == max_rev else "rgba(85, 183, 245, 0.56)"
                    for val in ordered_cat["item_revenue"]
                ]
                fig_cat = go.Figure(
                    go.Bar(
                        x=ordered_cat["item_revenue"],
                        y=ordered_cat["category_label"],
                        orientation="h",
                        marker=dict(color=bar_colors, line=dict(width=0)),
                        text=[
                            _format_currency_compact(float(v))
                            for v in ordered_cat["item_revenue"]
                        ],
                        textposition="outside",
                        textfont=dict(color="#CBD5E1", size=11),
                        cliponaxis=False,
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Item Revenue: R$ %{x:,.2f}<extra></extra>"
                        ),
                    )
                )
                _apply_overview_chart_theme(
                    fig_cat,
                    height=330,
                    x_title="Item Revenue (R$)",
                    show_x_grid=True,
                    show_y_grid=False,
                )
                fig_cat.update_layout(
                    bargap=0.28,
                    margin=dict(l=12, r=72, t=14, b=24),
                )
                fig_cat.update_xaxes(tickprefix="R$ ")
                st.plotly_chart(
                    fig_cat,
                    use_container_width=True,
                    key=f"overview_top_categories_{filter_sig}",
                    config=PLOTLY_CHART_CONFIG,
                )


def _run_copilot_pipeline(question: str) -> dict[str, Any]:
    """Execute Planner -> SQL Generator -> Validator -> Executor -> Viz -> Insights."""
    plan = plan_analysis(question)
    if not isinstance(plan, AnalysisPlan):
        raise ValueError(
            f"Planner returned an invalid plan object: {type(plan).__name__}"
        )
    if not plan.answerable:
        return {
            "status": "unsupported",
            "question": question,
            "plan": plan,
        }

    raw_sql = generate_sql(question, plan=plan)
    try:
        validated = validate_sql_for_execution(raw_sql)
    except ValueError as exc:
        return {
            "status": "validation_error",
            "question": question,
            "plan": plan,
            "raw_sql": raw_sql,
            "error": str(exc),
        }

    validated_sql = validated.display_sql
    query_result: QueryResult = execute_query_with_metadata(validated.execution_sql)
    display_df = format_display_dataframe(query_result.dataframe)

    viz_decision = select_visualization(
        question=question,
        plan=plan,
        dataframe=display_df,
    )
    chart_fig = None
    if viz_decision.should_display:
        chart_fig = build_chart(
            decision=viz_decision,
            display_df=display_df,
        )

    insights: AnalyticsInsights | None = None
    insights_error: str | None = None
    insight_cards = []
    try:
        insights = generate_insights(
            question=question,
            plan=plan,
            dataframe=display_df,
            sql=validated_sql,
            truncated=query_result.truncated,
        )
        insight_cards = build_insight_cards(insights, display_df)
    except Exception as exc:  # noqa: BLE001 - isolate insight failure from table/chart
        insights_error = str(exc)

    return {
        "status": "ok",
        "question": question,
        "plan": plan,
        "raw_sql": raw_sql,
        "validated_sql": validated_sql,
        "query_result": query_result,
        "display_df": display_df,
        "viz_decision": viz_decision,
        "chart_fig": chart_fig,
        "insights": insights,
        "insight_cards": insight_cards,
        "insights_error": insights_error,
    }


def _render_investigation_report(report: InvestigationReport) -> None:
    """Render a multi-step Deep Investigation report and per-task evidence trail."""
    completed = sum(1 for ev in report.evidence if ev.status == "ok")
    total_tasks = len(report.evidence)
    meta_label = (
        f"Deep Investigation · {completed}/{total_tasks} tasks succeeded · "
        f"{report.sql_executions_total} SQL queries"
    )
    if report.used_fallback_synthesis:
        meta_label += " · deterministic verification fallback"

    st.markdown(
        '<div class="qs-result-banner">'
        '<div class="qs-result-kicker">Autonomous Business Investigation</div>'
        f'<div class="qs-result-question">{html.escape(report.question, quote=True)}</div>'
        f'<div class="qs-result-meta">{html.escape(meta_label, quote=True)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if not report.investigation_plan.answerable:
        st.warning(
            report.investigation_plan.reason
            or "This investigation cannot be answered with the exposed schema."
        )
        return

    st.markdown(
        '<div class="qs-summary-box">'
        '<div class="qs-summary-label">Executive Summary</div>'
        f'<div class="qs-summary-text">{html.escape(report.executive_summary, quote=True)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if report.key_findings:
        finding_items = "".join(
            "<li>"
            f"<strong>[{html.escape(', '.join(f.evidence_task_ids), quote=True)}]</strong> "
            f"{html.escape(f.claim, quote=True)}"
            "</li>"
            for f in report.key_findings
        )
        st.markdown(
            '<div class="qs-findings-box">'
            '<div class="qs-summary-label">Verified Key Findings</div>'
            f'<ul class="qs-findings-list">{finding_items}</ul>'
            "</div>",
            unsafe_allow_html=True,
        )

    ev_col1, ev_col2 = st.columns(2, gap="medium")
    with ev_col1:
        if report.supporting_numerical_evidence:
            items_html = "".join(
                f"<li>{html.escape(x, quote=True)}</li>"
                for x in report.supporting_numerical_evidence
            )
            st.markdown(
                '<div class="qs-findings-box">'
                '<div class="qs-summary-label">Supporting Numerical Evidence</div>'
                f'<ul class="qs-findings-list">{items_html}</ul>'
                "</div>",
                unsafe_allow_html=True,
            )
    with ev_col2:
        if report.segment_comparisons:
            comp_html = "".join(
                f"<li>{html.escape(x, quote=True)}</li>"
                for x in report.segment_comparisons
            )
            st.markdown(
                '<div class="qs-findings-box">'
                '<div class="qs-summary-label">Segment Comparisons</div>'
                f'<ul class="qs-findings-list">{comp_html}</ul>'
                "</div>",
                unsafe_allow_html=True,
            )

    rec_col1, rec_col2 = st.columns(2, gap="medium")
    with rec_col1:
        if report.business_recommendations:
            rec_html = "".join(
                f"<li>{html.escape(x, quote=True)}</li>"
                for x in report.business_recommendations
            )
            st.markdown(
                '<div class="qs-findings-box">'
                '<div class="qs-summary-label">Business Recommendations</div>'
                f'<ul class="qs-findings-list">{rec_html}</ul>'
                "</div>",
                unsafe_allow_html=True,
            )
    with rec_col2:
        if report.limitations_and_uncertainties:
            st.markdown(
                render_data_caveats(report.limitations_and_uncertainties),
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="qs-subblock-title">Investigation Plan &amp; Evidence Trail</div>',
        unsafe_allow_html=True,
    )
    for idx, ev in enumerate(report.evidence):
        status_label = ev.status.upper()
        expander_title = (
            f"{ev.task.task_id} [{status_label}] — {ev.task.subquestion}"
        )
        with st.expander(expander_title, expanded=(idx == 0 and ev.status == "ok")):
            st.caption(f"Rationale: {ev.task.rationale} · Target table: {ev.task.table}")
            if ev.status != "ok":
                st.warning(f"Task {ev.status}: {ev.error or 'No result produced.'}")
                if ev.raw_sql:
                    st.code(ev.raw_sql, language="sql")
                continue

            if ev.validated_sql:
                st.code(ev.validated_sql, language="sql")

            if ev.display_df is not None and not ev.display_df.empty:
                if ev.chart_fig is not None and ev.viz_decision and ev.viz_decision.should_display:
                    t_col, c_col = st.columns([1, 1.25], gap="medium")
                    with t_col:
                        st.dataframe(
                            ev.display_df,
                            use_container_width=True,
                            hide_index=True,
                            key=f"inv_table_{ev.task.task_id}_{idx}",
                        )
                    with c_col:
                        base_key = make_chart_key(
                            ev.validated_sql or "",
                            ev.display_df,
                            question=f"{ev.task.task_id}:{ev.task.subquestion}",
                        )
                        st.plotly_chart(
                            ev.chart_fig,
                            use_container_width=True,
                            key=f"inv_chart_{ev.task.task_id}_{idx}_{base_key}",
                            config=PLOTLY_CHART_CONFIG,
                        )
                else:
                    st.dataframe(
                        ev.display_df,
                        use_container_width=True,
                        hide_index=True,
                        key=f"inv_table_{ev.task.task_id}_{idx}",
                    )


def _render_copilot_result(result: dict[str, Any]) -> None:
    status = result.get("status")
    if status == "investigation":
        _render_investigation_report(result["report"])
        return
    question = str(result.get("question", ""))
    plan: AnalysisPlan | None = result.get("plan")

    if status == "unsupported":
        reason = (
            plan.reason
            if plan and plan.reason
            else "This question cannot be answered with the current analytics tables."
        )
        st.warning(f"Unable to answer with current schema: {reason}")
        if plan:
            with st.expander("View Analysis Plan", expanded=False):
                st.json(plan.to_dict())
        return

    if status == "validation_error":
        st.error(f"SQL safety validation blocked execution: {result.get('error')}")
        if plan:
            with st.expander("View Analysis Plan", expanded=False):
                st.json(plan.to_dict())
        if result.get("raw_sql"):
            with st.expander("View Generated SQL", expanded=False):
                st.code(result["raw_sql"], language="sql")
        return

    query_result: QueryResult = result["query_result"]
    display_df: pd.DataFrame = result["display_df"]
    viz_decision = result["viz_decision"]
    chart_fig = result["chart_fig"]
    insights: AnalyticsInsights | None = result["insights"]
    insight_cards = result["insight_cards"]
    insights_error: str | None = result["insights_error"]
    validated_sql: str = result["validated_sql"]

    row_count = len(display_df)
    badge_text = f"{row_count} row{'s' if row_count != 1 else ''}"
    if query_result.truncated:
        badge_text += " · capped at 100"

    st.markdown(
        '<div class="qs-result-banner">'
        '<div class="qs-result-kicker">Analysis Result</div>'
        f'<div class="qs-result-question">{html.escape(question, quote=True)}</div>'
        f'<div class="qs-result-meta">{html.escape(badge_text, quote=True)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if query_result.truncated:
        st.info("Showing the first 100 rows. Additional rows were omitted.")

    if display_df.empty:
        st.info("The query executed successfully but returned no matching rows.")

    if insights is not None:
        if insights.executive_summary:
            st.markdown(
                '<div class="qs-summary-box">'
                '<div class="qs-summary-label">Executive Summary</div>'
                f'<div class="qs-summary-text">{html.escape(insights.executive_summary, quote=True)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        if insights.key_findings:
            bullets = "".join(
                f"<li>{html.escape(item, quote=True)}</li>"
                for item in insights.key_findings
            )
            st.markdown(
                '<div class="qs-findings-box">'
                '<div class="qs-summary-label">Key Findings</div>'
                f'<ul class="qs-findings-list">{bullets}</ul>'
                "</div>",
                unsafe_allow_html=True,
            )
    elif insights_error:
        st.warning(f"Business insights unavailable for this query: {insights_error}")

    if not display_df.empty:
        if chart_fig is not None and viz_decision.should_display:
            tbl_col, chart_col = st.columns([1, 1.25], gap="medium")
            with tbl_col:
                with st.container(border=True):
                    st.markdown(
                        '<div class="qs-panel-title">Query Results</div>',
                        unsafe_allow_html=True,
                    )
                    st.dataframe(display_df, use_container_width=True, hide_index=True)
            with chart_col:
                with st.container(border=True):
                    st.markdown(
                        '<div class="qs-panel-title">Visualization</div>',
                        unsafe_allow_html=True,
                    )
                    chart_key = make_chart_key(
                        validated_sql, display_df, question=question
                    )
                    st.plotly_chart(
                        chart_fig,
                        use_container_width=True,
                        key=chart_key,
                        config=PLOTLY_CHART_CONFIG,
                    )
        else:
            with st.container(border=True):
                st.markdown(
                    '<div class="qs-panel-title">Query Results</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(display_df, use_container_width=True, hide_index=True)
                if viz_decision and viz_decision.reason:
                    st.caption(f"Chart omitted: {viz_decision.reason}")

    if insight_cards:
        st.markdown(
            '<div class="qs-subblock-title">AI Business Insights</div>',
            unsafe_allow_html=True,
        )
        st.markdown(render_insight_cards(insight_cards), unsafe_allow_html=True)

    if insights is not None and insights.data_limitations:
        st.markdown(
            render_data_caveats(insights.data_limitations),
            unsafe_allow_html=True,
        )

    tech_col1, tech_col2 = st.columns(2, gap="medium")
    with tech_col1:
        if plan is not None:
            with st.expander("View Analysis Plan", expanded=False):
                st.json(plan.to_dict())
    with tech_col2:
        with st.expander("View Generated & Validated SQL", expanded=False):
            st.code(validated_sql, language="sql")


def main() -> None:
    st.markdown(get_dashboard_css(), unsafe_allow_html=True)

    df = load_data()

    st.markdown(
        render_brand_header(
            dataset_range=_format_dataset_range(df),
            total_orders_label=f"{len(df):,} orders",
        ),
        unsafe_allow_html=True,
    )

    selected_statuses, selected_states, month_range = _render_inline_filters(df)
    filtered_df = _filter_overview_df(
        df, selected_statuses, selected_states, month_range
    )

    all_statuses_count = int(df["order_status"].dropna().nunique())
    all_states_count = int(df["customer_state"].dropna().nunique())
    all_months = sorted(
        m for m in df["order_month"].dropna().unique().tolist() if m != "NaT"
    )
    full_month_range = (
        (all_months[0], all_months[-1]) if len(all_months) >= 2 else ("", "")
    )
    is_filtered = (
        len(selected_statuses) != all_statuses_count
        or len(selected_states) != all_states_count
        or tuple(month_range) != full_month_range
    )
    category_df = load_category_overview(
        selected_statuses=tuple(sorted(selected_statuses)),
        selected_states=tuple(sorted(selected_states)),
        month_range=tuple(month_range),
        is_filtered=is_filtered,
    )
    filter_sig = str(
        hash((tuple(sorted(selected_statuses)), tuple(sorted(selected_states)), tuple(month_range)))
    )

    delivered_orders = int(
        filtered_df.loc[filtered_df["order_status"] == "delivered", "order_id"].nunique()
    )

    with st.expander("Filter Diagnostics", expanded=False):
        st.json(
            {
                "draft_order_statuses": list(st.session_state.get("draft_statuses", [])),
                "applied_order_statuses": list(selected_statuses),
                "draft_customer_states": list(st.session_state.get("draft_state_names", [])),
                "applied_customer_states": list(selected_states),
                "draft_month_range": list(st.session_state.get("draft_month_range", ())),
                "applied_month_range": list(month_range),
                "total_rows_before_filtering": int(len(df)),
                "total_rows_after_filtering": int(len(filtered_df)),
                "matching_delivered_orders": delivered_orders,
            }
        )

    # Executive Overview
    _render_section_heading(
        "Executive Overview",
        "Core marketplace fulfillment, product revenue, and customer satisfaction metrics.",
        anchor="overview",
    )

    total_filtered = len(filtered_df)
    delivered_pct = (delivered_orders / total_filtered * 100.0) if total_filtered else 0.0
    total_revenue = float(filtered_df["item_revenue"].fillna(0).sum())
    avg_order_rev = (total_revenue / total_filtered) if total_filtered else 0.0
    valid_reviews = filtered_df["average_review_score"].dropna()
    avg_review = float(valid_reviews.mean()) if not valid_reviews.empty else None

    kpi_items = [
        {
            "label": "Delivered Orders",
            "value": f"{delivered_orders:,}",
            "context": (
                f"{delivered_pct:.1f}% of {total_filtered:,} filtered orders"
                if total_filtered
                else "No orders in current filter"
            ),
            "icon": "orders",
            "teal": True,
        },
        {
            "label": "Item Revenue",
            "value": _format_currency_compact(total_revenue),
            "context": (
                f"Avg R$ {avg_order_rev:,.2f} per filtered order"
                if total_filtered
                else "No revenue in current filter"
            ),
            "icon": "revenue",
            "teal": False,
        },
        {
            "label": "Average Review Score",
            "value": f"{avg_review:.2f} / 5" if avg_review is not None else "N/A",
            "context": f"Based on {len(valid_reviews):,} reviewed orders",
            "icon": "star",
            "teal": True,
        },
    ]
    st.markdown(render_kpi_cards(kpi_items), unsafe_allow_html=True)

    # Analytics Overview
    _render_section_heading(
        "Analytics Overview",
        "Monthly order volume, item revenue, delivery outcomes, and top product categories.",
        anchor="analytics",
    )
    _render_overview_charts(filtered_df, category_df, filter_sig=filter_sig)

    # Ask QuerySense AI Copilot
    _render_section_heading(
        "Ask QuerySense",
        "Ask natural-language questions across order_analytics, category_analytics, and "
        "category_monthly_analytics. Choose Quick Analysis or multi-step Deep Investigation.",
        anchor="ask-querysense",
    )

    if "copilot_question" not in st.session_state:
        st.session_state["copilot_question"] = ""

    triggered_question: str | None = None

    with st.container(border=True):
        copilot_mode = st.radio(
            "Analysis Mode",
            options=["Quick Analysis", "Deep Investigation"],
            horizontal=True,
            key="copilot_mode",
        )
        st.markdown(
            '<div class="qs-suggestions-label">Suggested questions</div>',
            unsafe_allow_html=True,
        )
        s_cols = st.columns(2, gap="small")
        for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
            with s_cols[idx]:
                if st.button(
                    suggestion,
                    key=f"suggested_q_{idx}",
                    use_container_width=True,
                ):
                    st.session_state["copilot_question"] = suggestion
                    triggered_question = suggestion

        with st.form("ask_querysense_form", clear_on_submit=False):
            q_col, btn_col = st.columns([6, 1], gap="small")
            with q_col:
                user_question = st.text_input(
                    "Business question",
                    key="copilot_question",
                    label_visibility="collapsed",
                    placeholder="e.g. Why did revenue decline, and which categories or states were affected?",
                )
            with btn_col:
                submitted = st.form_submit_button(
                    "Analyze", type="primary", use_container_width=True
                )

    active_question = triggered_question if triggered_question is not None else (
        user_question.strip() if submitted else None
    )
    if active_question is not None:
        st.session_state.pop("copilot_result", None)
        if not active_question:
            st.warning("Please enter an analytics question before clicking Analyze.")
        elif copilot_mode == "Deep Investigation":
            progress_bar = st.progress(0, text="Planning multi-step investigation...")
            try:
                def _on_progress(message: str, step: int, total: int) -> None:
                    pct = int(min(100, max(10, round((step / max(total, 1)) * 90))))
                    progress_bar.progress(pct, text=message)

                report = run_investigation(
                    active_question,
                    progress_callback=_on_progress,
                )
                progress_bar.progress(100, text="Investigation complete.")
                st.session_state["copilot_result"] = {
                    "status": "investigation",
                    "report": report,
                }
            except Exception as exc:  # noqa: BLE001 - surface clean error in UI
                progress_bar.empty()
                st.error(f"Deep investigation failed: {exc}")
        else:
            with st.spinner("Planning analysis, generating SQL, and synthesizing insights..."):
                try:
                    st.session_state["copilot_result"] = _run_copilot_pipeline(
                        active_question
                    )
                except Exception as exc:  # noqa: BLE001 - surface clean error in UI
                    st.error(f"Analysis failed: {exc}")

    if "copilot_result" in st.session_state and st.session_state["copilot_result"]:
        _render_copilot_result(st.session_state["copilot_result"])


if __name__ == "__main__":
    main()
