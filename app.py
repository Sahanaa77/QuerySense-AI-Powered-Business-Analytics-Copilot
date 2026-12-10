
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from analytics_agent import generate_insights
from planner_agent import plan_analysis
from result_presenter import (
    build_chart,
    format_display_dataframe,
    make_chart_key,
)
from sql_generator import generate_sql
from sql_validator import validate_sql_for_execution
from query_executor import execute_query_with_metadata
from visualization_agent import select_visualization


# -------------------------------
# Page configuration
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "querysense.duckdb"

st.set_page_config(
    page_title="QuerySense | Analytics Copilot",
    page_icon="📊",
    layout="wide",
)


# -------------------------------
# Database connection
# -------------------------------
@st.cache_data
def load_data():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database not found. Run: python setup_database.py"
        )

    con = duckdb.connect(str(DB_PATH), read_only=True)

    try:
        query = """
        SELECT
            order_id,
            order_status,
            CAST(order_purchase_timestamp AS TIMESTAMP)
                AS purchase_timestamp,
            item_revenue,
            delivery_outcome,
            average_review_score
        FROM order_analytics
        """

        df = con.execute(query).df()
    finally:
        con.close()

    df["purchase_timestamp"] = pd.to_datetime(
        df["purchase_timestamp"], errors="coerce"
    )

    df["item_revenue"] = pd.to_numeric(
        df["item_revenue"], errors="coerce"
    )

    return df


# -------------------------------
# App interface
# -------------------------------
st.title("📊 QuerySense")
st.caption("Evidence-Grounded AI Analytics Copilot")

st.markdown(
    "Explore e-commerce performance using real data from the "
    "Olist Brazilian e-commerce dataset."
)

try:
    df = load_data()
except Exception as error:
    st.error(f"Could not load analytics data: {error}")
    st.stop()


# -------------------------------
# Sidebar filters
# -------------------------------
st.sidebar.header("Filters")

statuses = sorted(
    df["order_status"].dropna().unique().tolist()
)

selected_statuses = st.sidebar.multiselect(
    "Order status",
    options=statuses,
    default=["delivered"] if "delivered" in statuses else statuses,
)

filtered_df = df[
    df["order_status"].isin(selected_statuses)
].copy()

valid_dates = filtered_df["purchase_timestamp"].dropna()

if not valid_dates.empty:
    min_date = valid_dates.min().date()
    max_date = valid_dates.max().date()

    date_range = st.sidebar.date_input(
        "Purchase date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range

        filtered_df = filtered_df[
            filtered_df["purchase_timestamp"].dt.date.between(
                start_date, end_date
            )
        ]


# -------------------------------
# KPI cards
# -------------------------------
total_orders = filtered_df["order_id"].nunique()
total_revenue = filtered_df["item_revenue"].sum(min_count=1)
average_review = filtered_df["average_review_score"].mean()

col1, col2, col3 = st.columns(3)

col1.metric("Total Orders", f"{total_orders:,}")

col2.metric(
    "Item Revenue",
    f"R$ {total_revenue:,.2f}"
    if pd.notna(total_revenue)
    else "N/A",
)

col3.metric(
    "Average Review Score",
    f"{average_review:.2f} / 5"
    if pd.notna(average_review)
    else "N/A",
)

st.divider()


# -------------------------------
# Monthly order and revenue trends
# -------------------------------
st.subheader("Monthly Performance")

monthly_df = filtered_df.dropna(
    subset=["purchase_timestamp"]
).copy()

if not monthly_df.empty:
    monthly_df["month"] = (
        monthly_df["purchase_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        monthly_df.groupby("month", as_index=False)
        .agg(
            total_orders=("order_id", "nunique"),
            item_revenue=("item_revenue", "sum"),
        )
        .sort_values("month")
    )

    left, right = st.columns(2)

    with left:
        fig_orders = px.line(
            monthly,
            x="month",
            y="total_orders",
            markers=True,
            title="Orders Over Time",
            labels={
                "month": "Month",
                "total_orders": "Total Orders",
            },
        )

        fig_orders.update_layout(template="plotly_white")
        st.plotly_chart(fig_orders, width="stretch")

    with right:
        fig_revenue = px.bar(
            monthly,
            x="month",
            y="item_revenue",
            title="Item Revenue Over Time",
            labels={
                "month": "Month",
                "item_revenue": "Item Revenue (R$)",
            },
        )

        fig_revenue.update_layout(template="plotly_white")
        st.plotly_chart(fig_revenue, width="stretch")

else:
    st.info("No orders match the selected filters.")


# -------------------------------
# Delivery outcomes
# -------------------------------
st.subheader("Delivery Outcomes")

delivered_df = filtered_df[
    filtered_df["order_status"] == "delivered"
]

delivery_counts = (
    delivered_df["delivery_outcome"]
    .fillna("unknown")
    .value_counts()
    .rename_axis("outcome")
    .reset_index(name="orders")
)

left, right = st.columns(2)

with left:
    if not delivery_counts.empty:
        fig_delivery = px.pie(
            delivery_counts,
            names="outcome",
            values="orders",
            title="Delivery Outcomes",
            hole=0.45,
        )

        fig_delivery.update_layout(template="plotly_white")
        st.plotly_chart(fig_delivery, width="stretch")
    else:
        st.info("No delivered orders match these filters.")

with right:
    st.markdown("**Delivery outcome counts**")
    st.dataframe(
        delivery_counts,
        hide_index=True,
        width="stretch",
    )


# -------------------------------
# Data preview
# -------------------------------
with st.expander("Explore filtered order data"):
    st.dataframe(
        filtered_df.head(100),
        hide_index=True,
        width="stretch",
    )

st.caption(
    "Source: Olist Brazilian E-commerce Dataset. "
    "Item revenue is based on item prices and excludes freight. "
    "Descriptive analytics do not establish causation."
)


# -------------------------------
# AI Analytics Copilot
# -------------------------------
st.divider()

st.header("🤖 Ask QuerySense")

st.write(
    "Ask questions about your e-commerce data in plain English. "
    "QuerySense generates SQL, validates it, and displays the results."
)

with st.form("ai_query_form"):
    question = st.text_input(
        "Your question",
        placeholder=(
            "Which order statuses have the highest number of orders?"
        ),
    )

    analyze_clicked = st.form_submit_button(
        "Analyze",
        type="primary",
    )

if analyze_clicked:
    if not question.strip():
        st.warning("Please enter a question first.")

    else:
        try:
            # Step 1: Plan the analysis using the Planner Agent.
            with st.spinner("Planning analysis..."):
                analysis_plan = plan_analysis(question)

            with st.expander("View analysis plan"):
                st.json(analysis_plan.to_dict())

            if not analysis_plan.answerable:
                reason_suffix = (
                    f" ({analysis_plan.reason})"
                    if analysis_plan.reason
                    else ""
                )
                st.warning(
                    "This question cannot be answered using the "
                    f"available analytics table{reason_suffix}. "
                    "Try another question."
                )
                st.stop()

            # Step 2: Generate SQL using Gemini guided by the plan.
            with st.spinner("Generating SQL with Gemini..."):
                generated_sql = generate_sql(question, plan=analysis_plan)

            if generated_sql.strip().upper() == "INVALID":
                st.warning(
                    "This question cannot be answered using the "
                    "available analytics table. Try another question."
                )
                st.stop()

            # Step 3: Validate the generated SQL.
            with st.spinner("Validating SQL..."):
                validated_query = validate_sql_for_execution(generated_sql)

            st.success("SQL validation passed.")

            with st.expander("View generated SQL"):
                st.code(validated_query.display_sql, language="sql")

            # Step 4: Execute through the shared query executor.
            with st.spinner("Querying the Olist database..."):
                query_result = execute_query_with_metadata(
                    validated_query.execution_sql
                )
                result = query_result.dataframe

            # Step 5: Display results.
            st.subheader("Query Results")

            if result.empty:
                st.info("The query returned no results.")

            else:
                if query_result.truncated:
                    st.info(
                        "Showing the first 100 rows. "
                        "Additional rows were omitted."
                    )

                display_df = format_display_dataframe(result)

                st.dataframe(
                    display_df,
                    hide_index=True,
                    width="stretch",
                )

                # Select and build visualization directly from the displayed table.
                viz_decision = select_visualization(
                    question=question,
                    plan=analysis_plan,
                    dataframe=display_df,
                )
                if viz_decision.should_display:
                    fig = build_chart(viz_decision, display_df)
                    if fig is not None:
                        chart_key = make_chart_key(
                            f"{viz_decision.chart_type}|{viz_decision.scale_mode}|{viz_decision.y_columns}|{validated_query.display_sql}",
                            display_df,
                        )

                        st.subheader("Visualization")
                        st.plotly_chart(
                            fig,
                            width="stretch",
                            theme="streamlit",
                            key=chart_key,
                        )
                        if viz_decision.scale_mode == "separate_axes":
                            st.caption(
                                "Metrics use substantially different scales and "
                                "are shown on separate axes."
                            )

            st.caption(
                "Results are computed from your local Olist database. "
                "Charts are automatically selected using basic rules."
            )

            # Step 6: Generate grounded business insights from results.
            insights_df = result if result.empty else display_df
            st.subheader("AI Business Insights")
            try:
                with st.spinner("Generating business insights..."):
                    insights = generate_insights(
                        question=question,
                        plan=analysis_plan,
                        dataframe=insights_df,
                        sql=validated_query.display_sql,
                        truncated=query_result.truncated,
                    )

                st.markdown("**Executive summary**")
                st.write(insights.executive_summary)

                st.markdown("**Key findings**")
                for finding in insights.key_findings:
                    st.markdown(f"- {finding}")

                if (
                    insights.patterns_and_trends
                    or insights.numerical_observations
                    or insights.highest_and_lowest.get("highest")
                    or insights.highest_and_lowest.get("lowest")
                ):
                    with st.expander("Detailed patterns and extremes"):
                        hl = insights.highest_and_lowest
                        if hl.get("highest") or hl.get("lowest"):
                            st.markdown(
                                f"- **Highest:** {hl.get('highest') or 'N/A'}"
                            )
                            st.markdown(
                                f"- **Lowest:** {hl.get('lowest') or 'N/A'}"
                            )
                        if hl.get("summary"):
                            st.caption(hl["summary"])
                        if insights.patterns_and_trends:
                            st.markdown("**Patterns and trends**")
                            for pattern in insights.patterns_and_trends:
                                st.markdown(f"- {pattern}")
                        if insights.numerical_observations:
                            st.markdown("**Numerical observations**")
                            for obs in insights.numerical_observations:
                                st.markdown(f"- {obs}")

                st.markdown("**Business implications**")
                for implication in insights.business_implications:
                    st.markdown(f"- {implication}")

                st.markdown("**Recommendations**")
                for recommendation in insights.recommendations:
                    st.markdown(f"- {recommendation}")

                st.markdown("**Data limitations**")
                for limitation in insights.data_limitations:
                    st.markdown(f"- {limitation}")

            except Exception as insights_error:
                st.warning(
                    "Could not generate AI business insights for this result."
                )
                with st.expander("Insights error details"):
                    st.code(str(insights_error))

        except Exception as error:
            st.error(
                "QuerySense could not complete this query. "
                "Try rephrasing your question."
            )

            with st.expander("Technical error details"):
                st.code(str(error))
