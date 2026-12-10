from pathlib import Path
import unittest

import pandas as pd

from planner_agent import AnalysisPlan
from query_executor import execute_query
from result_presenter import build_chart, format_display_dataframe
from sql_validator import validate_sql
import visualization_agent
from visualization_agent import VisualizationDecision, select_visualization


class TestVisualizationAgent(unittest.TestCase):

    def test_categorical_data_selects_horizontal_or_vertical_bar_and_keeps_state_labels(self):
        # 10-row state comparison -> horizontal bar with readable Brazilian state names
        safe_sql = validate_sql(
            """
            SELECT
                customer_state,
                ROUND(AVG(delivery_delay_days), 2) AS avg_delay_days
            FROM order_analytics
            WHERE delivery_outcome = 'late'
              AND delivery_delay_days IS NOT NULL
            GROUP BY customer_state
            ORDER BY avg_delay_days DESC
            LIMIT 10
            """
        )
        raw_df = execute_query(safe_sql)
        display_df = format_display_dataframe(raw_df)
        plan = AnalysisPlan(
            objective="Top 10 states by average late delivery delay",
            answerable=True,
            metrics=["delivery_delay_days"],
            dimensions=["customer_state"],
            aggregation="avg",
            sort_by="metric",
            sort_direction="desc",
            limit=10,
        )

        decision = select_visualization(
            question="Among late deliveries, which customer states have the highest average delivery delay in days?",
            plan=plan,
            dataframe=display_df,
        )

        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "horizontal_bar")
        self.assertEqual(decision.orientation, "h")
        self.assertEqual(decision.x_column, "avg_delay_days")
        self.assertEqual(decision.y_column, "customer_state")
        self.assertEqual(decision.category_order, display_df["customer_state"].tolist())
        # Ensure genuine numeric delay days are NOT misclassified as time-series.
        self.assertNotEqual(decision.chart_type, "line")

        fig = build_chart(decision, display_df)
        self.assertIsNotNone(fig)
        trace = fig.data[0]
        self.assertEqual(list(trace.y), display_df["customer_state"].tolist())
        self.assertEqual(list(trace.x), display_df["avg_delay_days"].tolist())
        self.assertTrue(any("(" in label and ")" in label for label in trace.y))
        self.assertEqual(fig.layout.paper_bgcolor, "rgba(0,0,0,0)")
        self.assertEqual(fig.layout.plot_bgcolor, "rgba(0,0,0,0)")

        # Compact categorical data (<=5 categories, short labels) -> vertical bar
        compact_df = pd.DataFrame({
            "delivery_outcome": ["on_time", "late", "unknown"],
            "total_orders": [85000, 7500, 500],
        })
        compact_decision = select_visualization(
            question="Compare order counts by delivery outcome",
            plan=None,
            dataframe=compact_df,
        )
        self.assertTrue(compact_decision.should_display)
        self.assertEqual(compact_decision.chart_type, "vertical_bar")
        self.assertEqual(compact_decision.orientation, "v")
        compact_fig = build_chart(compact_decision, compact_df)
        self.assertEqual(
            list(compact_fig.data[0].x),
            compact_df["delivery_outcome"].tolist(),
        )
        self.assertEqual(
            list(compact_fig.data[0].y),
            compact_df["total_orders"].tolist(),
        )

    def test_genuine_time_series_selects_line_chart(self):
        ts_df = pd.DataFrame({
            "purchase_month": ["2018-03", "2018-01", "2018-02"],
            "total_orders": [7200, 6100, 6800],
        })
        plan = AnalysisPlan(
            objective="Monthly order volume",
            answerable=True,
            metrics=["order_id"],
            dimensions=["order_purchase_timestamp"],
            aggregation="count",
        )

        decision = select_visualization(
            question="How do total orders trend by month?",
            plan=plan,
            dataframe=ts_df,
        )

        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "line")
        self.assertEqual(decision.x_column, "purchase_month")
        self.assertEqual(decision.y_column, "total_orders")

        fig = build_chart(decision, ts_df)
        self.assertIsNotNone(fig)
        self.assertEqual(
            list(fig.data[0].x),
            ["2018-01", "2018-02", "2018-03"],
        )
        self.assertEqual(
            list(fig.data[0].y),
            [6100, 6800, 7200],
        )

        # Datetime dtype column should also produce a line chart.
        dt_df = pd.DataFrame({
            "order_date": pd.to_datetime(["2018-01-01", "2018-01-02", "2018-01-03"]),
            "item_revenue": [1200.5, 1450.0, 980.25],
        })
        dt_decision = select_visualization("Daily revenue", None, dt_df)
        self.assertEqual(dt_decision.chart_type, "line")
        self.assertIsNotNone(build_chart(dt_decision, dt_df))

    def test_part_to_whole_data_selects_pie_chart(self):
        share_df = pd.DataFrame({
            "delivery_outcome": ["on_time", "late", "early"],
            "total_orders": [60000, 8000, 32000],
        })
        plan = AnalysisPlan(
            objective="Share of orders by delivery outcome",
            answerable=True,
            metrics=["order_id"],
            dimensions=["delivery_outcome"],
            aggregation="count",
        )

        decision = select_visualization(
            question="What is the percentage share of orders by delivery outcome?",
            plan=plan,
            dataframe=share_df,
        )

        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "pie")
        self.assertEqual(decision.x_column, "delivery_outcome")
        self.assertEqual(decision.y_column, "total_orders")

        fig = build_chart(decision, share_df)
        self.assertIsNotNone(fig)
        self.assertEqual(list(fig.data[0].labels), share_df["delivery_outcome"].tolist())
        self.assertEqual(list(fig.data[0].values), share_df["total_orders"].tolist())

        # Average/negative values must NOT pick a pie chart even with 'share' wording.
        avg_df = pd.DataFrame({
            "order_status": ["delivered", "shipped", "canceled"],
            "avg_delay_days": [-11.2, 2.1, 4.5],
        })
        avg_decision = select_visualization(
            question="What is the percentage breakdown of avg delay?",
            plan=None,
            dataframe=avg_df,
        )
        self.assertNotEqual(avg_decision.chart_type, "pie")

    def test_numeric_relationship_selects_scatter_plot(self):
        scatter_df = pd.DataFrame({
            "item_revenue": [100.0, 250.0, 400.0, 150.0],
            "total_freight": [15.0, 22.5, 35.0, 18.0],
        })
        decision = select_visualization(
            question="What is the relationship between item revenue and total freight?",
            plan=None,
            dataframe=scatter_df,
        )

        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "scatter")
        self.assertEqual(decision.x_column, "item_revenue")
        self.assertEqual(decision.y_column, "total_freight")

        fig = build_chart(decision, scatter_df)
        self.assertIsNotNone(fig)
        self.assertEqual(list(fig.data[0].x), scatter_df["item_revenue"].tolist())
        self.assertEqual(list(fig.data[0].y), scatter_df["total_freight"].tolist())

    def test_unsuitable_and_empty_data_return_no_chart(self):
        # Empty DataFrame
        empty_decision = select_visualization("Orders", None, pd.DataFrame())
        self.assertFalse(empty_decision.should_display)
        self.assertEqual(empty_decision.chart_type, "none")
        self.assertIsNone(build_chart(empty_decision, pd.DataFrame()))

        # Single scalar row
        scalar_df = pd.DataFrame({"total_orders": [99441]})
        scalar_decision = select_visualization("Total orders", None, scalar_df)
        self.assertFalse(scalar_decision.should_display)
        self.assertEqual(scalar_decision.chart_type, "none")

        # All non-numeric columns
        text_df = pd.DataFrame({
            "order_id": ["o1", "o2", "o3"],
            "order_status": ["delivered", "shipped", "canceled"],
        })
        text_decision = select_visualization("List orders", None, text_df)
        self.assertFalse(text_decision.should_display)
        self.assertEqual(text_decision.chart_type, "none")

        # All-NaN numeric values
        nan_df = pd.DataFrame({
            "customer_state": ["SP", "RJ"],
            "avg_delay": [None, float("nan")],
        })
        nan_decision = select_visualization("Delays", None, nan_df)
        self.assertFalse(nan_decision.should_display)
        self.assertEqual(nan_decision.chart_type, "none")

        # Too many categories (>30) for bar chart
        many_df = pd.DataFrame({
            "order_id": [f"id_{i}" for i in range(35)],
            "item_revenue": list(range(35)),
        })
        many_decision = select_visualization("Order revenues", None, many_df)
        self.assertFalse(many_decision.should_display)
        self.assertEqual(many_decision.chart_type, "none")

    def test_missing_or_invalid_columns_handled_safely(self):
        df = pd.DataFrame({
            "customer_state": ["São Paulo (SP)", "Rio de Janeiro (RJ)"],
            "total_orders": [100, 50],
        })
        bad_decision = VisualizationDecision(
            should_display=True,
            chart_type="horizontal_bar",
            x_column="nonexistent_metric",
            y_column="customer_state",
            title="Broken Chart",
        )
        self.assertIsNone(build_chart(bad_decision, df))

        non_numeric_df = pd.DataFrame({
            "customer_state": ["SP", "RJ", "MG"],
            "total_orders": ["n/a", "bad", "none"],
        })
        decision = select_visualization("Orders by state", None, non_numeric_df)
        self.assertFalse(decision.should_display)
        self.assertEqual(decision.chart_type, "none")

    def test_no_gemini_api_dependency_or_calls(self):
        self.assertFalse(hasattr(visualization_agent, "client"))
        source = Path(visualization_agent.__file__).read_text(encoding="utf-8")
        self.assertNotIn("genai", source)
        self.assertNotIn("interactions.create", source)

    def test_two_compatible_metrics_grouped_by_category(self):
        df = pd.DataFrame({
            "order_status": ["delivered", "shipped", "canceled"],
            "avg_delay_days": [11.2, 4.5, 6.8],
            "avg_review_score": [4.16, 2.50, 1.80],
        })
        plan = AnalysisPlan(
            objective="Average delay and review score by order status",
            answerable=True,
            metrics=["delivery_delay_days", "average_review_score"],
            dimensions=["order_status"],
            aggregation="avg",
        )

        decision = select_visualization(
            question="Show average delivery delay and average review score by order status",
            plan=plan,
            dataframe=df,
        )

        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "vertical_bar")
        self.assertEqual(decision.scale_mode, "shared_axis")
        self.assertEqual(
            decision.y_columns,
            ("avg_delay_days", "avg_review_score"),
        )
        self.assertEqual(
            decision.category_order,
            ["delivered", "shipped", "canceled"],
        )

        fig = build_chart(decision, df)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(
            [trace.name for trace in fig.data],
            ["Avg Delay Days", "Avg Review Score"],
        )
        self.assertEqual(fig.layout.barmode, "group")
        self.assertEqual(
            list(fig.layout.xaxis.categoryarray),
            ["delivered", "shipped", "canceled"],
        )

    def test_two_incompatible_scale_metrics_use_separate_axes(self):
        raw_df = pd.DataFrame({
            "customer_state": ["SP", "RJ", "MG", "RS", "PR", "BA"],
            "total_orders": [41746, 12852, 11635, 5466, 5045, 3380],
            "total_revenue": [5202955.05, 1824092.67, 1585308.03, 750304.02, 683083.76, 511349.99],
        })
        display_df = format_display_dataframe(raw_df)
        plan = AnalysisPlan(
            objective="Total orders and revenue by customer state",
            answerable=True,
            metrics=["order_id", "item_revenue"],
            dimensions=["customer_state"],
            aggregation="mixed",
        )

        decision = select_visualization(
            question="Total orders and total revenue by customer state",
            plan=plan,
            dataframe=display_df,
        )

        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "horizontal_bar")
        self.assertEqual(decision.scale_mode, "separate_axes")
        self.assertEqual(
            decision.y_columns,
            ("total_orders", "total_revenue"),
        )
        self.assertIn("Separate Scales" if len(decision.y_columns) > 2 else "Dual Axis", decision.title)

        fig = build_chart(decision, display_df)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(
            [trace.name for trace in fig.data],
            ["Total Orders", "Total Revenue"],
        )
        self.assertEqual(
            list(fig.data[0].y),
            display_df["customer_state"].tolist(),
        )
        # Ensure each trace is bound to a separate x-axis ('x' vs 'x2').
        self.assertNotEqual(fig.data[0].xaxis, fig.data[1].xaxis)

    def test_three_metrics_grouped_by_category(self):
        df = pd.DataFrame({
            "order_status": ["delivered", "shipped", "canceled", "invoiced"],
            "avg_delay_days": [11.2, 4.5, 6.8, 3.1],
            "avg_review_score": [4.16, 2.50, 1.80, 2.20],
            "avg_items": [1.14, 1.10, 1.08, 1.12],
        })

        decision = select_visualization(
            question="Compare avg delay, review score, and items by order status",
            plan=None,
            dataframe=df,
        )

        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "vertical_bar")
        self.assertEqual(decision.scale_mode, "shared_axis")
        self.assertEqual(
            decision.y_columns,
            ("avg_delay_days", "avg_review_score", "avg_items"),
        )

        fig = build_chart(decision, df)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data), 3)
        self.assertEqual(
            [trace.name for trace in fig.data],
            ["Avg Delay Days", "Avg Review Score", "Avg Items"],
        )
        self.assertEqual(fig.layout.barmode, "group")

    def test_multiple_metrics_over_time_use_multi_line_and_chronological_order(self):
        # Incompatible scales over time -> dual-axis line chart
        df_dual = pd.DataFrame({
            "purchase_month": ["2018-03", "2018-01", "2018-02"],
            "monthly_revenue": [950000.0, 780000.0, 840000.0],
            "monthly_order_count": [7200, 6100, 6800],
        })
        decision_dual = select_visualization(
            question="Monthly revenue and monthly order count",
            plan=None,
            dataframe=df_dual,
        )

        self.assertTrue(decision_dual.should_display)
        self.assertEqual(decision_dual.chart_type, "line")
        self.assertEqual(decision_dual.scale_mode, "separate_axes")
        self.assertEqual(
            decision_dual.y_columns,
            ("monthly_revenue", "monthly_order_count"),
        )

        fig_dual = build_chart(decision_dual, df_dual)
        self.assertIsNotNone(fig_dual)
        self.assertEqual(len(fig_dual.data), 2)
        self.assertEqual(
            [t.name for t in fig_dual.data],
            ["Monthly Revenue", "Monthly Order Count"],
        )
        self.assertEqual(
            list(fig_dual.data[0].x),
            ["2018-01", "2018-02", "2018-03"],
        )
        self.assertEqual(list(fig_dual.data[0].y), [780000.0, 840000.0, 950000.0])
        self.assertEqual(list(fig_dual.data[1].y), [6100, 6800, 7200])
        self.assertEqual(fig_dual.data[0].yaxis, "y")
        self.assertEqual(fig_dual.data[1].yaxis, "y2")

        # Compatible scales over time -> shared-axis multi-line chart
        df_shared = pd.DataFrame({
            "purchase_month": ["2018-01", "2018-02", "2018-03"],
            "avg_review_score": [4.1, 4.2, 4.3],
            "avg_items": [1.1, 1.2, 1.15],
        })
        decision_shared = select_visualization(
            question="Monthly review score and avg items",
            plan=None,
            dataframe=df_shared,
        )
        self.assertEqual(decision_shared.chart_type, "line")
        self.assertEqual(decision_shared.scale_mode, "shared_axis")
        fig_shared = build_chart(decision_shared, df_shared)
        self.assertEqual(len(fig_shared.data), 2)
        self.assertEqual(fig_shared.data[0].yaxis, fig_shared.data[1].yaxis)

    def test_missing_values_in_one_metric_and_duplicate_column_names(self):
        df_missing = pd.DataFrame({
            "order_status": ["delivered", "shipped", "canceled"],
            "avg_delay_days": [11.2, 4.5, 6.8],
            "avg_review_score": [4.16, None, 1.80],
        })
        decision_missing = select_visualization(
            "Delay and review by status", None, df_missing
        )
        fig_missing = build_chart(decision_missing, df_missing)
        self.assertIsNotNone(fig_missing)
        self.assertEqual(
            list(fig_missing.data[0].x),
            ["delivered", "shipped", "canceled"],
        )
        self.assertEqual(
            list(fig_missing.data[1].x),
            ["delivered", "shipped", "canceled"],
        )
        self.assertTrue(pd.isna(fig_missing.data[1].y[1]))

        # Duplicate metric column names handled safely with distinct legend labels.
        base = pd.DataFrame({
            "order_status": ["delivered", "shipped", "canceled"],
            "orders": [100, 25, 10],
        })
        dup_df = pd.concat([base, base[["orders"]]], axis=1)
        decision_dup = select_visualization(
            "Compare orders columns", None, dup_df
        )
        self.assertEqual(decision_dup.y_columns, ("orders", "orders_1"))
        fig_dup = build_chart(decision_dup, dup_df)
        self.assertIsNotNone(fig_dup)
        self.assertEqual([t.name for t in fig_dup.data], ["Orders", "Orders 1"])

    def test_category_analytics_top_10_revenue_and_items_visualizations(self):
        sql = validate_sql(
            "SELECT product_category, ROUND(item_revenue, 2) AS total_revenue "
            "FROM category_analytics ORDER BY total_revenue DESC LIMIT 10"
        )
        df = format_display_dataframe(execute_query(sql))
        plan = AnalysisPlan(
            objective="Top 10 product categories by revenue",
            answerable=True,
            table="category_analytics",
            metrics=["item_revenue"],
            dimensions=["product_category"],
            aggregation="none",
            sort_by="item_revenue",
            sort_direction="desc",
            limit=10,
        )
        decision = select_visualization(
            question="What are the top 10 product categories by revenue?",
            plan=plan,
            dataframe=df,
        )
        self.assertTrue(decision.should_display)
        self.assertEqual(decision.chart_type, "horizontal_bar")
        fig = build_chart(decision, df)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data[0].y), 10)
        self.assertEqual(fig.data[0].y[0], "health_beauty")
        self.assertEqual(round(float(fig.data[0].x[0]), 2), 1258681.34)


if __name__ == "__main__":
    unittest.main(verbosity=2)
