import unittest
from unittest.mock import patch

import pandas as pd

import app
from analytics_agent import AnalyticsInsights
from planner_agent import AnalysisPlan
from result_presenter import make_chart_key
from ui_components import (
    InsightCard,
    build_insight_cards,
    get_dashboard_css,
    render_brand_header,
    render_data_caveats,
    render_insight_cards,
    render_kpi_cards,
)


class TestUIComponents(unittest.TestCase):
    def test_dashboard_css_contains_palette_variables(self) -> None:
        css = get_dashboard_css()
        self.assertIn("#0B0F14", css)
        self.assertIn("#111923", css)
        self.assertIn("#55B7F5", css)
        self.assertIn("#F1F5F9", css)
        self.assertIn("max-width: 1680px", css)
        self.assertIn("stMainBlockContainer", css)
        self.assertIn("overflow-x: hidden", css)
        self.assertIn("stSliderThumbValue", css)
        self.assertIn("stSliderTickBar", css)

    def test_render_brand_header_escapes_html(self) -> None:
        rendered = render_brand_header(
            dataset_range="Oct 2016 - Jul 2018 <script>alert(1)</script>",
            total_orders_label='99,441 "orders"',
        )
        self.assertIn("QuerySense", rendered)
        self.assertIn("AI-Powered Business Analytics Copilot", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&quot;orders&quot;", rendered)

    def test_render_kpi_cards_escapes_values_and_renders_icons(self) -> None:
        rendered = render_kpi_cards(
            [
                {
                    "label": "Delivered Orders",
                    "value": "96,478",
                    "context": "97.0% of 99,441 filtered orders",
                    "icon": "orders",
                    "teal": True,
                },
                {
                    "label": "Item Revenue <test>",
                    "value": "R$ 13.22M",
                    "context": "Avg R$ 133.00 per order",
                    "icon": "revenue",
                    "teal": False,
                },
            ]
        )
        self.assertIn("Delivered Orders", rendered)
        self.assertIn("96,478", rendered)
        self.assertIn("qs-icon-box-teal", rendered)
        self.assertIn("Item Revenue &lt;test&gt;", rendered)
        self.assertIn("<svg", rendered)

    def test_build_insight_cards_for_category_results(self) -> None:
        df = pd.DataFrame(
            {
                "product_category": ["bed_bath_table", "health_beauty", "watches_gifts"],
                "item_revenue": [1260000.0, 1210000.0, 1040000.0],
            }
        )
        insights = AnalyticsInsights(
            executive_summary="Bed & bath leads product-category revenue.",
            key_findings=[
                "bed_bath_table leads with R$ 1,260,000.00 in item revenue.",
                "health_beauty follows closely with R$ 1,210,000.00.",
                "watches_gifts ranks third with R$ 1,040,000.00.",
            ],
            patterns_and_trends=["Top 3 categories generate over R$ 3.51M combined."],
            highest_and_lowest={
                "highest": "bed_bath_table (R$ 1,260,000.00)",
                "lowest": "watches_gifts (R$ 1,040,000.00)",
                "summary": "Narrow gap at the top.",
            },
            numerical_observations=["Lead over third place is R$ 220,000.00."],
            business_implications=[
                "Focusing inventory on top categories protects core revenue."
            ],
            recommendations=["Prioritize supplier reliability for bed_bath_table."],
            data_limitations=["Covers only top 3 categories."],
        )

        cards = build_insight_cards(insights, df)
        self.assertGreaterEqual(len(cards), 2)
        self.assertTrue(all(isinstance(c, InsightCard) for c in cards))

        rendered = render_insight_cards(cards)
        self.assertIn("Why it matters", rendered)
        self.assertIn("qs-insights-grid", rendered)

    def test_build_insight_cards_handles_single_row_and_missing_metrics(self) -> None:
        df = pd.DataFrame({"order_count": [99441]})
        insights = AnalyticsInsights(
            executive_summary="Total order count is 99,441.",
            key_findings=["There are 99,441 orders in the dataset."],
            business_implications=["Provides baseline scale for marketplace volume."],
        )

        cards = build_insight_cards(insights, df)
        self.assertGreaterEqual(len(cards), 1)
        rendered = render_insight_cards(cards)
        self.assertIn("99,441", rendered)

    def test_build_insight_cards_handles_empty_results(self) -> None:
        df = pd.DataFrame()
        self.assertEqual(render_insight_cards([]), "")

        summary_only = AnalyticsInsights(
            executive_summary="No rows returned.",
            key_findings=[],
        )
        cards = build_insight_cards(summary_only, df)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].category, "EXECUTIVE SUMMARY")
        self.assertEqual(cards[0].headline, "No rows returned.")

    def test_render_insight_cards_and_caveats_escape_xss(self) -> None:
        malicious_card = InsightCard(
            category='REVENUE <img src=x onerror=alert(1)>',
            icon_key="revenue",
            metric="R$ 1.2M",
            headline="<script>bad()</script>",
            explanation="Explanation with <b>tag</b>",
            why_it_matters="Matters <svg onload=alert(1)>",
            status="TOP",
        )
        rendered = render_insight_cards([malicious_card])
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img", rendered)
        self.assertIn("&lt;script&gt;bad()&lt;/script&gt;", rendered)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", rendered)

        caveats_html = render_data_caveats(["Caveat <script>x</script>"])
        self.assertNotIn("<script>", caveats_html)
        self.assertIn("&lt;script&gt;x&lt;/script&gt;", caveats_html)

    def test_brazil_state_mapping_and_roundtrip(self) -> None:
        self.assertEqual(len(app.BRAZIL_STATE_NAMES), 27)
        self.assertEqual(app.get_state_display_name("SP"), "São Paulo")
        self.assertEqual(app.get_state_display_name("rs"), "Rio Grande do Sul")
        self.assertEqual(app.get_state_display_name("XX"), "XX")
        self.assertEqual(app.get_state_display_name(None), "Unknown")

        codes = ["SP", "RJ", "AC", "MG"]
        sorted_names = sorted(app.get_state_display_name(c) for c in codes)
        self.assertEqual(
            sorted_names,
            ["Acre", "Minas Gerais", "Rio de Janeiro", "São Paulo"],
        )
        self.assertEqual(
            app.get_state_codes_from_names(["São Paulo", "Acre"], codes),
            ["SP", "AC"],
        )

    def test_delivery_outcome_normalization_and_suggested_questions(self) -> None:
        self.assertEqual(app.normalize_delivery_outcome("early"), "Early")
        self.assertEqual(app.normalize_delivery_outcome("late"), "Late")
        self.assertEqual(app.normalize_delivery_outcome("unknown"), "Unknown")
        self.assertEqual(app.normalize_delivery_outcome(None), "Unknown")
        self.assertEqual(
            app.SUGGESTED_QUESTIONS,
            [
                "Which product categories generate the highest revenue?",
                "Among late deliveries, which customer states have the highest average delivery delay?",
            ],
        )

    def test_draft_and_applied_filter_state_lifecycle(self) -> None:
        statuses = ["canceled", "delivered", "shipped"]
        state_names = ["Acre", "Minas Gerais", "São Paulo"]
        months = ["2017-01", "2017-02", "2017-03"]
        state: dict = {}

        app.init_filter_state(statuses, state_names, months, session_state=state)
        self.assertFalse(
            app.has_unapplied_filter_changes(
                statuses, state_names, months, session_state=state
            )
        )

        # Modify draft selections without committing yet
        state["draft_statuses"] = ["delivered"]
        state["draft_state_names"] = ["São Paulo"]
        state["draft_month_idx_range"] = (0, 1)
        self.assertTrue(
            app.has_unapplied_filter_changes(
                statuses, state_names, months, session_state=state
            )
        )
        # Applied filters must remain unchanged until apply_filters_state is called
        self.assertEqual(state["applied_filters"]["statuses"], statuses)
        self.assertEqual(state["applied_filters"]["state_names"], state_names)

        # Commit draft -> applied
        app.apply_filters_state(statuses, state_names, months, session_state=state)
        self.assertFalse(
            app.has_unapplied_filter_changes(
                statuses, state_names, months, session_state=state
            )
        )
        self.assertEqual(state["applied_filters"]["statuses"], ["delivered"])
        self.assertEqual(state["applied_filters"]["state_names"], ["São Paulo"])
        self.assertEqual(
            state["applied_filters"]["month_range"], ("2017-01", "2017-02")
        )

        # Reset repeatedly without errors
        for _ in range(3):
            app.reset_filters_state(
                statuses, state_names, months, session_state=state
            )
            self.assertEqual(state["draft_statuses"], statuses)
            self.assertEqual(state["draft_state_names"], state_names)
            self.assertEqual(state["draft_month_range"], ("2017-01", "2017-03"))
            self.assertEqual(state["applied_filters"]["statuses"], statuses)
            self.assertEqual(state["applied_filters"]["state_names"], state_names)
            self.assertEqual(
                state["applied_filters"]["month_range"], ("2017-01", "2017-03")
            )

    def test_combined_filters_update_filtered_dataframe_consistently(self) -> None:
        sample_df = pd.DataFrame(
            {
                "order_id": ["1", "2", "3", "4"],
                "order_status": ["delivered", "delivered", "canceled", "delivered"],
                "customer_state": ["SP", "RJ", "SP", "MG"],
                "order_month": ["2017-01", "2017-02", "2017-02", "2017-03"],
                "item_revenue": [100.0, 200.0, 50.0, 300.0],
            }
        )
        statuses = ["canceled", "delivered"]
        state_codes = ["MG", "RJ", "SP"]
        state_names = [app.get_state_display_name(c) for c in state_codes]
        months = ["2017-01", "2017-02", "2017-03"]
        state: dict = {}

        app.init_filter_state(statuses, state_names, months, session_state=state)
        state["draft_statuses"] = ["delivered"]
        state["draft_state_names"] = ["São Paulo", "Rio de Janeiro"]
        state["draft_month_range"] = ("2017-01", "2017-02")

        # Applied state is still default before Apply Filters
        applied_before = state["applied_filters"]
        df_before = app._filter_overview_df(
            sample_df,
            applied_before["statuses"],
            app.get_state_codes_from_names(applied_before["state_names"], state_codes),
            applied_before["month_range"],
        )
        self.assertEqual(len(df_before), 4)

        # Apply Filters commits draft -> applied and updates filtered DataFrame
        app.apply_filters_state(statuses, state_names, months, session_state=state)
        applied_after = state["applied_filters"]
        df_after = app._filter_overview_df(
            sample_df,
            applied_after["statuses"],
            app.get_state_codes_from_names(applied_after["state_names"], state_codes),
            applied_after["month_range"],
        )
        self.assertEqual(df_after["order_id"].tolist(), ["1", "2"])
        self.assertAlmostEqual(float(df_after["item_revenue"].sum()), 300.0)

        # Reset restores all rows
        app.reset_filters_state(statuses, state_names, months, session_state=state)
        applied_reset = state["applied_filters"]
        df_reset = app._filter_overview_df(
            sample_df,
            applied_reset["statuses"],
            app.get_state_codes_from_names(applied_reset["state_names"], state_codes),
            applied_reset["month_range"],
        )
        self.assertEqual(len(df_reset), 4)

    def test_real_dataset_filters_update_kpis_and_categories(self) -> None:
        df = app.load_data()
        statuses = sorted(df["order_status"].dropna().unique().tolist())
        state_codes = sorted(df["customer_state"].dropna().unique().tolist())
        months = sorted(
            m for m in df["order_month"].dropna().unique().tolist() if m != "NaT"
        )
        full_range = (months[0], months[-1])

        # Test A: delivered only
        df_a = app._filter_overview_df(df, ["delivered"], state_codes, full_range)
        cat_a = app.load_category_overview(("delivered",), tuple(state_codes), full_range, is_filtered=True)
        self.assertLess(len(df_a), len(df))
        self.assertGreater(len(df_a), 90000)
        self.assertEqual(len(cat_a), 10)

        # Test B: Sao Paulo only
        df_b = app._filter_overview_df(df, statuses, ["SP"], full_range)
        cat_b = app.load_category_overview(tuple(statuses), ("SP",), full_range, is_filtered=True)
        self.assertLess(len(df_b), len(df_a))
        self.assertLess(
            float(cat_b["item_revenue"].sum()),
            float(app.load_category_overview()["item_revenue"].sum()),
        )

        # Test C: restricted month range
        df_c = app._filter_overview_df(df, statuses, state_codes, ("2018-01", "2018-03"))
        self.assertGreater(len(df_c), 0)
        self.assertLess(len(df_c), len(df))

        # Test D: combined status + multiple states + restricted month range
        df_d = app._filter_overview_df(df, ["delivered"], ["SP", "RJ"], ("2018-01", "2018-03"))
        cat_d = app.load_category_overview(("delivered",), ("RJ", "SP"), ("2018-01", "2018-03"), is_filtered=True)
        self.assertGreater(len(df_d), 0)
        self.assertLess(len(df_d), len(df_c))
        self.assertGreater(len(cat_d), 0)

        # Test E: another combination produces distinct counts
        df_e = app._filter_overview_df(df, ["canceled"], ["MG"], ("2017-06", "2017-12"))
        self.assertNotEqual(len(df_e), len(df_d))

    def test_copilot_pipeline_analysis_plan_contract_and_execution(self) -> None:
        valid_plan = AnalysisPlan(
            objective="Top customer states by average delivery delay among late deliveries",
            answerable=True,
            reason="",
            table="order_analytics",
            metrics=["delivery_delay_days"],
            dimensions=["customer_state"],
            aggregation="avg",
            sort_by="delivery_delay_days",
            sort_direction="desc",
            limit=10,
        )
        sample_sql = (
            "SELECT customer_state, AVG(delivery_delay_days) AS avg_delay "
            "FROM order_analytics WHERE delivery_outcome = 'late' "
            "GROUP BY customer_state ORDER BY avg_delay DESC LIMIT 10"
        )
        mock_insights = AnalyticsInsights(
            executive_summary="Late delivery delays vary across customer states.",
            key_findings=["Top state delay is grounded in query results."],
        )

        with (
            patch("app.plan_analysis", return_value=valid_plan),
            patch("app.generate_sql", return_value=sample_sql),
            patch("app.generate_insights", return_value=mock_insights),
        ):
            res = app._run_copilot_pipeline(
                "Among late deliveries, which customer states have the highest average delivery delay?"
            )
            self.assertEqual(res["status"], "ok")
            self.assertFalse(res["display_df"].empty)
            self.assertTrue(res["viz_decision"].should_display)
            self.assertIsNotNone(res["chart_fig"])
            self.assertEqual(res["insights"].executive_summary, mock_insights.executive_summary)

        unanswerable_plan = AnalysisPlan(
            objective="Competitor pricing comparison",
            answerable=False,
            reason="Competitor pricing is not in the schema.",
        )
        with patch("app.plan_analysis", return_value=unanswerable_plan):
            res_un = app._run_copilot_pipeline("What are competitor prices?")
            self.assertEqual(res_un["status"], "unsupported")
            self.assertEqual(res_un["plan"].reason, "Competitor pricing is not in the schema.")

        with patch("app.plan_analysis", return_value={"answerable": True}):
            with self.assertRaises(ValueError):
                app._run_copilot_pipeline("Invalid plan object test")

        with (
            patch("app.plan_analysis", return_value=valid_plan),
            patch("app.generate_sql", return_value="DROP TABLE order_analytics"),
        ):
            res_invalid_sql = app._run_copilot_pipeline("Unsafe SQL test")
            self.assertEqual(res_invalid_sql["status"], "validation_error")
            self.assertTrue(res_invalid_sql["error"])

    def test_copilot_pipeline_multiple_questions_end_to_end(self) -> None:
        cases = [
            (
                "Which product categories generate the highest revenue?",
                "category_analytics",
                "SELECT product_category, item_revenue FROM category_analytics ORDER BY item_revenue DESC LIMIT 10",
                True,
            ),
            (
                "Among late deliveries, which customer states have the highest average delivery delay in days?",
                "order_analytics",
                "SELECT customer_state, AVG(delivery_delay_days) AS avg_delay FROM order_analytics WHERE delivery_outcome = 'late' GROUP BY customer_state ORDER BY avg_delay DESC LIMIT 10",
                True,
            ),
            (
                "Show monthly order count and total revenue over time.",
                "order_analytics",
                "SELECT strftime(order_purchase_timestamp, '%Y-%m') AS order_month, COUNT(DISTINCT order_id) AS order_count, SUM(item_revenue) AS total_revenue FROM order_analytics GROUP BY 1 ORDER BY 1 LIMIT 100",
                True,
            ),
            (
                "What is the order count and average review score by order status?",
                "order_analytics",
                "SELECT order_status, COUNT(DISTINCT order_id) AS order_count, AVG(average_review_score) AS avg_review FROM order_analytics GROUP BY order_status ORDER BY order_count DESC LIMIT 20",
                True,
            ),
            (
                "Which customer states have the highest number of orders?",
                "order_analytics",
                "SELECT customer_state, COUNT(DISTINCT order_id) AS order_count FROM order_analytics GROUP BY customer_state ORDER BY order_count DESC LIMIT 10",
                True,
            ),
            (
                "Which order statuses have the highest revenue?",
                "order_analytics",
                "SELECT order_status, SUM(item_revenue) AS total_revenue FROM order_analytics GROUP BY order_status ORDER BY total_revenue DESC LIMIT 10",
                True,
            ),
            (
                "What is the average freight cost by customer state?",
                "order_analytics",
                "SELECT customer_state, AVG(total_freight) AS avg_freight FROM order_analytics GROUP BY customer_state ORDER BY avg_freight DESC LIMIT 10",
                True,
            ),
            (
                "How many orders were delivered?",
                "order_analytics",
                "SELECT COUNT(DISTINCT order_id) AS delivered_orders FROM order_analytics WHERE order_status = 'delivered'",
                False,
            ),
        ]

        for question, table_name, sql, expects_chart in cases:
            plan = AnalysisPlan(
                objective=question,
                answerable=True,
                reason="",
                table=table_name,
            )
            mock_insights = AnalyticsInsights(
                executive_summary=f"Grounded summary for: {question}",
                key_findings=["Result derived directly from DuckDB query output."],
            )
            with (
                patch("app.plan_analysis", return_value=plan),
                patch("app.generate_sql", return_value=sql),
                patch("app.generate_insights", return_value=mock_insights),
            ):
                res = app._run_copilot_pipeline(question)
                self.assertEqual(res["status"], "ok", msg=question)
                self.assertFalse(res["display_df"].empty, msg=question)
                self.assertEqual(res["viz_decision"].should_display, expects_chart, msg=question)
                if expects_chart:
                    self.assertIsNotNone(res["chart_fig"], msg=question)
                self.assertIsNotNone(res["insights"], msg=question)
                self.assertGreaterEqual(len(res["insight_cards"]), 1, msg=question)

    def test_month_range_normalization_prevents_character_splitting(self) -> None:
        months = ["2016-09", "2017-01", "2018-02", "2018-10"]
        self.assertEqual(
            app.normalize_month_range(("2016-09", "2018-02"), months),
            ("2016-09", "2018-02"),
        )
        # Single string must never be split into characters
        self.assertEqual(
            app.normalize_month_range("2016-09", months),
            ("2016-09", "2016-09"),
        )
        # Corrupted character list is safely repaired to full range
        self.assertEqual(
            app.normalize_month_range(["2", "0", "1", "6", "-", "0", "9"], months),
            ("2016-09", "2018-10"),
        )
        state = {"draft_month_range": "2017-01"}
        app.init_filter_state(["delivered"], ["São Paulo"], months, session_state=state)
        self.assertEqual(state["draft_month_range"], ("2017-01", "2017-01"))
        app.apply_filters_state(["delivered"], ["São Paulo"], months, session_state=state)
        self.assertEqual(state["applied_filters"]["month_range"], ("2017-01", "2017-01"))

    def test_make_chart_key_supports_question_and_prevents_type_error(self) -> None:
        df_cat = pd.DataFrame({"product_category": ["health_beauty"], "item_revenue": [1258681.34]})
        df_delay = pd.DataFrame({"customer_state": ["AL"], "avg_delay": [8.7]})
        df_manual = pd.DataFrame({"customer_state": ["RR"], "avg_freight": [42.1]})

        k1 = make_chart_key(
            "SELECT product_category, item_revenue FROM category_analytics LIMIT 10",
            df_cat,
            question="Which product categories generate the highest revenue?",
        )
        k2 = make_chart_key(
            "SELECT customer_state, AVG(delivery_delay_days) FROM order_analytics LIMIT 10",
            df_delay,
            question="Among late deliveries, which customer states have the highest average delivery delay?",
        )
        k3 = make_chart_key(
            "SELECT customer_state, AVG(total_freight) FROM order_analytics LIMIT 10",
            df_manual,
            question="What is the average freight cost by customer state?",
        )
        k_legacy = make_chart_key(
            "SELECT product_category, item_revenue FROM category_analytics LIMIT 10",
            df_cat,
        )
        self.assertEqual(len({k1, k2, k3, k_legacy}), 4)

    def test_integer_month_slider_state_and_independent_handles(self) -> None:
        months = ["2016-09", "2017-01", "2017-12", "2018-01", "2018-06", "2018-10"]
        state: dict = {}

        # Initialization covers full range (0, 5) -> ("2016-09", "2018-10")
        app.init_filter_state(["delivered"], ["São Paulo"], months, session_state=state)
        self.assertEqual(state["draft_month_idx_range"], (0, 5))
        self.assertEqual(state["draft_month_range"], ("2016-09", "2018-10"))
        self.assertEqual(state["applied_filters"]["month_range"], ("2016-09", "2018-10"))

        # Simulate moving right handle independently -> (0, 2) = ("2016-09", "2017-12")
        state["draft_month_idx_range"] = (0, 2)
        app.init_filter_state(["delivered"], ["São Paulo"], months, session_state=state)
        self.assertEqual(state["draft_month_idx_range"], (0, 2))
        self.assertEqual(state["draft_month_range"], ("2016-09", "2017-12"))

        # Simulate moving left handle -> (1, 2) = ("2017-01", "2017-12")
        state["draft_month_idx_range"] = (1, 2)
        self.assertTrue(
            app.has_unapplied_filter_changes(["delivered"], ["São Paulo"], months, session_state=state)
        )
        app.apply_filters_state(["delivered"], ["São Paulo"], months, session_state=state)
        self.assertEqual(state["applied_filters"]["month_range"], ("2017-01", "2017-12"))

        # Reset restores full range, then re-selecting and applying works cleanly
        app.reset_filters_state(["delivered"], ["São Paulo"], months, session_state=state)
        self.assertEqual(state["draft_month_idx_range"], (0, 5))
        self.assertEqual(state["applied_filters"]["month_range"], ("2016-09", "2018-10"))

        state["draft_month_idx_range"] = (3, 4)
        app.apply_filters_state(["delivered"], ["São Paulo"], months, session_state=state)
        self.assertEqual(state["applied_filters"]["month_range"], ("2018-01", "2018-06"))


if __name__ == "__main__":
    unittest.main()
