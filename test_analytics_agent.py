import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

import analytics_agent
from analytics_agent import (
    AnalyticsError,
    AnalyticsInsights,
    generate_insights,
    parse_insights_response,
)
from planner_agent import AnalysisPlan


class TestAnalyticsAgent(unittest.TestCase):

    def setUp(self):
        self.sample_plan = AnalysisPlan(
            objective="Compare average delivery delay across top states",
            answerable=True,
            metrics=["delivery_delay_days"],
            dimensions=["customer_state"],
            aggregation="avg",
            sort_by="metric",
            sort_direction="desc",
            limit=10,
        )
        self.sample_df = pd.DataFrame({
            "customer_state": [
                "Roraima (RR)",
                "Amapá (AP)",
                "Amazonas (AM)",
            ],
            "avg_delay_days": [18.5, 15.0, 12.5],
        })
        self.valid_payload = {
            "executive_summary": (
                "Among the 3 sampled states, Roraima (RR) shows the highest "
                "average delivery delay at 18.5 days, while Amazonas (AM) has "
                "the lowest at 12.5 days."
            ),
            "key_findings": [
                "Roraima (RR) averages 18.5 delay days, the highest in the table.",
                "Amapá (AP) sits in the middle at 15.0 delay days.",
                "Amazonas (AM) averages 12.5 delay days, 6.0 days lower than Roraima.",
            ],
            "patterns_and_trends": [
                "All 3 northern states show average delays between 12.5 and 18.5 days."
            ],
            "highest_and_lowest": {
                "highest": "Roraima (RR): 18.5 days",
                "lowest": "Amazonas (AM): 12.5 days",
                "summary": "A 6.0-day spread separates the highest and lowest states.",
            },
            "numerical_observations": [
                "Mean across the 3 listed state averages is 15.33 days."
            ],
            "business_implications": [
                "Higher average delays in remote states correlate with longer "
                "transit distances, though descriptive data does not prove causation."
            ],
            "recommendations": [
                "Audit carrier transit SLAs and hub handoffs for the top 3 delayed states.",
                "Review estimated delivery buffers for shipments to Roraima (RR).",
            ],
            "data_limitations": [
                "Results cover 3 aggregated state rows and do not establish causal factors."
            ],
        }

    def test_valid_analytical_response_and_pii_redaction(self):
        df_with_pii = pd.DataFrame({
            "customer_id": ["cust_secret_123", "cust_secret_456", "cust_secret_789"],
            "customer_state": ["Roraima (RR)", "Amapá (AP)", "Amazonas (AM)"],
            "avg_delay_days": [18.5, 15.0, 12.5],
        })
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=f"```json\n{json.dumps(self.valid_payload)}\n```"
        )

        with patch.object(analytics_agent, "client", mock_client):
            insights = generate_insights(
                question="Which states have the highest average delivery delay?",
                plan=self.sample_plan,
                dataframe=df_with_pii,
                sql="SELECT customer_state, AVG(delivery_delay_days) FROM order_analytics LIMIT 10",
            )

        self.assertIsInstance(insights, AnalyticsInsights)
        self.assertEqual(len(insights.key_findings), 3)
        self.assertEqual(len(insights.recommendations), 2)
        self.assertEqual(
            insights.highest_and_lowest["highest"],
            "Roraima (RR): 18.5 days",
        )
        self.assertIn("executive_summary", insights.to_dict())

        # Ensure customer_id values were masked before calling Gemini.
        mock_client.interactions.create.assert_called_once()
        prompt_sent = mock_client.interactions.create.call_args.kwargs["input"]
        self.assertNotIn("cust_secret_123", prompt_sent)
        self.assertIn("[REDACTED]", prompt_sent)

    def test_empty_query_results_handled_without_api_call(self):
        mock_client = MagicMock()
        empty_df = pd.DataFrame(columns=["customer_state", "avg_delay_days"])

        with patch.object(analytics_agent, "client", mock_client):
            insights = generate_insights(
                question="Which states had delays over 1000 days?",
                plan=self.sample_plan,
                dataframe=empty_df,
            )

        mock_client.interactions.create.assert_not_called()
        self.assertIsInstance(insights, AnalyticsInsights)
        self.assertIn("0 rows", insights.executive_summary)
        self.assertTrue(len(insights.recommendations) >= 1)
        self.assertTrue(len(insights.data_limitations) >= 1)
        self.assertIsNone(insights.highest_and_lowest["highest"])

    def test_malformed_gemini_responses_raise_analytics_error(self):
        for bad_text in (
            "",
            "   ",
            "Here are some insights without JSON.",
            "{not valid json",
            "[]",
            json.dumps({
                **self.valid_payload,
                "highest_and_lowest": "Roraima is highest",
            }),
        ):
            with self.subTest(bad_text=bad_text):
                with self.assertRaises(AnalyticsError):
                    parse_insights_response(
                        bad_text,
                        dataframe=self.sample_df,
                        plan=self.sample_plan,
                    )

    def test_missing_required_fields_raise_analytics_error(self):
        required_fields = (
            "executive_summary",
            "key_findings",
            "business_implications",
            "recommendations",
            "data_limitations",
        )
        for field_name in required_fields:
            payload = dict(self.valid_payload)
            del payload[field_name]
            with self.subTest(missing_field=field_name):
                with self.assertRaises(AnalyticsError):
                    parse_insights_response(
                        json.dumps(payload),
                        dataframe=self.sample_df,
                        plan=self.sample_plan,
                    )

        # Too few key_findings for >=3-row DataFrame
        few_findings = dict(self.valid_payload)
        few_findings["key_findings"] = ["Only one finding."]
        with self.assertRaises(AnalyticsError):
            parse_insights_response(
                json.dumps(few_findings),
                dataframe=self.sample_df,
                plan=self.sample_plan,
            )

    def test_unsupported_numerical_claims_raise_analytics_error(self):
        fabricated = dict(self.valid_payload)
        fabricated["key_findings"] = [
            "Roraima (RR) averages 18.5 delay days.",
            "Revenue jumped by 87.5% across 999,999 orders.",
            "Amazonas (AM) averages 12.5 delay days.",
        ]

        with self.assertRaises(AnalyticsError) as ctx:
            parse_insights_response(
                json.dumps(fabricated),
                dataframe=self.sample_df,
                plan=self.sample_plan,
            )
        self.assertIn("unsupported", str(ctx.exception).lower())

    def test_temporal_claims_rejected_without_time_series_but_allowed_with_dates(self):
        temporal_payload = dict(self.valid_payload)
        temporal_payload["patterns_and_trends"] = [
            "Delivery delays increased over time across states."
        ]

        with self.assertRaises(AnalyticsError):
            parse_insights_response(
                json.dumps(temporal_payload),
                dataframe=self.sample_df,
                plan=self.sample_plan,
            )

        # With an actual timestamp/month column, temporal language is allowed.
        ts_df = pd.DataFrame({
            "purchase_month": ["2018-01", "2018-02", "2018-03"],
            "avg_delay_days": [12.5, 15.0, 18.5],
        })
        ts_payload = dict(self.valid_payload)
        ts_payload["executive_summary"] = (
            "Across 3 months, average delivery delay moved from 12.5 to 18.5 days."
        )
        ts_payload["key_findings"] = [
            "In 2018-01 average delay was 12.5 days.",
            "In 2018-02 average delay was 15.0 days.",
            "In 2018-03 average delay was 18.5 days.",
        ]
        ts_payload["patterns_and_trends"] = [
            "Average delay increased over time from 12.5 to 18.5 days."
        ]
        ts_payload["highest_and_lowest"] = {
            "highest": "2018-03: 18.5 days",
            "lowest": "2018-01: 12.5 days",
            "summary": "Range spans 6.0 days.",
        }
        ts_payload["recommendations"] = [
            "Investigate carrier capacity in the top 3 peak months."
        ]
        ts_payload["data_limitations"] = [
            "Covers 3 monthly aggregates without causal attribution."
        ]

        insights = parse_insights_response(
            json.dumps(ts_payload),
            dataframe=ts_df,
            plan=self.sample_plan,
        )
        self.assertEqual(len(insights.recommendations), 1)
        self.assertEqual(len(insights.key_findings), 3)

    def test_api_errors_and_unanswerable_plan_propagate_safely(self):
        mock_client = MagicMock()
        mock_client.interactions.create.side_effect = RuntimeError(
            "429 quota exceeded"
        )

        with patch.object(analytics_agent, "client", mock_client):
            with self.assertRaises(RuntimeError):
                generate_insights(
                    question="Which states have the highest delay?",
                    plan=self.sample_plan,
                    dataframe=self.sample_df,
                )

        unanswerable_plan = AnalysisPlan(
            objective="Product category revenue",
            answerable=False,
            reason="Products table not exposed",
        )
        with patch.object(analytics_agent, "client", mock_client):
            with self.assertRaises(AnalyticsError):
                generate_insights(
                    question="Revenue by product category?",
                    plan=unanswerable_plan,
                    dataframe=self.sample_df,
                )

    def test_category_ranking_and_limitations_with_time_disclaimer_succeed(self):
        cat_df = pd.DataFrame({
            "product_category": ["health_beauty", "watches_gifts", "garden_tools"],
            "total_revenue": [1258681.34, 1205005.68, 485256.46],
            "revenue_share_pct": [9.26, 8.87, 3.57],
        })
        cat_plan = AnalysisPlan(
            objective="Top product categories by revenue",
            answerable=True,
            table="category_analytics",
            metrics=["item_revenue", "revenue_share_pct"],
            dimensions=["product_category"],
            aggregation="none",
            sort_by="item_revenue",
            sort_direction="desc",
            limit=10,
        )
        cat_payload = {
            "executive_summary": (
                "health_beauty leads category revenue at 1,258,681.34 (9.26%), "
                "while garden_tools is lowest among these 3 at 485,256.46 (3.57%)."
            ),
            "key_findings": [
                "Highest-performing category: health_beauty at 1,258,681.34 (9.26% share).",
                "watches_gifts ranks second at 1,205,005.68 (8.87% share).",
                "Lowest in this sample: garden_tools at 485,256.46 (3.57% share).",
            ],
            "patterns_and_trends": [
                "Cannot determine changes over time because this is a cross-sectional category ranking."
            ],
            "highest_and_lowest": {
                "highest": "health_beauty: 1,258,681.34",
                "lowest": "garden_tools: 485,256.46",
                "summary": "Difference between highest and lowest is 773,424.88.",
            },
            "numerical_observations": [
                "Combined revenue across these 3 categories is 2,948,943.48."
            ],
            "business_implications": [
                "Revenue concentrates in health_beauty and watches_gifts; descriptive totals do not establish causation."
            ],
            "recommendations": [
                "Prioritize inventory availability for top-contributing categories."
            ],
            "data_limitations": [
                "This snapshot has no time-series dimension, so changes over time cannot be observed."
            ],
        }
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(cat_payload)
        )

        with patch.object(analytics_agent, "client", mock_client):
            insights = generate_insights(
                question="Which product categories generate the highest revenue?",
                plan=cat_plan,
                dataframe=cat_df,
                sql="SELECT product_category, ROUND(item_revenue, 2) AS total_revenue, ROUND(revenue_share_pct, 2) AS revenue_share_pct FROM category_analytics LIMIT 10",
            )

        self.assertIn("health_beauty", insights.highest_and_lowest["highest"])
        self.assertIn("garden_tools", insights.highest_and_lowest["lowest"])
        prompt_sent = mock_client.interactions.create.call_args.kwargs["input"]
        self.assertIn("category_revenue_contribution", prompt_sent)

    def test_temporal_slip_recovers_with_grounded_fallback_for_non_time_series(self):
        # Simulate Gemini violating prompt by asserting an unnegated temporal claim.
        slip_payload = dict(self.valid_payload)
        slip_payload["patterns_and_trends"] = [
            "Delays increased over time across states."
        ]
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(slip_payload)
        )

        with patch.object(analytics_agent, "client", mock_client):
            insights = generate_insights(
                question="Which states have the highest delay?",
                plan=self.sample_plan,
                dataframe=self.sample_df,
            )

        self.assertIsInstance(insights, AnalyticsInsights)
        self.assertIn("Roraima (RR)", insights.executive_summary)
        self.assertIn("Roraima (RR)", insights.highest_and_lowest["highest"])

    def test_insufficient_numeric_data_and_scalar_results_handled_safely(self):
        # All-NULL / non-numeric DataFrame -> helpful explanation, no API call.
        mock_client = MagicMock()
        null_df = pd.DataFrame({
            "customer_state": ["SP", "RJ"],
            "avg_delay_days": [None, float("nan")],
        })
        with patch.object(analytics_agent, "client", mock_client):
            insights = generate_insights(
                question="Average delay by state",
                plan=self.sample_plan,
                dataframe=null_df,
            )
        mock_client.interactions.create.assert_not_called()
        self.assertIn("insufficient", insights.executive_summary.lower())

        # Single-row scalar result (visualization='none') still generates insights.
        scalar_df = pd.DataFrame({"total_orders": [99441]})
        scalar_payload = {
            "executive_summary": "The dataset contains 99,441 total orders.",
            "key_findings": ["Total order count is 99,441 across 1 summary row."],
            "patterns_and_trends": ["Single aggregate metric returned."],
            "highest_and_lowest": {
                "highest": None,
                "lowest": None,
                "summary": "Not applicable for single-row scalar result.",
            },
            "numerical_observations": ["total_orders: 99,441."],
            "business_implications": ["Represents overall order volume without causal breakdown."],
            "recommendations": ["Segment total_orders by status or category for deeper context."],
            "data_limitations": ["Single aggregate row does not show distribution across segments."],
        }
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(scalar_payload)
        )
        with patch.object(analytics_agent, "client", mock_client):
            scalar_insights = generate_insights(
                question="How many orders are there in total?",
                plan=None,
                dataframe=scalar_df,
            )
        self.assertIn("99,441", scalar_insights.executive_summary)

    def test_derived_differences_ratios_averages_percentages_and_units_accepted(self):
        df = pd.DataFrame({
            "product_category": [
                "health_beauty",
                "watches_gifts",
                "cool_stuff",
                "auto",
                "garden_tools",
            ],
            "total_revenue": [
                1258681.34,
                1205005.68,
                635290.85,
                592720.11,
                485256.46,
            ],
        })
        # Check direct values, pairwise diff (1258681.34 - 1205005.68 = 53675.66),
        # ratio (1258681.34 / 485256.46 = 2.59), mean (835390.89),
        # share (1258681.34 / 4176954.44 * 100 = 30.13%),
        # ranks (#1, 2nd), and K/M/million formatting (1.2M, 1.2 million, 1200000, 590,000, 640K).
        payload = {
            "executive_summary": (
                "Rank #1 health_beauty leads at 1,258,681.34 (30.13% of the 5-category total), "
                "followed by 2nd-ranked watches_gifts at 1.2 million (1.2M / 1200000)."
            ),
            "key_findings": [
                "health_beauty is 2.59x higher than garden_tools (485,256.46).",
                "The gap between #1 health_beauty and #2 watches_gifts is 53,675.66.",
                "cool_stuff (~640K) and auto (~590,000) trail the top 2 categories, which exceed 1,000,000.",
            ],
            "patterns_and_trends": [
                "Average revenue across the 5 categories is 835,390.89."
            ],
            "highest_and_lowest": {
                "highest": "health_beauty: 1,258,681.34",
                "lowest": "garden_tools: 485,256.46",
                "summary": "Spread is 773,424.88.",
            },
            "numerical_observations": [
                "Combined total is 4,176,954.44 across 5 rows."
            ],
            "business_implications": [
                "Top 2 categories represent 58.98% of the displayed 5-category total without establishing causation."
            ],
            "recommendations": [
                "Prioritize inventory planning for categories above 1,000,000."
            ],
            "data_limitations": [
                "Covers 5 categories without a time-series dimension."
            ],
        }

        insights = parse_insights_response(
            json.dumps(payload),
            dataframe=df,
            plan=None,
        )
        self.assertIsInstance(insights, AnalyticsInsights)
        self.assertIn("health_beauty", insights.highest_and_lowest["highest"])

    def test_fabricated_numbers_rejected_by_parser_and_recovered_in_generate_insights(self):
        bad_payload = dict(self.valid_payload)
        bad_payload["key_findings"] = [
            "Roraima (RR) averages 18.5 delay days.",
            "Revenue reached 9,999,999 across 777,777 orders.",
            "Amazonas (AM) averages 12.5 delay days.",
        ]

        with self.assertRaises(AnalyticsError):
            parse_insights_response(
                json.dumps(bad_payload),
                dataframe=self.sample_df,
                plan=self.sample_plan,
            )

        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(bad_payload)
        )
        with patch.object(analytics_agent, "client", mock_client):
            insights = generate_insights(
                question="Which states have the highest delay?",
                plan=self.sample_plan,
                dataframe=self.sample_df,
            )
        self.assertIsInstance(insights, AnalyticsInsights)
        self.assertNotIn("9,999,999", insights.executive_summary)
        self.assertIn("Roraima (RR)", insights.executive_summary)

    def test_unrelated_pairwise_ratio_or_difference_cannot_validate_fabricated_claim(self):
        df = pd.DataFrame({
            "product_category": ["cat_a", "cat_b", "cat_c", "cat_d", "cat_e"],
            "total_revenue": [1000.0, 800.0, 600.0, 317.0, 200.0],
        })
        # 600 / 317 = 1.8927 (valid only between cat_c and cat_d)
        # 800 - 317 = 483 (valid only between cat_b and cat_d)
        # Claiming cat_a is 1.89x larger than cat_e (actual 5.0x) must FAIL.
        unrelated_ratio_payload = {
            "executive_summary": "cat_a leads at 1,000 while cat_e is at 200.",
            "key_findings": [
                "cat_a is 1.89x larger than cat_e.",
                "cat_b stands at 800.",
                "cat_c stands at 600.",
            ],
            "patterns_and_trends": ["cat_a leads across the 5 categories."],
            "highest_and_lowest": {
                "highest": "cat_a: 1,000",
                "lowest": "cat_e: 200",
                "summary": "Spread is 800.",
            },
            "numerical_observations": ["Total is 2,917."],
            "business_implications": ["Concentration does not prove causation."],
            "recommendations": ["Review cat_e performance."],
            "data_limitations": ["Cross-sectional 5-row table."],
        }
        with self.assertRaises(AnalyticsError):
            parse_insights_response(
                json.dumps(unrelated_ratio_payload),
                dataframe=df,
            )

        # Unrelated percentage claim (e.g. 18.9% not matching any row share) must FAIL.
        unrelated_pct_payload = dict(unrelated_ratio_payload)
        unrelated_pct_payload["key_findings"] = [
            "cat_a grew by 18.9%.",
            "cat_b stands at 800.",
            "cat_c stands at 600.",
        ]
        with self.assertRaises(AnalyticsError):
            parse_insights_response(
                json.dumps(unrelated_pct_payload),
                dataframe=df,
            )

        # Context-matched ratio between cat_c and cat_d (600 / 317 = 1.89x) MUST pass.
        matched_ratio_payload = dict(unrelated_ratio_payload)
        matched_ratio_payload["key_findings"] = [
            "cat_c (600) is 1.89x larger than cat_d (317).",
            "cat_b stands at 800.",
            "cat_a stands at 1,000.",
        ]
        valid = parse_insights_response(
            json.dumps(matched_ratio_payload),
            dataframe=df,
        )
        self.assertIsInstance(valid, AnalyticsInsights)

    def test_mismatched_or_out_of_range_rankings_are_rejected(self):
        df = pd.DataFrame({
            "product_category": ["cat_a", "cat_b", "cat_c"],
            "total_revenue": [1000.0, 500.0, 250.0],
        })
        wrong_rank_payload = {
            "executive_summary": "Rank #1 cat_c leads at 250.",
            "key_findings": [
                "cat_a is 1,000.",
                "cat_b is 500.",
                "cat_c is 250.",
            ],
            "patterns_and_trends": ["Clear ranking across 3 categories."],
            "highest_and_lowest": {
                "highest": "cat_a: 1,000",
                "lowest": "cat_c: 250",
                "summary": "Spread is 750.",
            },
            "numerical_observations": ["Total is 1,750."],
            "business_implications": ["Observed ordering does not prove causation."],
            "recommendations": ["Focus on cat_a."],
            "data_limitations": ["3-row snapshot."],
        }
        with self.assertRaises(AnalyticsError):
            parse_insights_response(json.dumps(wrong_rank_payload), dataframe=df)

        out_of_range_payload = dict(wrong_rank_payload)
        out_of_range_payload["executive_summary"] = "Rank #99 cat_c is lowest at 250."
        with self.assertRaises(AnalyticsError):
            parse_insights_response(json.dumps(out_of_range_payload), dataframe=df)


if __name__ == "__main__":
    unittest.main(verbosity=2)
