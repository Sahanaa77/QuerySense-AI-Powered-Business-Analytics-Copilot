import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import planner_agent
from planner_agent import (
    MAX_RESULT_LIMIT,
    AnalysisPlan,
    PlanFilter,
    PlannerError,
    parse_plan_response,
    plan_analysis,
)
import sql_generator


class TestPlannerAgent(unittest.TestCase):

    def test_valid_plan_parsing_and_serialization(self):
        payload = {
            "objective": "Find top customer states by total item revenue",
            "answerable": True,
            "reason": "",
            "table": "order_analytics",
            "metrics": ["item_revenue"],
            "dimensions": ["customer_state"],
            "filters": [
                {
                    "column": "order_status",
                    "operator": "=",
                    "value": "delivered",
                }
            ],
            "aggregation": "sum",
            "sort_by": "metric",
            "sort_direction": "desc",
            "limit": 10,
        }

        plan = parse_plan_response(json.dumps(payload))

        self.assertIsInstance(plan, AnalysisPlan)
        self.assertTrue(plan.answerable)
        self.assertEqual(plan.table, "order_analytics")
        self.assertEqual(plan.metrics, ["item_revenue"])
        self.assertEqual(plan.dimensions, ["customer_state"])
        self.assertEqual(
            plan.filters,
            [PlanFilter(column="order_status", operator="=", value="delivered")],
        )
        self.assertEqual(plan.aggregation, "sum")
        self.assertEqual(plan.sort_by, "metric")
        self.assertEqual(plan.sort_direction, "desc")
        self.assertEqual(plan.limit, 10)

        serialized = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(serialized["objective"], payload["objective"])
        self.assertEqual(serialized["filters"][0]["column"], "order_status")

    def test_markdown_fenced_json_is_accepted_and_limit_capped(self):
        fenced = """```json
        {
          "objective": "List order IDs",
          "answerable": true,
          "metrics": ["order_id"],
          "limit": 500
        }
        ```"""
        plan = parse_plan_response(fenced)

        self.assertTrue(plan.answerable)
        self.assertEqual(plan.limit, MAX_RESULT_LIMIT)
        self.assertEqual(plan.metrics, ["order_id"])

    def test_missing_optional_fields_use_safe_defaults(self):
        minimal = json.dumps({
            "objective": "Count total orders",
            "answerable": True,
            "metrics": ["order_id"],
            "aggregation": "count",
        })
        plan = parse_plan_response(minimal)

        self.assertEqual(plan.table, "order_analytics")
        self.assertEqual(plan.dimensions, [])
        self.assertEqual(plan.filters, [])
        self.assertIsNone(plan.sort_by)
        self.assertIsNone(plan.sort_direction)
        self.assertEqual(plan.limit, MAX_RESULT_LIMIT)
        self.assertEqual(plan.reason, "")

    def test_missing_required_fields_raise_planner_error(self):
        for payload in (
            {"answerable": True, "metrics": ["order_id"]},
            {"objective": "", "answerable": True},
            {"objective": "Count orders"},
            {"objective": "Count orders", "answerable": "yes"},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(PlannerError):
                    parse_plan_response(json.dumps(payload))

    def test_malformed_responses_raise_planner_error(self):
        for raw in (
            "",
            "   ",
            "Sure! Here is your plan: SELECT order_id FROM order_analytics",
            "{invalid json",
            "[]",
            json.dumps({
                "objective": "Bad aggregation",
                "answerable": True,
                "aggregation": "median_unknown",
            }),
            json.dumps({
                "objective": "Bad limit",
                "answerable": True,
                "limit": -5,
            }),
            json.dumps({
                "objective": "Bool limit",
                "answerable": True,
                "limit": True,
            }),
            json.dumps({
                "objective": "Bad filter",
                "answerable": True,
                "filters": ["order_status = delivered"],
            }),
            json.dumps({
                "objective": "Bad sort direction",
                "answerable": True,
                "sort_direction": "sideways",
            }),
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(PlannerError):
                    parse_plan_response(raw)

    def test_unsupported_question_returns_unanswerable_without_invented_fields(self):
        unsupported = json.dumps({
            "objective": "Find revenue by product category",
            "answerable": False,
            "reason": "Product category columns are not in order_analytics.",
            "table": "products",
            "metrics": ["price"],
            "dimensions": ["product_category_english"],
            "filters": [
                {"column": "product_category_english", "operator": "=", "value": "audio"}
            ],
            "aggregation": "sum",
            "sort_by": "price",
            "sort_direction": "desc",
            "limit": 10,
        })

        plan = parse_plan_response(unsupported)

        self.assertFalse(plan.answerable)
        self.assertIn("order_analytics", plan.reason)
        self.assertEqual(plan.table, "order_analytics")
        self.assertEqual(plan.metrics, [])
        self.assertEqual(plan.dimensions, [])
        self.assertEqual(plan.filters, [])
        self.assertIsNone(plan.sort_by)
        self.assertIsNone(plan.sort_direction)

    def test_invented_table_or_columns_when_answerable_true_are_rejected(self):
        cases = [
            {
                "objective": "Query products table",
                "answerable": True,
                "table": "products",
                "metrics": ["order_id"],
            },
            {
                "objective": "Group by invented column",
                "answerable": True,
                "metrics": ["item_revenue"],
                "dimensions": ["product_category_english"],
            },
            {
                "objective": "Metric uses invented column",
                "answerable": True,
                "metrics": ["profit_margin"],
            },
            {
                "objective": "Filter uses invented column",
                "answerable": True,
                "filters": [
                    {"column": "seller_state", "operator": "=", "value": "SP"}
                ],
            },
            {
                "objective": "Sort uses invented column",
                "answerable": True,
                "sort_by": "product_category_english",
            },
        ]

        for payload in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(PlannerError):
                    parse_plan_response(json.dumps(payload))

    def test_plan_analysis_uses_gemini_client_and_validates_question(self):
        mock_response = SimpleNamespace(
            output_text=json.dumps({
                "objective": "Count orders by order status",
                "answerable": True,
                "reason": "",
                "table": "order_analytics",
                "metrics": ["order_id"],
                "dimensions": ["order_status"],
                "filters": [],
                "aggregation": "count",
                "sort_by": "metric",
                "sort_direction": "desc",
                "limit": 100,
            })
        )
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = mock_response

        with patch.object(planner_agent, "client", mock_client):
            plan = plan_analysis(
                "Which order statuses have the highest number of orders?"
            )

        mock_client.interactions.create.assert_called_once()
        call_kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], planner_agent.MODEL_NAME)
        self.assertIn("order_analytics", call_kwargs["input"])
        self.assertTrue(plan.answerable)
        self.assertEqual(plan.dimensions, ["order_status"])

        with self.assertRaises(ValueError):
            plan_analysis("   ")

    def test_generate_sql_respects_plan_without_extra_api_call_when_unanswerable(self):
        unanswerable_plan = AnalysisPlan(
            objective="Top product categories",
            answerable=False,
            reason="Requires products table",
        )
        mock_client = MagicMock()

        with patch.object(sql_generator, "client", mock_client):
            sql = sql_generator.generate_sql(
                "Which product categories generate highest revenue?",
                plan=unanswerable_plan,
            )

        self.assertEqual(sql, "INVALID")
        mock_client.interactions.create.assert_not_called()

        answerable_plan = AnalysisPlan(
            objective="Count orders by status",
            answerable=True,
            metrics=["order_id"],
            dimensions=["order_status"],
            aggregation="count",
            sort_by="metric",
            sort_direction="desc",
            limit=10,
        )
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=(
                "SELECT order_status, COUNT(order_id) AS total_orders "
                "FROM order_analytics GROUP BY order_status "
                "ORDER BY total_orders DESC LIMIT 10"
            )
        )

        with patch.object(sql_generator, "client", mock_client):
            sql = sql_generator.generate_sql(
                "Which order statuses have the most orders?",
                plan=answerable_plan,
            )

        mock_client.interactions.create.assert_called_once()
        prompt_sent = mock_client.interactions.create.call_args.kwargs["input"]
        self.assertIn("STRUCTURED ANALYSIS PLAN", prompt_sent)
        self.assertIn("order_status", prompt_sent)
        self.assertIn("SELECT order_status", sql)

    def test_generate_sql_handles_empty_output_text_safely(self):
        mock_client = MagicMock()
        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text=None
        )
        with patch.object(sql_generator, "client", mock_client):
            with self.assertRaises(ValueError):
                sql_generator.generate_sql("Count orders")

    def test_category_analytics_plan_supported_and_cross_table_columns_rejected(self):
        category_payload = json.dumps({
            "objective": "Find top 10 product categories by item revenue",
            "answerable": True,
            "reason": "",
            "table": "category_analytics",
            "metrics": ["item_revenue"],
            "dimensions": ["product_category"],
            "filters": [],
            "aggregation": "none",
            "sort_by": "item_revenue",
            "sort_direction": "desc",
            "limit": 10,
        })
        plan = parse_plan_response(category_payload)
        self.assertTrue(plan.answerable)
        self.assertEqual(plan.table, "category_analytics")
        self.assertEqual(plan.dimensions, ["product_category"])
        self.assertEqual(plan.metrics, ["item_revenue"])

        # Cross-table column mixing must be rejected.
        cross_table_payload = json.dumps({
            "objective": "Invalid cross-table plan",
            "answerable": True,
            "table": "category_analytics",
            "metrics": ["item_revenue"],
            "dimensions": ["customer_state"],
        })
        with self.assertRaises(PlannerError):
            parse_plan_response(cross_table_payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
