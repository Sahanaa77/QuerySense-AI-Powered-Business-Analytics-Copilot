import unittest

from evaluate_unseen_accuracy import TEST_CASES as UNSEEN_TEST_CASES
from run_evaluation import REFERENCE_QUERIES
from sql_validator import (
    MAX_RESULT_ROWS,
    ValidatedQuery,
    validate_sql,
    validate_sql_for_execution,
)


class TestSQLValidator(unittest.TestCase):

    def assert_rejected(self, sql):
        with self.assertRaises(ValueError):
            validate_sql(sql)

    # Existing safety tests

    def test_database_qualified_table_is_rejected(self):
        self.assert_rejected(
            "SELECT order_id FROM main.order_analytics"
        )

    def test_default_limit_is_added(self):
        result = validate_sql(
            "SELECT order_status, COUNT(*) AS total_orders "
            "FROM order_analytics GROUP BY order_status"
        )
        self.assertIn("LIMIT 100", result.upper())

    def test_delete_is_rejected(self):
        self.assert_rejected("DELETE FROM order_analytics")

    def test_drop_table_is_rejected(self):
        self.assert_rejected("DROP TABLE order_analytics")

    def test_explicit_limit_is_preserved(self):
        result = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 10"
        )
        self.assertIn("LIMIT 10", result.upper())

    def test_insert_is_rejected(self):
        self.assert_rejected(
            "INSERT INTO order_analytics (order_id) VALUES ('x')"
        )

    def test_multiple_statements_are_rejected(self):
        self.assert_rejected(
            "SELECT order_id FROM order_analytics; "
            "DROP TABLE order_analytics"
        )

    def test_select_star_is_rejected(self):
        self.assert_rejected("SELECT * FROM order_analytics")

    def test_unapproved_column_for_table_is_rejected(self):
        self.assert_rejected("SELECT price FROM order_analytics")

    def test_unknown_column_is_rejected(self):
        self.assert_rejected(
            "SELECT imaginary_column FROM order_analytics"
        )

    def test_unknown_table_is_rejected(self):
        self.assert_rejected("SELECT x FROM imaginary_table")

    def test_valid_aggregation_is_accepted(self):
        result = validate_sql(
            "SELECT order_status, COUNT(*) AS total_orders "
            "FROM order_analytics GROUP BY order_status"
        )
        self.assertIn("LIMIT 100", result.upper())

    def test_valid_product_category_join_is_accepted(self):
        result = validate_sql(
            "SELECT p.product_category_english AS product_category, "
            "SUM(oi.price) AS total_revenue "
            "FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            "GROUP BY p.product_category_english "
            "ORDER BY total_revenue DESC LIMIT 10"
        )
        self.assertIn("LIMIT 10", result.upper())

    # Additional edge-case tests

    def test_invalid_qualified_column_in_join_is_rejected(self):
        self.assert_rejected(
            "SELECT p.price FROM products p"
        )

    def test_invalid_join_condition_column_is_rejected(self):
        self.assert_rejected(
            "SELECT p.product_id FROM products p "
            "JOIN order_items oi ON p.nonexistent_id = oi.product_id"
        )

    def test_unknown_alias_is_rejected(self):
        self.assert_rejected(
            "SELECT unknown_alias.order_id FROM order_analytics oa"
        )

    def test_table_wildcard_is_rejected(self):
        self.assert_rejected(
            "SELECT oa.* FROM order_analytics oa"
        )

    def test_cte_with_valid_columns_is_accepted(self):
        result = validate_sql(
            "WITH status_counts AS ("
            "SELECT order_status, COUNT(*) AS total_orders "
            "FROM order_analytics GROUP BY order_status"
            ") SELECT order_status, total_orders FROM status_counts"
        )
        self.assertIn("LIMIT 100", result.upper())

    def test_subquery_with_invalid_column_is_rejected(self):
        self.assert_rejected(
            "SELECT * FROM ("
            "SELECT nonexistent_column FROM order_analytics"
            ") AS subquery"
        )

    def test_ambiguous_unqualified_join_column_is_rejected(self):
        self.assert_rejected(
            "SELECT order_id "
            "FROM order_analytics oa "
            "JOIN order_items oi ON oa.order_id = oi.order_id"
        )

    # LIMIT safety tests

    def test_limit_100_is_preserved(self):
        result = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 100"
        )
        self.assertIn("LIMIT 100", result.upper())

    def test_limit_101_is_capped_to_100(self):
        result = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 101"
        )
        self.assertIn(f"LIMIT {MAX_RESULT_ROWS}", result.upper())
        self.assertNotIn("LIMIT 101", result.upper())

    def test_limit_1000_is_capped_to_100(self):
        result = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 1000"
        )
        self.assertIn(f"LIMIT {MAX_RESULT_ROWS}", result.upper())
        self.assertNotIn("LIMIT 1000", result.upper())

    def test_missing_limit_defaults_to_100(self):
        result = validate_sql(
            "SELECT order_id FROM order_analytics"
        )
        self.assertIn(f"LIMIT {MAX_RESULT_ROWS}", result.upper())

    def test_non_integer_or_negative_limit_is_rejected(self):
        self.assert_rejected(
            "SELECT order_id FROM order_analytics LIMIT ALL"
        )
        self.assert_rejected(
            "SELECT order_id FROM order_analytics LIMIT -1"
        )
        self.assert_rejected(
            "SELECT order_id FROM order_analytics LIMIT 100 + 5"
        )
        self.assert_rejected(
            "SELECT order_id FROM order_analytics FETCH FIRST 200 ROWS ONLY"
        )

    def test_existing_valid_reference_queries_are_accepted(self):
        for question, reference_sql in REFERENCE_QUERIES.items():
            with self.subTest(source="run_evaluation", question=question):
                validated = validate_sql(reference_sql)
                self.assertIn("LIMIT ", validated.upper())

        for case in UNSEEN_TEST_CASES:
            with self.subTest(
                source="evaluate_unseen_accuracy",
                question=case["question"],
            ):
                validated = validate_sql(case["reference_sql"])
                self.assertIn("LIMIT ", validated.upper())

    def test_validate_sql_for_execution_sets_probe_limit_when_needed(self):
        missing_limit = validate_sql_for_execution(
            "SELECT order_id FROM order_analytics"
        )
        self.assertIsInstance(missing_limit, ValidatedQuery)
        self.assertTrue(missing_limit.limit_capped)
        self.assertIn("LIMIT 100", missing_limit.display_sql.upper())
        self.assertIn("LIMIT 101", missing_limit.execution_sql.upper())

        for oversized in (101, 1000):
            with self.subTest(limit=oversized):
                validated = validate_sql_for_execution(
                    f"SELECT order_id FROM order_analytics LIMIT {oversized}"
                )
                self.assertTrue(validated.limit_capped)
                self.assertIn("LIMIT 100", validated.display_sql.upper())
                self.assertIn("LIMIT 101", validated.execution_sql.upper())

        exact_limit = validate_sql_for_execution(
            "SELECT order_id FROM order_analytics LIMIT 100"
        )
        self.assertFalse(exact_limit.limit_capped)
        self.assertIn("LIMIT 100", exact_limit.display_sql.upper())
        self.assertIn("LIMIT 100", exact_limit.execution_sql.upper())
        self.assertNotIn("LIMIT 101", exact_limit.execution_sql.upper())

    def test_cte_and_nested_subquery_validation(self):
        cte_with_inner_limit = validate_sql_for_execution(
            "WITH top_orders AS ("
            "SELECT order_id, order_status FROM order_analytics LIMIT 200"
            ") SELECT order_status, COUNT(*) AS cnt "
            "FROM top_orders GROUP BY order_status"
        )
        self.assertIn("LIMIT 100", cte_with_inner_limit.display_sql.upper())
        self.assertIn("LIMIT 101", cte_with_inner_limit.execution_sql.upper())

        nested_cte_subquery = validate_sql(
            "SELECT sub.order_status FROM ("
            "WITH inner_cte AS ("
            "SELECT order_status FROM order_analytics LIMIT 150"
            ") SELECT order_status FROM inner_cte"
            ") AS sub"
        )
        self.assertIn("LIMIT 100", nested_cte_subquery.upper())

        valid_where_subquery = validate_sql(
            "SELECT order_id FROM order_analytics "
            "WHERE item_revenue > ("
            "SELECT AVG(item_revenue) FROM order_analytics"
            ")"
        )
        self.assertIn("LIMIT 100", valid_where_subquery.upper())

        self.assert_rejected(
            "WITH bad_cte AS ("
            "SELECT order_id FROM order_analytics LIMIT -1"
            ") SELECT order_id FROM bad_cte"
        )
        self.assert_rejected(
            "SELECT order_id FROM order_analytics "
            "WHERE order_id IN (SELECT order_id FROM imaginary_table)"
        )

    def test_category_analytics_queries_validated_and_bad_columns_rejected(self):
        valid_queries = (
            "SELECT product_category, ROUND(item_revenue, 2) AS total_revenue "
            "FROM category_analytics ORDER BY total_revenue DESC LIMIT 10",
            "SELECT product_category, item_count AS total_items "
            "FROM category_analytics ORDER BY total_items DESC LIMIT 10",
            "SELECT product_category, ROUND(revenue_share_pct, 2) AS revenue_share_pct "
            "FROM category_analytics ORDER BY revenue_share_pct DESC",
        )
        for sql in valid_queries:
            with self.subTest(sql=sql):
                validated = validate_sql(sql)
                self.assertIn("CATEGORY_ANALYTICS", validated.upper())

        self.assert_rejected(
            "SELECT customer_state FROM category_analytics"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)