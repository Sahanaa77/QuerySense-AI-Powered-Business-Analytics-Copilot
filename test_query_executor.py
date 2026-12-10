
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import pandas as pd

import query_executor
from query_executor import (
    DATABASE_PATH,
    MAX_RESULT_ROWS,
    QueryResult,
    execute_query,
    execute_query_with_metadata,
)
from sql_validator import validate_sql, validate_sql_for_execution


class TestQueryExecutor(unittest.TestCase):

    def test_database_path_resolves_relative_to_module(self):
        expected_path = (
            Path(query_executor.__file__).resolve().parent
            / "querysense.duckdb"
        )
        self.assertIsInstance(DATABASE_PATH, Path)
        self.assertTrue(DATABASE_PATH.is_absolute())
        self.assertEqual(DATABASE_PATH, expected_path)

    def test_execute_query_works_from_different_working_directory(self):
        original_cwd = os.getcwd()

        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                os.chdir(temp_dir)
                safe_sql = validate_sql(
                    "SELECT order_status, COUNT(*) AS total_orders "
                    "FROM order_analytics "
                    "GROUP BY order_status "
                    "ORDER BY total_orders DESC"
                )
                result = execute_query(safe_sql)
            finally:
                os.chdir(original_cwd)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertFalse(result.empty)
        self.assertEqual(
            list(result.columns),
            ["order_status", "total_orders"],
        )

    def test_maximum_100_rows_returned_via_fetchmany(self):
        safe_sql = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 150"
        )
        result = execute_query(safe_sql)

        self.assertEqual(MAX_RESULT_ROWS, 100)
        self.assertEqual(len(result), MAX_RESULT_ROWS)
        self.assertEqual(list(result.columns), ["order_id"])

    def test_fetchmany_is_used_instead_of_fetching_all_rows(self):
        mock_cursor = MagicMock()
        mock_cursor.description = [("order_id",), ("order_status",)]
        mock_cursor.fetchmany.return_value = [("o1", "delivered")]

        mock_connection = MagicMock()
        mock_connection.execute.side_effect = [None, mock_cursor]

        with patch(
            "query_executor.duckdb.connect",
            return_value=mock_connection,
        ) as mock_connect:
            result = execute_query(
                "SELECT order_id, order_status FROM order_analytics"
            )

        mock_connect.assert_called_once_with(
            str(DATABASE_PATH),
            read_only=True,
        )
        mock_cursor.fetchmany.assert_called_once_with(MAX_RESULT_ROWS + 1)
        mock_cursor.fetchdf.assert_not_called()
        mock_cursor.fetchall.assert_not_called()
        mock_connection.close.assert_called_once()
        self.assertEqual(
            list(result.columns),
            ["order_id", "order_status"],
        )
        self.assertEqual(len(result), 1)

    def test_dataframe_preserves_column_names_when_empty(self):
        safe_sql = validate_sql(
            "SELECT order_id, order_status AS status_label "
            "FROM order_analytics WHERE 1 = 0"
        )
        result = execute_query(safe_sql)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(result.empty)
        self.assertEqual(
            list(result.columns),
            ["order_id", "status_label"],
        )

    def test_connection_closed_and_error_propagated_on_failure(self):
        mock_connection = MagicMock()
        mock_connection.execute.side_effect = [
            None,
            duckdb.BinderException("Simulated execution failure"),
        ]

        with patch(
            "query_executor.duckdb.connect",
            return_value=mock_connection,
        ):
            with self.assertRaises(duckdb.BinderException):
                execute_query("SELECT bad_column FROM order_analytics")

        mock_connection.close.assert_called_once()

    def test_real_connection_closed_when_query_execution_fails(self):
        real_connect = duckdb.connect
        connections = []

        def tracking_connect(*args, **kwargs):
            conn = real_connect(*args, **kwargs)
            connections.append(conn)
            return conn

        with patch(
            "query_executor.duckdb.connect",
            side_effect=tracking_connect,
        ):
            with self.assertRaises(duckdb.Error):
                execute_query(
                    "SELECT nonexistent_column FROM order_analytics"
                )

        self.assertEqual(len(connections), 1)
        with self.assertRaises(duckdb.ConnectionException):
            connections[0].execute("SELECT 1")

    def test_duplicate_column_names_are_deduplicated(self):
        safe_sql = validate_sql(
            "SELECT order_status, order_status AS order_status_1, "
            "order_status, COUNT(*) AS order_status "
            "FROM order_analytics "
            "GROUP BY order_status "
            "ORDER BY order_status DESC"
        )
        result = execute_query(safe_sql)

        self.assertTrue(result.columns.is_unique)
        self.assertEqual(
            list(result.columns),
            [
                "order_status",
                "order_status_1",
                "order_status_2",
                "order_status_3",
            ],
        )

        # Verify pandas subset selection like app.py chart prep selects 2 cols.
        numeric_columns = result.select_dtypes(
            include="number"
        ).columns.tolist()
        label_column = next(
            (c for c in result.columns if c not in numeric_columns),
            None,
        )
        self.assertEqual(label_column, "order_status")
        self.assertEqual(numeric_columns, ["order_status_3"])
        chart_data = result[[label_column, numeric_columns[0]]].copy()
        self.assertEqual(chart_data.shape[1], 2)

    def test_execute_query_with_metadata_marks_truncated_when_rows_exceed_limit(self):
        result = execute_query_with_metadata(
            "SELECT order_id FROM order_analytics"
        )

        self.assertIsInstance(result, QueryResult)
        self.assertIsInstance(result.dataframe, pd.DataFrame)
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.dataframe), MAX_RESULT_ROWS)
        self.assertEqual(list(result.dataframe.columns), ["order_id"])

    def test_execute_query_with_metadata_not_truncated_at_exact_limit(self):
        safe_sql = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 100"
        )
        result = execute_query_with_metadata(safe_sql)

        self.assertIsInstance(result, QueryResult)
        self.assertFalse(result.truncated)
        self.assertEqual(len(result.dataframe), MAX_RESULT_ROWS)

    def test_execute_query_with_metadata_not_truncated_for_small_result(self):
        safe_sql = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 5"
        )
        result = execute_query_with_metadata(safe_sql)

        self.assertIsInstance(result, QueryResult)
        self.assertFalse(result.truncated)
        self.assertEqual(len(result.dataframe), 5)

    def test_execute_query_with_metadata_fetches_limit_plus_one_rows(self):
        mock_cursor = MagicMock()
        mock_cursor.description = [("order_id",)]
        mock_cursor.fetchmany.return_value = [
            (f"order_{i}",) for i in range(MAX_RESULT_ROWS + 1)
        ]

        mock_connection = MagicMock()
        mock_connection.execute.side_effect = [None, mock_cursor]

        with patch(
            "query_executor.duckdb.connect",
            return_value=mock_connection,
        ):
            result = execute_query_with_metadata(
                "SELECT order_id FROM order_analytics"
            )

        mock_cursor.fetchmany.assert_called_once_with(MAX_RESULT_ROWS + 1)
        mock_connection.close.assert_called_once()
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.dataframe), MAX_RESULT_ROWS)
        self.assertEqual(result.dataframe.iloc[-1]["order_id"], "order_99")

    def test_truncation_detection_for_99_100_and_over_100_rows(self):
        # 99 rows: explicit LIMIT 99 and 99-row CTE without outer LIMIT
        for sql in (
            "SELECT order_id FROM order_analytics LIMIT 99",
            "WITH rows_99 AS ("
            "SELECT order_id FROM order_analytics LIMIT 99"
            ") SELECT order_id FROM rows_99",
        ):
            with self.subTest(case="99_rows", sql=sql):
                validated = validate_sql_for_execution(sql)
                res = execute_query_with_metadata(validated.execution_sql)
                self.assertEqual(len(res.dataframe), 99)
                self.assertFalse(res.truncated)

        # Exactly 100 rows: explicit LIMIT 100 and 100-row CTE without outer LIMIT
        for sql in (
            "SELECT order_id FROM order_analytics LIMIT 100",
            "WITH rows_100 AS ("
            "SELECT order_id FROM order_analytics LIMIT 100"
            ") SELECT order_id FROM rows_100",
        ):
            with self.subTest(case="100_rows", sql=sql):
                validated = validate_sql_for_execution(sql)
                res = execute_query_with_metadata(validated.execution_sql)
                self.assertEqual(len(res.dataframe), 100)
                self.assertFalse(res.truncated)

        # >100 rows: missing LIMIT, LIMIT 101, LIMIT 1000, and >100-row CTE
        for sql in (
            "SELECT order_id FROM order_analytics",
            "SELECT order_id FROM order_analytics LIMIT 101",
            "SELECT order_id FROM order_analytics LIMIT 1000",
            "WITH rows_150 AS ("
            "SELECT order_id FROM order_analytics LIMIT 150"
            ") SELECT order_id FROM rows_150",
        ):
            with self.subTest(case="over_100_rows", sql=sql):
                validated = validate_sql_for_execution(sql)
                res = execute_query_with_metadata(validated.execution_sql)
                self.assertEqual(len(res.dataframe), 100)
                self.assertTrue(res.truncated)

    def test_execute_query_backward_compatibility(self):
        safe_sql = validate_sql(
            "SELECT order_id FROM order_analytics LIMIT 1000"
        )
        df = execute_query(safe_sql)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertNotIsInstance(df, QueryResult)
        self.assertEqual(len(df), MAX_RESULT_ROWS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
