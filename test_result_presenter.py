import unittest

import pandas as pd

from query_executor import execute_query
from result_presenter import (
    BRAZILIAN_STATES,
    build_bar_chart,
    build_chart,
    format_brazilian_state,
    format_display_dataframe,
    make_chart_key,
    prepare_chart_data,
)
from sql_validator import validate_sql


class TestResultPresenter(unittest.TestCase):

    def test_state_abbreviations_map_to_full_names(self):
        for code, full_name in BRAZILIAN_STATES.items():
            with self.subTest(code=code):
                self.assertEqual(
                    format_brazilian_state(code),
                    f"{full_name} ({code})",
                )
        self.assertEqual(
            format_brazilian_state(" rs "),
            "Rio Grande do Sul (RS)",
        )

    def test_unknown_state_codes_and_non_strings_remain_unchanged(self):
        for raw in ("XX", "UNKNOWN", "", "123", None, pd.NA):
            with self.subTest(raw=raw):
                result = format_brazilian_state(raw)
                if pd.isna(raw):
                    self.assertTrue(pd.isna(result))
                else:
                    self.assertEqual(result, raw)

    def test_format_display_dataframe_does_not_mutate_input(self):
        raw_df = pd.DataFrame({
            "customer_state": ["RS", "AL", "XX"],
            "avg_delay_days": [12.5, 10.2, 4.0],
        })
        display_df = format_display_dataframe(raw_df)

        self.assertEqual(list(raw_df["customer_state"]), ["RS", "AL", "XX"])
        self.assertEqual(
            list(display_df["customer_state"]),
            ["Rio Grande do Sul (RS)", "Alagoas (AL)", "XX"],
        )

    def test_ten_row_table_produces_exact_ten_category_chart(self):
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
        chart_data = prepare_chart_data(display_df)

        self.assertIsNotNone(chart_data)
        self.assertEqual(len(display_df), 10)
        self.assertEqual(len(chart_data.dataframe), 10)
        self.assertEqual(chart_data.orientation, "h")

        # Categories and values must match the displayed table in exact order.
        self.assertEqual(
            chart_data.dataframe[chart_data.label_column].tolist(),
            display_df["customer_state"].tolist(),
        )
        self.assertEqual(
            chart_data.dataframe[chart_data.value_column].tolist(),
            display_df["avg_delay_days"].tolist(),
        )

        fig = build_bar_chart(chart_data)
        trace = fig.data[0]
        self.assertEqual(trace.orientation, "h")
        self.assertEqual(list(trace.y), display_df["customer_state"].tolist())
        self.assertEqual(list(trace.x), display_df["avg_delay_days"].tolist())
        self.assertEqual(len(trace.y), 10)
        # First SQL row must appear at the top of the horizontal chart axis.
        self.assertEqual(
            list(fig.layout.yaxis.categoryarray),
            list(reversed(display_df["customer_state"].tolist())),
        )
        self.assertEqual(fig.layout.xaxis.rangemode, "tozero")
        self.assertEqual(fig.layout.title.text, "Avg Delay Days by Customer State")
        self.assertEqual(fig.layout.xaxis.title.text, "Avg Delay Days")
        self.assertEqual(fig.layout.yaxis.title.text, "Customer State")
        self.assertEqual(fig.layout.paper_bgcolor, "rgba(0,0,0,0)")
        self.assertEqual(fig.layout.plot_bgcolor, "rgba(0,0,0,0)")

    def test_previous_query_results_cannot_leak_into_next_chart(self):
        sql_a = "SELECT customer_state, total_orders FROM order_analytics LIMIT 27"
        df_a = format_display_dataframe(
            pd.DataFrame({
                "customer_state": [
                    "SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "ES",
                    "GO", "PE", "CE", "PA", "MT", "MS", "MA", "PB", "RN",
                    "AL", "PI", "SE", "RO", "TO", "AM", "AC", "AP", "RR",
                ],
                "total_orders": list(range(27, 0, -1)),
            })
        )
        chart_a = prepare_chart_data(df_a)
        fig_a = build_bar_chart(chart_a)
        key_a = make_chart_key(sql_a, df_a)

        sql_b = "SELECT customer_state, avg_delay_days FROM order_analytics LIMIT 10"
        df_b = format_display_dataframe(
            pd.DataFrame({
                "customer_state": [
                    "RR", "AP", "AC", "AM", "AL", "SE", "PI", "MA", "PA", "CE"
                ],
                "avg_delay_days": [18.1, 16.4, 15.2, 14.9, 13.7, 12.8, 11.9, 11.1, 10.5, 9.8],
            })
        )
        chart_b = prepare_chart_data(df_b)
        fig_b = build_bar_chart(chart_b)
        key_b = make_chart_key(sql_b, df_b)

        self.assertNotEqual(key_a, key_b)
        self.assertEqual(len(fig_a.data[0].y), 27)
        self.assertEqual(len(fig_b.data[0].y), 10)
        self.assertEqual(list(fig_b.data[0].y), df_b["customer_state"].tolist())
        self.assertNotIn("São Paulo (SP)", list(fig_b.data[0].y))

    def test_empty_and_invalid_result_sets_handled_safely(self):
        self.assertIsNone(prepare_chart_data(pd.DataFrame()))
        self.assertIsNone(
            prepare_chart_data(
                pd.DataFrame({"customer_state": ["SP"], "total_orders": [10]})
            )
        )
        self.assertIsNone(
            prepare_chart_data(
                pd.DataFrame({
                    "a": ["x", "y"],
                    "b": ["p", "q"],
                })
            )
        )
        self.assertIsNone(
            prepare_chart_data(
                pd.DataFrame({
                    "a": [1, 2],
                    "b": [3, 4],
                })
            )
        )
        self.assertIsNone(
            prepare_chart_data(
                pd.DataFrame({
                    "customer_state": ["SP", "RJ"],
                    "avg_delay": [None, float("nan")],
                })
            )
        )
        self.assertIsNone(
            prepare_chart_data(
                pd.DataFrame({
                    "order_id": [f"id_{i}" for i in range(31)],
                    "item_revenue": list(range(31)),
                })
            )
        )

    def test_duplicate_column_names_and_null_labels_do_not_crash(self):
        raw_df = pd.DataFrame(
            [("RS", 12.4), (None, 8.1)],
            columns=["customer_state", "avg_delay"],
        )
        # Simulate duplicate column names directly
        dup_df = pd.concat([raw_df, raw_df[["customer_state"]]], axis=1)
        display_df = format_display_dataframe(dup_df)
        chart_data = prepare_chart_data(display_df)

        self.assertIsNotNone(chart_data)
        self.assertEqual(
            chart_data.dataframe[chart_data.label_column].tolist(),
            ["Rio Grande do Sul (RS)", "Unknown"],
        )
        fig = build_bar_chart(chart_data)
        self.assertEqual(len(fig.data[0].x), 2)

    def test_build_chart_with_legacy_single_metric_decision(self):
        from visualization_agent import VisualizationDecision

        df = format_display_dataframe(
            pd.DataFrame({
                "customer_state": ["RS", "AL"],
                "avg_delay_days": [12.4, 9.1],
            })
        )
        legacy_decision = VisualizationDecision(
            should_display=True,
            chart_type="horizontal_bar",
            x_column="avg_delay_days",
            y_column="customer_state",
            title="Avg Delay Days by Customer State",
            x_title="Avg Delay Days",
            y_title="Customer State",
            orientation="h",
        )
        fig = build_chart(legacy_decision, df)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(
            list(fig.data[0].y),
            ["Rio Grande do Sul (RS)", "Alagoas (AL)"],
        )

    def test_two_series_line_chart_uses_distinct_contrasting_colors(self) -> None:
        from visualization_agent import VisualizationDecision

        df = pd.DataFrame(
            {
                "purchase_month": ["2018-06", "2018-07", "2018-08"],
                "order_count": [6167, 6292, 6512],
                "item_revenue": [865124.31, 895507.22, 854686.33],
            }
        )
        decision = VisualizationDecision(
            should_display=True,
            chart_type="line",
            x_column="purchase_month",
            y_column="order_count",
            y_columns=("order_count", "item_revenue"),
            scale_mode="separate_axes",
            title="Monthly Orders and Item Revenue",
            x_title="Purchase Month",
            y_title="Order Count",
        )
        fig = build_chart(decision, df)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data), 2)
        c0 = fig.data[0].line.color
        c1 = fig.data[1].line.color
        self.assertIsNotNone(c0)
        self.assertIsNotNone(c1)
        self.assertNotEqual(c0, c1)
        self.assertEqual(c0, "#55B7F5")
        self.assertEqual(c1, "#F59E0B")
        self.assertEqual(fig.data[0].name, "Order Count")
        self.assertEqual(fig.data[1].name, "Item Revenue")


if __name__ == "__main__":
    unittest.main(verbosity=2)
