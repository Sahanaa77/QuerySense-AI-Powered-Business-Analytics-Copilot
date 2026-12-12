import json
import unittest
from unittest.mock import patch

import pandas as pd

import investigation_agent as ia
import investigation_analytics as iana
from planner_agent import AnalysisPlan
import query_executor
import sql_validator


class TestInvestigationAgent(unittest.TestCase):
    def test_category_monthly_analytics_matches_category_analytics_totals(self) -> None:
        v_monthly = sql_validator.validate_sql_for_execution(
            "SELECT SUM(item_revenue) AS rev, SUM(item_quantity) AS qty FROM category_monthly_analytics"
        )
        v_cat = sql_validator.validate_sql_for_execution(
            "SELECT SUM(item_revenue) AS rev, SUM(item_count) AS qty FROM category_analytics"
        )
        df_m = query_executor.execute_query(v_monthly.execution_sql)
        df_c = query_executor.execute_query(v_cat.execution_sql)
        self.assertAlmostEqual(
            float(df_m.iloc[0]["rev"]),
            float(df_c.iloc[0]["rev"]),
            places=2,
        )
        self.assertEqual(int(df_m.iloc[0]["qty"]), int(df_c.iloc[0]["qty"]))

    def test_plan_decomposition_and_max_task_limit(self) -> None:
        raw = json.dumps(
            {
                "answerable": True,
                "reason": "",
                "tasks": [
                    {
                        "task_id": f"T{i}",
                        "subquestion": f"Subquestion {i}",
                        "priority": i,
                        "rationale": f"Rationale {i}",
                        "table": "category_monthly_analytics",
                    }
                    for i in range(1, 8)
                ],
            }
        )
        plan = ia.parse_investigation_plan_response(raw, "Why did revenue decline?")
        self.assertTrue(plan.answerable)
        self.assertEqual(len(plan.tasks), ia.MAX_INVESTIGATION_TASKS)
        self.assertEqual([t.task_id for t in plan.tasks], ["T1", "T2", "T3", "T4"])

    def test_invalid_plans_and_gemini_errors_raise_investigation_error(self) -> None:
        with self.assertRaises(ia.InvestigationError):
            ia.parse_investigation_plan_response("not json", "Q?")
        with self.assertRaises(ia.InvestigationError):
            ia.parse_investigation_plan_response('{"answerable": "yes"}', "Q?")
        with self.assertRaises(ia.InvestigationError):
            ia.parse_investigation_plan_response('{"answerable": true, "tasks": []}', "Q?")

        with patch.object(ia, "client", None):
            with self.assertRaises(ia.InvestigationError):
                ia.plan_investigation("Why did revenue decline?")

    def test_sql_validation_blocks_unsafe_sql_in_task_execution(self) -> None:
        embedded_plan = AnalysisPlan(
            objective="Check categories",
            answerable=True,
            table="category_analytics",
            metrics=["item_revenue"],
            dimensions=["product_category"],
            aggregation="sum",
        )
        task = ia.InvestigationTask(
            task_id="T1",
            subquestion="Top categories",
            priority=1,
            rationale="Check revenue",
            table="category_analytics",
            analysis_plan=embedded_plan,
        )
        with patch("investigation_agent.generate_sql", return_value="DROP TABLE category_analytics"):
            ev = ia.execute_investigation_task(task)
        self.assertEqual(ev.status, "failed")
        self.assertIn("validation", (ev.error or "").lower())
        self.assertEqual(ev.sql_executions_used, 0)

    def test_max_sql_execution_budget_skips_tasks_when_exhausted(self) -> None:
        task = ia.InvestigationTask(
            task_id="T4",
            subquestion="Extra step",
            priority=4,
            rationale="Extra",
        )
        ev = ia.execute_investigation_task(task, remaining_sql_budget=0)
        self.assertEqual(ev.status, "skipped")
        self.assertEqual(ev.sql_executions_used, 0)

    def test_successful_multistep_investigation_and_provenance(self) -> None:
        inv_json = json.dumps(
            {
                "answerable": True,
                "reason": "",
                "tasks": [
                    {
                        "task_id": "T1",
                        "subquestion": "Monthly item revenue over time",
                        "priority": 1,
                        "rationale": "Identify revenue trend",
                        "table": "order_analytics",
                        "analysis_plan": {
                            "objective": "Monthly revenue",
                            "answerable": True,
                            "reason": "",
                            "table": "order_analytics",
                            "metrics": ["item_revenue"],
                            "dimensions": ["order_purchase_timestamp"],
                            "filters": [],
                            "aggregation": "sum",
                            "sort_by": "order_purchase_timestamp",
                            "sort_direction": "asc",
                            "limit": 100,
                        },
                    },
                    {
                        "task_id": "T2",
                        "subquestion": "Top product categories by revenue in 2018-05",
                        "priority": 2,
                        "rationale": "Category contribution",
                        "table": "category_monthly_analytics",
                        "analysis_plan": {
                            "objective": "Category monthly revenue",
                            "answerable": True,
                            "reason": "",
                            "table": "category_monthly_analytics",
                            "metrics": ["item_revenue"],
                            "dimensions": ["product_category"],
                            "filters": [],
                            "aggregation": "sum",
                            "sort_by": "item_revenue",
                            "sort_direction": "desc",
                            "limit": 10,
                        },
                    },
                ],
            }
        )
        sql_t1 = (
            "SELECT strftime(order_purchase_timestamp, '%Y-%m') AS purchase_month, "
            "SUM(item_revenue) AS item_revenue FROM order_analytics "
            "GROUP BY 1 ORDER BY 1 LIMIT 25"
        )
        sql_t2 = (
            "SELECT product_category, SUM(item_revenue) AS item_revenue "
            "FROM category_monthly_analytics WHERE purchase_month = '2018-05' "
            "GROUP BY product_category ORDER BY item_revenue DESC LIMIT 10"
        )
        synthesis_json = json.dumps(
            {
                "executive_summary": "Watches gifts led May 2018 category revenue at R$ 123,872.66.",
                "key_findings": [
                    {
                        "claim": "In May 2018, watches_gifts generated R$ 123,872.66 in item revenue.",
                        "evidence_task_ids": ["T2"],
                        "category": "driver",
                    }
                ],
                "supporting_numerical_evidence": [
                    "watches_gifts item_revenue in 2018-05 was 123,872.66."
                ],
                "segment_comparisons": ["watches_gifts led top categories in 2018-05."],
                "business_recommendations": ["Monitor top-performing categories monthly."],
                "limitations_and_uncertainties": ["Observational metrics show correlation, not causation."],
            }
        )

        with (
            patch("investigation_agent._call_gemini_text", side_effect=[inv_json, synthesis_json]),
            patch("investigation_agent.generate_sql", side_effect=[sql_t1, sql_t2]),
        ):
            report = ia.run_investigation("Why did revenue shift by category?")

        self.assertEqual(report.sql_executions_total, 2)
        self.assertEqual([ev.status for ev in report.evidence], ["ok", "ok"])
        self.assertFalse(report.used_fallback_synthesis)
        self.assertEqual(report.key_findings[0].evidence_task_ids, ["T2"])

    def test_partial_failure_preserves_successful_evidence(self) -> None:
        inv_json = json.dumps(
            {
                "answerable": True,
                "reason": "",
                "tasks": [
                    {
                        "task_id": "T1",
                        "subquestion": "Top categories",
                        "priority": 1,
                        "rationale": "Categories",
                        "table": "category_analytics",
                        "analysis_plan": {
                            "objective": "Top categories",
                            "answerable": True,
                            "reason": "",
                            "table": "category_analytics",
                            "metrics": ["item_revenue"],
                            "dimensions": ["product_category"],
                            "filters": [],
                            "aggregation": "sum",
                            "sort_by": "item_revenue",
                            "sort_direction": "desc",
                            "limit": 5,
                        },
                    },
                    {
                        "task_id": "T2",
                        "subquestion": "Broken SQL step",
                        "priority": 2,
                        "rationale": "Fails validation",
                        "table": "order_analytics",
                        "analysis_plan": {
                            "objective": "Broken",
                            "answerable": True,
                            "reason": "",
                            "table": "order_analytics",
                            "metrics": ["item_revenue"],
                            "dimensions": ["customer_state"],
                            "filters": [],
                            "aggregation": "sum",
                            "sort_by": "item_revenue",
                            "sort_direction": "desc",
                            "limit": 5,
                        },
                    },
                ],
            }
        )
        sql_t1 = "SELECT product_category, item_revenue FROM category_analytics ORDER BY item_revenue DESC LIMIT 5"
        sql_t2 = "SELECT * FROM order_analytics"  # Blocked by SQL validator

        with (
            patch(
                "investigation_agent._call_gemini_text",
                side_effect=[inv_json, ia.InvestigationError("Synthesis timeout")],
            ),
            patch("investigation_agent.generate_sql", side_effect=[sql_t1, sql_t2]),
        ):
            report = ia.run_investigation("Analyze category drivers")

        self.assertEqual([ev.status for ev in report.evidence], ["ok", "failed"])
        self.assertTrue(report.used_fallback_synthesis)
        self.assertGreaterEqual(len(report.key_findings), 1)
        self.assertEqual(report.key_findings[0].evidence_task_ids, ["T1"])

    def test_fabricated_numbers_and_causal_overclaims_trigger_grounded_fallback(self) -> None:
        plan = ia.InvestigationPlan(
            question="Why did revenue drop?",
            answerable=True,
            tasks=[ia.InvestigationTask("T1", "Top categories", 1, "Check revenue")],
        )
        df = pd.DataFrame({"product_category": ["health_beauty"], "item_revenue": [1258681.34]})
        ev = [ia.TaskEvidence(task=plan.tasks[0], display_df=df, status="ok", sql_executions_used=1)]

        fabricated_json = json.dumps(
            {
                "executive_summary": "Revenue dropped by 99.9% and was solely caused by shipping fees.",
                "key_findings": [
                    {
                        "claim": "Category lost 88,888,888 in revenue.",
                        "evidence_task_ids": ["T1"],
                        "category": "driver",
                    }
                ],
                "supporting_numerical_evidence": [],
                "segment_comparisons": [],
                "business_recommendations": [],
                "limitations_and_uncertainties": [],
            }
        )
        with patch("investigation_agent._call_gemini_text", return_value=fabricated_json):
            report = ia.verify_and_synthesize_report("Why did revenue drop?", plan, ev)
        self.assertTrue(report.used_fallback_synthesis)
        self.assertNotIn("88,888,888", report.executive_summary)

        causal_json = json.dumps(
            {
                "executive_summary": "This proves that health_beauty solely caused the outcome at 1,258,681.34.",
                "key_findings": [
                    {
                        "claim": "health_beauty recorded 1,258,681.34.",
                        "evidence_task_ids": ["T1"],
                        "category": "driver",
                    }
                ],
                "supporting_numerical_evidence": [],
                "segment_comparisons": [],
                "business_recommendations": [],
                "limitations_and_uncertainties": [],
            }
        )
        with patch("investigation_agent._call_gemini_text", return_value=causal_json):
            report2 = ia.verify_and_synthesize_report("Why did revenue drop?", plan, ev)
        self.assertTrue(report2.used_fallback_synthesis)

    def test_time_period_completeness_detection_and_disclosure(self) -> None:
        monthly_df = pd.DataFrame(
            {
                "purchase_month": ["2017-01", "2017-02", "2017-03", "2017-04", "2017-05", "2017-06"],
                "min_date": ["2017-01-10", "2017-02-01", "2017-03-01", "2017-04-01", "2017-05-01", "2017-06-01"],
                "max_date": ["2017-01-31", "2017-02-28", "2017-03-31", "2017-04-29", "2017-05-31", "2017-06-12"],
                "order_count": [400, 1000, 1100, 20, 1050, 300],
                "item_revenue": [40000.0, 100000.0, 110000.0, 1500.0, 105000.0, 30000.0],
            }
        )
        assessment = iana.assess_month_completeness(monthly_df)
        self.assertIn("2017-01", assessment.confirmed_incomplete_months)
        self.assertIn("2017-06", assessment.confirmed_incomplete_months)
        self.assertIn("2017-04", assessment.suspicious_sparse_months)
        self.assertEqual(assessment.complete_months, ["2017-02", "2017-03", "2017-05"])
        self.assertEqual(len(assessment.annotated_df), 6)

        empty_assessment = iana.assess_month_completeness(pd.DataFrame())
        self.assertEqual(empty_assessment.complete_months, [])

    def test_category_period_over_period_decline_vs_highest_revenue(self) -> None:
        df = pd.DataFrame(
            {
                "product_category": [
                    "high_rev_growing", "high_rev_growing",
                    "mid_rev_declining", "mid_rev_declining",
                    "new_category",
                ],
                "purchase_month": [
                    "2018-07", "2018-08",
                    "2018-07", "2018-08",
                    "2018-08",
                ],
                "item_revenue": [5000.0, 5500.0, 2000.0, 1200.0, 900.0],
            }
        )
        comp = iana.compute_category_period_changes(df, "2018-07", "2018-08")
        # Largest decline is mid_rev_declining (-800, -40%), NOT high_rev_growing
        self.assertEqual(comp.declining_df.iloc[0]["product_category"], "mid_rev_declining")
        self.assertAlmostEqual(float(comp.declining_df.iloc[0]["revenue_change"]), -800.0)
        self.assertAlmostEqual(float(comp.declining_df.iloc[0]["pct_change"]), -40.0)
        self.assertAlmostEqual(float(comp.declining_df.iloc[0]["decline_contribution_pct"]), 100.0)
        self.assertEqual(comp.increasing_df.iloc[0]["product_category"], "high_rev_growing")
        self.assertEqual(comp.insufficient_df.iloc[0]["product_category"], "new_category")
        self.assertTrue(pd.isna(comp.insufficient_df.iloc[0]["pct_change"]))

    def test_customer_state_period_over_period_decline_vs_volume(self) -> None:
        df = pd.DataFrame(
            {
                "customer_state": ["SP", "SP", "BA", "BA", "RR"],
                "purchase_month": ["2018-07", "2018-08", "2018-07", "2018-08", "2018-08"],
                "item_revenue": [10000.0, 10500.0, 4000.0, 2200.0, 300.0],
                "order_count": [100, 108, 40, 20, 3],
            }
        )
        comp = iana.compute_state_period_changes(df, "2018-07", "2018-08")
        # Highest volume state is SP, but largest decline state is BA (-1800, -45%, -20 orders, -50%)
        self.assertEqual(comp.declining_by_revenue_df.iloc[0]["customer_state"], "BA")
        self.assertAlmostEqual(float(comp.declining_by_revenue_df.iloc[0]["revenue_change"]), -1800.0)
        self.assertAlmostEqual(float(comp.declining_by_revenue_df.iloc[0]["revenue_pct_change"]), -45.0)
        self.assertEqual(int(comp.declining_by_orders_df.iloc[0]["order_change"]), -20)
        self.assertAlmostEqual(float(comp.declining_by_orders_df.iloc[0]["order_pct_change"]), -50.0)
        self.assertEqual(comp.improving_df.iloc[0]["customer_state"], "SP")
        self.assertEqual(comp.insufficient_df.iloc[0]["customer_state"], "RR")

    def test_real_duckdb_decline_investigation_and_intent_classification(self) -> None:
        self.assertIn("decline", iana.classify_analytical_intent("Which categories contributed most to revenue decline?"))
        self.assertIn("increase", iana.classify_analytical_intent("Which categories saw revenue increase?"))

        with patch("investigation_agent._call_gemini_text", side_effect=ia.InvestigationError("offline")):
            report = ia.run_investigation(
                "Why did revenue decline, which product categories contributed most to the decline, and which customer states were most affected?"
            )
        self.assertEqual(report.sql_executions_total, 3)
        self.assertTrue(all(ev.status == "ok" for ev in report.evidence))
        # Genuine decline between complete months 2018-07 and 2018-08
        self.assertIn("2018-07", report.executive_summary)
        self.assertIn("2018-08", report.executive_summary)
        # Category decline leader is watches_gifts (-23,935.53), NOT health_beauty (highest total revenue)
        self.assertEqual(report.evidence[1].display_df.iloc[0]["product_category"], "watches_gifts")
        self.assertLess(float(report.evidence[1].display_df.iloc[0]["revenue_change"]), 0.0)
        # State decline leader is Bahia (BA), NOT Sao Paulo (SP)
        self.assertIn("BA", str(report.evidence[2].display_df.iloc[0]["customer_state"]))
        self.assertLess(float(report.evidence[2].display_df.iloc[0]["revenue_change"]), 0.0)
        # Incomplete/sparse months disclosed, and NEVER used in findings or segment comparisons
        lim_text = " ".join(report.limitations_and_uncertainties)
        self.assertIn("2018-09", lim_text)
        self.assertIn("2018-10", lim_text)
        self.assertIn("2016-12", lim_text)
        findings_and_comp = " ".join(
            [report.executive_summary]
            + [f.claim for f in report.key_findings]
            + report.segment_comparisons
            + report.supporting_numerical_evidence
        )
        for excluded_m in ("2016-09", "2016-10", "2016-12", "2018-09", "2018-10"):
            self.assertNotIn(excluded_m, findings_and_comp)
        # Revenue-decline question must not surface unrelated 2017-11 order_count peak
        self.assertNotIn("2017-11", findings_and_comp)
        self.assertNotIn("on order_count", findings_and_comp)
        # Full-year 2018 complete-month trajectory and aligned periods are present
        self.assertIn("2018-01", findings_and_comp)
        self.assertIn("2018-07 vs. 2018-08", findings_and_comp)

    def test_incomplete_period_cited_as_decline_triggers_fallback(self) -> None:
        monthly_df = pd.DataFrame(
            {
                "purchase_month": ["2018-07", "2018-08", "2018-09"],
                "min_date": ["2018-07-01", "2018-08-01", "2018-09-03"],
                "max_date": ["2018-07-31", "2018-08-31", "2018-09-29"],
                "order_count": [6292, 6512, 16],
                "item_revenue": [895507.22, 854686.33, 145.00],
            }
        )
        assessment = iana.assess_month_completeness(monthly_df)
        plan = ia.InvestigationPlan(
            question="Why did revenue decline?",
            answerable=True,
            tasks=[ia.InvestigationTask("T1", "Monthly trend", 1, "Trend")],
        )
        ev = [ia.TaskEvidence(task=plan.tasks[0], display_df=assessment.annotated_df, status="ok", sql_executions_used=1)]
        bad_json = json.dumps(
            {
                "executive_summary": "Revenue dropped sharply in 2018-09 to 145.00.",
                "key_findings": [
                    {
                        "claim": "2018-09 showed a major decline to 145.00.",
                        "evidence_task_ids": ["T1"],
                        "category": "trend",
                    }
                ],
                "supporting_numerical_evidence": [],
                "segment_comparisons": [],
                "business_recommendations": [],
                "limitations_and_uncertainties": ["None."],
            }
        )
        with patch("investigation_agent._call_gemini_text", return_value=bad_json):
            rep = ia.verify_and_synthesize_report(
                "Why did revenue decline?",
                plan,
                ev,
                completeness=assessment,
                comparable_periods=("2018-07", "2018-08", "Latest complete months"),
            )
        self.assertTrue(rep.used_fallback_synthesis)

    def test_cross_report_verification_rejects_incomplete_comparison_and_order_volume_mismatch(self) -> None:
        monthly_df = pd.DataFrame(
            {
                "purchase_month": ["2016-12", "2017-11", "2018-07", "2018-08"],
                "min_date": ["2016-12-23", "2017-11-01", "2018-07-01", "2018-08-01"],
                "max_date": ["2016-12-23", "2017-11-30", "2018-07-31", "2018-08-31"],
                "order_count": [1, 7544, 6292, 6512],
                "item_revenue": [10.90, 1000000.0, 895507.22, 854686.33],
            }
        )
        assessment = iana.assess_month_completeness(monthly_df)
        with self.assertRaises(ia.InvestigationError):
            ia._validate_texts_against_evidence(
                ["2017-11 (7,544.00) vs. 2016-12 (1.00) on order_count."],
                [assessment.annotated_df],
                has_temporal_evidence=True,
                completeness=assessment,
                question="Why did revenue decline?",
            )

    def test_valid_gemini_period_over_period_synthesis_passes_without_fallback(self) -> None:
        valid_synthesis = json.dumps(
            {
                "executive_summary": (
                    "Between 2018-07 and 2018-08, complete-month item_revenue changed by "
                    "-40,820.89 (-4.56%), from 895,507.22 to 854,686.33. "
                    "watches_gifts (-23,935.53) and Bahia (BA) (-20,799.97) had the largest declines."
                ),
                "key_findings": [
                    {
                        "claim": "2018-07 vs. 2018-08 item_revenue changed by -40,820.89 (-4.56%).",
                        "evidence_task_ids": ["T1"],
                        "category": "trend",
                    },
                    {
                        "claim": "watches_gifts declined by -23,935.53 (-24.88%) from 96,212.59 to 72,277.06.",
                        "evidence_task_ids": ["T2"],
                        "category": "driver",
                    },
                    {
                        "claim": "Bahia (BA) declined by -20,799.97 (-48.77%) from 42,646.81 to 21,846.84.",
                        "evidence_task_ids": ["T3"],
                        "category": "segment",
                    },
                ],
                "supporting_numerical_evidence": [
                    "2018-07: 895,507.22; 2018-08: 854,686.33."
                ],
                "segment_comparisons": [
                    "watches_gifts (-23,935.53) vs cool_stuff (-14,197.03)."
                ],
                "business_recommendations": [
                    "Review watches_gifts and Bahia (BA) conversion drivers."
                ],
                "limitations_and_uncertainties": [
                    "Observational data shows correlation rather than proven causation."
                ],
            }
        )
        with patch("investigation_agent._call_gemini_text", return_value=valid_synthesis):
            rep = ia.run_investigation(
                "Why did revenue decline, which product categories contributed most to the decline, and which customer states were most affected?"
            )
        self.assertFalse(rep.used_fallback_synthesis)
        self.assertIsNone(rep.fallback_reason)
        self.assertEqual(len(rep.key_findings), 3)

    def test_per_task_aggregate_sums_pass_and_unsupported_totals_fail(self) -> None:
        # Legitimate column sums across T2 (top 15 categories) & T3 (top 15 states) must pass,
        # while fabricated/unsupported aggregate totals must still trigger fallback.
        valid_with_totals = json.dumps(
            {
                "executive_summary": (
                    "Across the top 15 declining categories in T2, revenue fell by -107,280.94 (-33.86%, "
                    "from 316,808.59 to 209,527.65). Across T3 states, revenue changed by -101,153.20 "
                    "(-21.72%) from a 465,628.72 baseline."
                ),
                "key_findings": [
                    {
                        "claim": "Top 15 categories in T2 declined by -107,280.94 (316,808.59 to 209,527.65).",
                        "evidence_task_ids": ["T2"],
                        "category": "driver",
                    },
                    {
                        "claim": "Top 15 states in T3 declined by -101,153.20 from 465,628.72.",
                        "evidence_task_ids": ["T3"],
                        "category": "segment",
                    },
                ],
                "supporting_numerical_evidence": [],
                "segment_comparisons": [],
                "business_recommendations": [],
                "limitations_and_uncertainties": ["Correlation only."],
            }
        )
        with patch("investigation_agent._call_gemini_text", return_value=valid_with_totals):
            rep_ok = ia.run_investigation(
                "Why did revenue decline, which product categories contributed most to the decline, and which customer states were most affected?"
            )
        self.assertFalse(rep_ok.used_fallback_synthesis)
        self.assertIsNone(rep_ok.fallback_reason)

        bad_total = json.dumps(
            {
                "executive_summary": "Total revenue across T2 was 500,000.00.",
                "key_findings": [
                    {
                        "claim": "T2 revenue dropped by -999,999.99.",
                        "evidence_task_ids": ["T2"],
                        "category": "driver",
                    }
                ],
                "supporting_numerical_evidence": [],
                "segment_comparisons": [],
                "business_recommendations": [],
                "limitations_and_uncertainties": ["Correlation only."],
            }
        )
        with patch("investigation_agent._call_gemini_text", return_value=bad_total):
            rep_bad = ia.run_investigation(
                "Why did revenue decline, which product categories contributed most to the decline, and which customer states were most affected?"
            )
        self.assertTrue(rep_bad.used_fallback_synthesis)
        self.assertIsNotNone(rep_bad.fallback_reason)

    def test_evidence_context_exposes_named_segments_and_t1_reconciliation(self) -> None:
        with patch("investigation_agent._call_gemini_text", side_effect=ia.InvestigationError("offline")):
            rep = ia.run_investigation(
                "Why did revenue decline during 2018, which product categories contributed most to the decline, and which customer states were most affected?"
            )
        ctx = ia._build_evidence_context(rep.evidence)
        # T1 reconciliation between 20 complete months and 25 total dataset months
        self.assertIn("99,092", ctx)
        self.assertIn("99,441", ctx)
        self.assertIn("13,541,712.78", ctx)
        self.assertIn("13,591,643.70", ctx)
        self.assertIn("2018-07", ctx)
        self.assertIn("2018-08", ctx)
        # T2 and T3 actual named segments are present in context
        self.assertIn("watches_gifts", ctx)
        self.assertIn("Bahia (BA)", ctx)

        # Synthesis citing named categories, named states, and T1 reconciliation passes without fallback
        named_synthesis = json.dumps(
            {
                "executive_summary": (
                    "Across the 20 complete months (99,092 orders; 13,541,712.78 revenue out of "
                    "99,441 orders and 13,591,643.70 total), 2018-07 to 2018-08 declined by "
                    "-40,820.89 (-4.56%). watches_gifts (-23,935.53) and Bahia (BA) (-20,799.97) led declines."
                ),
                "key_findings": [
                    {
                        "claim": "watches_gifts declined by -23,935.53 (-24.88%) from 96,212.59 to 72,277.06.",
                        "evidence_task_ids": ["T2"],
                        "category": "driver",
                    },
                    {
                        "claim": "Bahia (BA) declined by -20,799.97 (-48.77%) from 42,646.81 to 21,846.84.",
                        "evidence_task_ids": ["T3"],
                        "category": "segment",
                    },
                ],
                "supporting_numerical_evidence": [
                    "Excluded 5 incomplete/sparse months accounted for 349 orders and 49,930.92 revenue."
                ],
                "segment_comparisons": [
                    "watches_gifts (-23,935.53, -24.88%) vs cool_stuff (-14,197.03, -46.47%).",
                    "Bahia (BA) (-20,799.97, -48.77%) vs Espírito Santo (ES) (-13,536.31, -44.90%).",
                ],
                "business_recommendations": [
                    "Audit watches_gifts pricing and Bahia (BA) fulfillment delays."
                ],
                "limitations_and_uncertainties": [
                    "Observational metrics show correlation, not causation; top 15 subsets do not represent all segments."
                ],
            }
        )
        with patch("investigation_agent._call_gemini_text", return_value=named_synthesis):
            rep_ok = ia.run_investigation(
                "Why did revenue decline during 2018, which product categories contributed most to the decline, and which customer states were most affected?"
            )
        self.assertFalse(rep_ok.used_fallback_synthesis)
        self.assertIsNone(rep_ok.fallback_reason)


if __name__ == "__main__":
    unittest.main()
