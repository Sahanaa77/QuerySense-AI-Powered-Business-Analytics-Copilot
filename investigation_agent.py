from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
import re
from typing import Any, Callable

import pandas as pd

import analytics_agent
from investigation_analytics import (
    CompletenessAssessment,
    assess_month_completeness,
    classify_analytical_intent,
    compute_category_period_changes,
    compute_state_period_changes,
    select_comparable_periods,
    summarize_complete_month_trajectory,
)
import planner_agent
from planner_agent import (
    EXPOSED_TABLES,
    SCHEMA,
    AnalysisPlan,
    PlannerError,
    parse_plan_response,
    plan_analysis,
)
from query_executor import QueryResult, execute_query_with_metadata
from result_presenter import build_chart, format_display_dataframe
from sql_generator import generate_sql
from sql_validator import validate_sql_for_execution
from visualization_agent import VisualizationDecision, select_visualization

MAX_INVESTIGATION_TASKS = 4
MAX_SQL_EXECUTIONS = 6

MODEL_NAME = planner_agent.MODEL_NAME
client = planner_agent.client
logger = logging.getLogger(__name__)

_CAUSAL_OVERCLAIM_RE = re.compile(
    r"\b(?:proves?\s+that|solely\s+caused\s+by|directly\s+caused\s+by|guaranteed\s+to\s+cause)\b",
    re.IGNORECASE,
)


class InvestigationError(Exception):
    """Raised when investigation planning or synthesis cannot produce a valid structure."""


@dataclass(frozen=True)
class InvestigationTask:
    """One decomposed analytical subquestion in an investigation."""

    task_id: str
    subquestion: str
    priority: int
    rationale: str
    table: str = "order_analytics"
    analysis_plan: AnalysisPlan | None = None
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "subquestion": self.subquestion,
            "priority": self.priority,
            "rationale": self.rationale,
            "table": self.table,
            "analysis_plan": (
                self.analysis_plan.to_dict() if self.analysis_plan is not None else None
            ),
            "depends_on": list(self.depends_on),
        }


@dataclass(frozen=True)
class InvestigationPlan:
    """Bounded multi-step investigation plan."""

    question: str
    answerable: bool
    reason: str = ""
    tasks: list[InvestigationTask] = field(default_factory=list)
    max_tasks: int = MAX_INVESTIGATION_TASKS
    max_sql_executions: int = MAX_SQL_EXECUTIONS

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answerable": self.answerable,
            "reason": self.reason,
            "tasks": [t.to_dict() for t in self.tasks],
            "max_tasks": self.max_tasks,
            "max_sql_executions": self.max_sql_executions,
        }


@dataclass
class TaskEvidence:
    """Executed SQL, DataFrame, chart, and error state for one InvestigationTask."""

    task: InvestigationTask
    plan: AnalysisPlan | None = None
    raw_sql: str | None = None
    validated_sql: str | None = None
    query_result: QueryResult | None = None
    display_df: pd.DataFrame | None = None
    viz_decision: VisualizationDecision | None = None
    chart_fig: Any | None = None
    status: str = "pending"  # "ok" | "failed" | "skipped"
    error: str | None = None
    sql_executions_used: int = 0


@dataclass(frozen=True)
class InvestigationFinding:
    """One verified finding linked to its supporting TaskEvidence IDs."""

    claim: str
    evidence_task_ids: list[str] = field(default_factory=list)
    category: str = "finding"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InvestigationReport:
    """Synthesized, numerically verified multi-step investigation report."""

    question: str
    investigation_plan: InvestigationPlan
    evidence: list[TaskEvidence]
    executive_summary: str
    key_findings: list[InvestigationFinding] = field(default_factory=list)
    supporting_numerical_evidence: list[str] = field(default_factory=list)
    segment_comparisons: list[str] = field(default_factory=list)
    business_recommendations: list[str] = field(default_factory=list)
    limitations_and_uncertainties: list[str] = field(default_factory=list)
    sql_executions_total: int = 0
    used_fallback_synthesis: bool = False
    fallback_reason: str | None = None


INVESTIGATION_PLANNER_PROMPT = """
You are QuerySense Lead Investigator.

Decompose the user's complex business question into at most {max_tasks} focused,
prioritized analytical subquestions that can each be answered with one DuckDB SQL
query using ONLY the schema below.

AVAILABLE SCHEMA:
{schema}

REQUIRED JSON STRUCTURE:
{{
  "answerable": true,
  "reason": "brief explanation if answerable is false, else empty string",
  "tasks": [
    {{
      "task_id": "T1",
      "subquestion": "clear single-query analytical question",
      "priority": 1,
      "rationale": "why this evidence is needed",
      "table": "order_analytics | category_analytics | category_monthly_analytics",
      "depends_on": [],
      "analysis_plan": {{
        "objective": "concise analytical objective",
        "answerable": true,
        "reason": "",
        "table": "order_analytics | category_analytics | category_monthly_analytics",
        "metrics": ["column_from_table"],
        "dimensions": ["column_from_table"],
        "filters": [],
        "aggregation": "none | count | count_distinct | sum | avg | min | max | mixed",
        "sort_by": "column_or_metric_or_null",
        "sort_direction": "asc | desc | null",
        "limit": 100
      }}
    }}
  ]
}}

STRICT RULES:
1. Return ONLY raw JSON (no Markdown fences, no prose).
2. Produce between 1 and {max_tasks} tasks when answerable is true.
3. Distinguish analytical intent carefully:
   - "highest/lowest" asks for totals/rankings; "decline/drop/increase/affected" asks for period-over-period change (Current - Previous) across comparable complete months.
   - "contribution" asks for share of the change, not share of total revenue.
   - Distinguish revenue vs. order volume, and correlation vs. causation.
4. Use category_monthly_analytics for product category trends over purchase_month or by customer_state.
5. Use order_analytics for order status, overall monthly revenue/order trends, delivery delay, payments, and reviews.
6. Never invent tables or columns outside the schema.
7. If the question cannot be answered from the schema, set "answerable": false and "tasks": [].

USER QUESTION:
{question}
"""

SYNTHESIS_PROMPT = """
You are QuerySense Chief Analytics Officer.

Synthesize the executed SQL evidence below into a grounded executive investigation report.

STRICT GROUNDING RULES:
1. Return ONLY raw JSON (no Markdown fences).
2. Every numerical value in your response MUST come directly from the provided query results or simple verified differences/totals of those numbers.
3. Every key finding MUST cite one or more valid task_ids from the provided evidence in "evidence_task_ids".
4. Identify SPECIFIC individual product categories (from T2) and SPECIFIC individual customer states (from T3) by exact name, including their previous value, current value, absolute change, and percentage change. Do NOT report only aggregate sums or column means.
5. In "segment_comparisons", provide specific comparisons of the top individual declining categories and states (with their names, previous/current values, absolute changes, and percentage changes), rather than only mean/average summaries.
6. Clearly distinguish subset totals (e.g., 20 complete months vs. 25 total dataset months; top 15 declining categories/states) from full-dataset totals, and distinguish total changes from averages.
7. Ground "business_recommendations" in the specific categories and states identified in the evidence.
8. Explicitly distinguish observed correlations from unproven causation. Never claim a factor "proves" or "solely caused" an outcome when only observational metrics are present.
9. If the evidence is incomplete or cannot establish a conclusion, state that clearly in "limitations_and_uncertainties".

REQUIRED JSON STRUCTURE:
{{
  "executive_summary": "concise 2-4 sentence synthesis naming the comparable periods, overall change, top declining categories, and most affected states",
  "key_findings": [
    {{
      "claim": "specific grounded finding naming exact categories, states, or periods with exact values",
      "evidence_task_ids": ["T1"],
      "category": "trend | driver | segment | risk"
    }}
  ],
  "supporting_numerical_evidence": ["exact metric statements grounded in the tables"],
  "segment_comparisons": ["individual category and state comparisons with previous, current, absolute, and percentage changes"],
  "business_recommendations": ["actionable next steps naming the specific categories and states from the evidence"],
  "limitations_and_uncertainties": ["explicit correlation vs causation caveats, subset scope, and excluded incomplete months"]
}}

USER QUESTION:
{question}

EXECUTED EVIDENCE:
{evidence_context}
"""


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _call_gemini_text(prompt: str) -> str:
    if client is None:
        raise InvestigationError(
            "GEMINI_API_KEY is not configured. Please set it in .env."
        )
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
    except Exception as exc:  # noqa: BLE001 - wrap API/quota/timeout uniformly
        raise InvestigationError(f"Gemini API error: {exc}") from exc

    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise InvestigationError("Gemini returned an empty response.")
    return text.strip()


def parse_investigation_plan_response(
    raw_text: str,
    question: str,
    max_tasks: int = MAX_INVESTIGATION_TASKS,
) -> InvestigationPlan:
    """Parse and validate a Gemini InvestigationPlan JSON response."""
    effective_max = max(1, min(int(max_tasks), MAX_INVESTIGATION_TASKS))
    cleaned = _strip_json_fences(raw_text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise InvestigationError(f"Malformed investigation plan JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise InvestigationError("Investigation plan must be a JSON object.")

    answerable = payload.get("answerable")
    if not isinstance(answerable, bool):
        raise InvestigationError("Investigation plan must include boolean 'answerable'.")

    reason = str(payload.get("reason") or "").strip()
    if not answerable:
        return InvestigationPlan(
            question=question,
            answerable=False,
            reason=reason or "Question cannot be answered using the exposed schema.",
            tasks=[],
            max_tasks=effective_max,
            max_sql_executions=MAX_SQL_EXECUTIONS,
        )

    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise InvestigationError("Answerable investigation plan must include 'tasks'.")

    tasks: list[InvestigationTask] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_tasks[:effective_max], start=1):
        if not isinstance(item, dict):
            raise InvestigationError("Each investigation task must be an object.")
        subq = str(item.get("subquestion") or "").strip()
        if not subq:
            raise InvestigationError("Each investigation task needs a non-empty subquestion.")

        raw_id = str(item.get("task_id") or f"T{idx}").strip() or f"T{idx}"
        task_id = raw_id if raw_id not in seen_ids else f"T{idx}"
        seen_ids.add(task_id)

        priority_val = item.get("priority", idx)
        priority = int(priority_val) if isinstance(priority_val, int) else idx
        rationale = str(item.get("rationale") or "").strip() or "Supporting investigation step."
        table = str(item.get("table") or "order_analytics").strip()
        if table not in EXPOSED_TABLES:
            table = "order_analytics"

        raw_deps = item.get("depends_on") or []
        depends_on = (
            [str(d).strip() for d in raw_deps if str(d).strip()]
            if isinstance(raw_deps, list)
            else []
        )

        embedded_plan: AnalysisPlan | None = None
        raw_plan = item.get("analysis_plan")
        if isinstance(raw_plan, dict):
            try:
                embedded_plan = parse_plan_response(json.dumps(raw_plan))
            except PlannerError:
                embedded_plan = None

        tasks.append(
            InvestigationTask(
                task_id=task_id,
                subquestion=subq,
                priority=priority,
                rationale=rationale,
                table=table,
                analysis_plan=embedded_plan,
                depends_on=depends_on,
            )
        )

    tasks.sort(key=lambda t: t.priority)
    return InvestigationPlan(
        question=question,
        answerable=True,
        reason=reason,
        tasks=tasks,
        max_tasks=effective_max,
        max_sql_executions=MAX_SQL_EXECUTIONS,
    )


def plan_investigation(
    question: str,
    max_tasks: int = MAX_INVESTIGATION_TASKS,
) -> InvestigationPlan:
    """Decompose a complex analytics question into a bounded InvestigationPlan."""
    cleaned_q = str(question or "").strip()
    if not cleaned_q:
        raise InvestigationError("Question must not be empty.")
    effective_max = max(1, min(int(max_tasks), MAX_INVESTIGATION_TASKS))
    prompt = INVESTIGATION_PLANNER_PROMPT.format(
        max_tasks=effective_max,
        schema=SCHEMA,
        question=cleaned_q,
    )
    raw_text = _call_gemini_text(prompt)
    return parse_investigation_plan_response(
        raw_text, question=cleaned_q, max_tasks=effective_max
    )


def _summarize_prior_evidence(prior_evidence: list[TaskEvidence] | None) -> str:
    if not prior_evidence:
        return ""
    snippets: list[str] = []
    for ev in prior_evidence:
        if ev.status != "ok" or ev.display_df is None or ev.display_df.empty:
            continue
        preview = ev.display_df.head(5).to_dict(orient="records")
        snippets.append(f"[{ev.task.task_id}: {ev.task.subquestion}] -> {preview}")
    if not snippets:
        return ""
    return "\n\nPrior investigation context:\n" + "\n".join(snippets)


def execute_investigation_task(
    task: InvestigationTask,
    prior_evidence: list[TaskEvidence] | None = None,
    remaining_sql_budget: int = MAX_SQL_EXECUTIONS,
) -> TaskEvidence:
    """Execute one InvestigationTask through plan -> SQL -> validate -> DuckDB."""
    if remaining_sql_budget <= 0:
        return TaskEvidence(
            task=task,
            status="skipped",
            error="Maximum SQL execution budget reached.",
        )

    plan = task.analysis_plan
    try:
        if not isinstance(plan, AnalysisPlan):
            plan = plan_analysis(task.subquestion)
    except Exception as exc:  # noqa: BLE001
        return TaskEvidence(
            task=task,
            plan=None,
            status="failed",
            error=f"Planning failed: {exc}",
        )

    if not plan.answerable:
        return TaskEvidence(
            task=task,
            plan=plan,
            status="skipped",
            error=plan.reason or "Subquestion is not answerable with exposed schema.",
        )

    prompt_question = task.subquestion + _summarize_prior_evidence(prior_evidence)
    try:
        raw_sql = generate_sql(prompt_question, plan=plan)
    except Exception as exc:  # noqa: BLE001
        return TaskEvidence(
            task=task,
            plan=plan,
            status="failed",
            error=f"SQL generation failed: {exc}",
        )

    try:
        validated = validate_sql_for_execution(raw_sql)
    except ValueError as exc:
        return TaskEvidence(
            task=task,
            plan=plan,
            raw_sql=raw_sql,
            status="failed",
            error=f"SQL validation blocked execution: {exc}",
        )

    try:
        query_result = execute_query_with_metadata(validated.execution_sql)
    except Exception as exc:  # noqa: BLE001
        return TaskEvidence(
            task=task,
            plan=plan,
            raw_sql=raw_sql,
            validated_sql=validated.display_sql,
            status="failed",
            error=f"Query execution failed: {exc}",
            sql_executions_used=1,
        )

    display_df = format_display_dataframe(query_result.dataframe)
    viz_decision = select_visualization(
        question=task.subquestion,
        plan=plan,
        dataframe=display_df,
    )
    chart_fig = None
    if viz_decision.should_display:
        chart_fig = build_chart(decision=viz_decision, display_df=display_df)

    return TaskEvidence(
        task=task,
        plan=plan,
        raw_sql=raw_sql,
        validated_sql=validated.display_sql,
        query_result=query_result,
        display_df=display_df,
        viz_decision=viz_decision,
        chart_fig=chart_fig,
        status="ok",
        sql_executions_used=1,
    )


def _has_temporal_column(df: pd.DataFrame) -> bool:
    return any(
        any(
            token in str(col).lower()
            for token in ("date", "month", "year", "time", "day", "week", "quarter")
        )
        for col in df.columns
    )


def _build_evidence_context(evidence: list[TaskEvidence]) -> str:
    blocks: list[str] = []
    for ev in evidence:
        if ev.status == "ok" and ev.display_df is not None:
            full_df = ev.display_df
            context_df = full_df
            scope_note = f"Returned rows ({len(full_df)}):"
            if "completeness_status" in full_df.columns:
                complete_rows = full_df[full_df["completeness_status"] == "complete"]
                excluded_rows = full_df[full_df["completeness_status"] != "complete"]
                if not complete_rows.empty:
                    context_df = complete_rows.copy()
                    full_orders = int(pd.to_numeric(full_df["order_count"], errors="coerce").fillna(0).sum())
                    full_rev = float(pd.to_numeric(full_df["item_revenue"], errors="coerce").fillna(0).sum())
                    comp_orders = int(pd.to_numeric(complete_rows["order_count"], errors="coerce").fillna(0).sum())
                    comp_rev = float(pd.to_numeric(complete_rows["item_revenue"], errors="coerce").fillna(0).sum())
                    scope_note = (
                        f"Complete-month subset ({len(complete_rows)} of {len(full_df)} months): "
                        f"{comp_orders:,} orders, {comp_rev:,.2f} item_revenue "
                        f"(excluded {len(excluded_rows)} incomplete/sparse months totaling "
                        f"{full_orders - comp_orders:,} orders and {full_rev - comp_rev:,.2f} item_revenue; "
                        f"full dataset = {full_orders:,} orders, {full_rev:,.2f} item_revenue)."
                    )
            elif "revenue_change" in full_df.columns:
                scope_note = (
                    f"Top {len(full_df)} rows sorted by revenue_change ascending "
                    f"(subset of segments, not the entire dataset):"
                )

            truncated = bool(ev.query_result and ev.query_result.truncated)
            has_ts = _has_temporal_column(context_df)
            preview_cols = [
                c
                for c in context_df.columns
                if c not in {"min_date", "max_date", "completeness_reason"}
            ]
            preview_df = (
                context_df[preview_cols].tail(12)
                if "completeness_status" in full_df.columns
                else context_df[preview_cols].head(12)
            )
            rows_preview = preview_df.to_dict(orient="records")
            blocks.append(
                f"Task {ev.task.task_id}: {ev.task.subquestion}\n"
                f"SQL: {ev.validated_sql}\n"
                f"{scope_note}\n"
                f"Top rows:\n{json.dumps(rows_preview, default=str)}\n"
                f"Summary:\n{analytics_agent._build_data_context(context_df, has_ts, truncated)}"
            )
        else:
            blocks.append(
                f"Task {ev.task.task_id}: {ev.task.subquestion}\n"
                f"Status: {ev.status} ({ev.error})"
            )
    return "\n\n---\n\n".join(blocks)


def _collect_verified_period_numbers(
    supporting_dfs: list[pd.DataFrame],
    completeness: CompletenessAssessment | None = None,
) -> set[float]:
    """Compute exact verifiable per-task aggregates, period changes, and cell values."""
    verified: set[float] = set()
    for df in supporting_dfs:
        work = df
        if "completeness_status" in work.columns:
            # Also include full-table totals (25 months) alongside complete-month subset (20 months)
            # so reconciliation statements (e.g. 99,441 vs 99,092) pass verification.
            for full_col in ("order_count", "item_revenue"):
                if full_col in work.columns:
                    full_s = pd.to_numeric(work[full_col], errors="coerce").dropna()
                    if not full_s.empty:
                        verified.add(float(full_s.sum()))
                        verified.add(round(float(full_s.sum()), 2))
            verified.add(float(len(work)))
            complete_rows = work[work["completeness_status"] == "complete"]
            if not complete_rows.empty:
                excluded_rows = work[work["completeness_status"] != "complete"]
                verified.add(float(len(excluded_rows)))
                for full_col in ("order_count", "item_revenue"):
                    if full_col in work.columns and not excluded_rows.empty:
                        excl_sum = float(pd.to_numeric(excluded_rows[full_col], errors="coerce").fillna(0).sum())
                        verified.add(excl_sum)
                        verified.add(round(excl_sum, 2))
                work = complete_rows.sort_values("purchase_month", kind="mergesort").reset_index(drop=True)
        verified.add(float(len(work)))
        if "purchase_month" in work.columns:
            for m_val in work["purchase_month"].dropna().astype(str):
                if len(m_val) >= 4 and m_val[:4].isdigit():
                    verified.add(float(int(m_val[:4])))
        if "previous_revenue" in work.columns and "revenue_change" in work.columns:
            prev_sum = float(pd.to_numeric(work["previous_revenue"], errors="coerce").dropna().sum())
            chg_sum = float(pd.to_numeric(work["revenue_change"], errors="coerce").dropna().sum())
            if prev_sum > 0:
                agg_pct = (chg_sum / prev_sum) * 100.0
                for val in (agg_pct, round(agg_pct, 2), abs(agg_pct), round(abs(agg_pct), 2)):
                    verified.add(val)
        if "previous_orders" in work.columns and "order_change" in work.columns:
            prev_ord = float(pd.to_numeric(work["previous_orders"], errors="coerce").dropna().sum())
            chg_ord = float(pd.to_numeric(work["order_change"], errors="coerce").dropna().sum())
            if prev_ord > 0:
                ord_pct = (chg_ord / prev_ord) * 100.0
                for val in (ord_pct, round(ord_pct, 2), abs(ord_pct), round(abs(ord_pct), 2)):
                    verified.add(val)
        for col in work.select_dtypes(include="number").columns:
            col_lower = str(col).lower()
            series = pd.to_numeric(work[col], errors="coerce").dropna()
            if series.empty:
                continue
            for v in series.tolist():
                verified.add(float(v))
                verified.add(round(float(v), 2))
            # Per-task column aggregates (mean, min, max; and sum for non-rate columns).
            mean_v = float(series.mean())
            min_v = float(series.min())
            max_v = float(series.max())
            for agg_v in (mean_v, min_v, max_v):
                verified.add(agg_v)
                verified.add(round(agg_v, 2))
            if "pct_change" not in col_lower:
                sum_v = float(series.sum())
                verified.add(sum_v)
                verified.add(round(sum_v, 2))
                if sum_v < 0:
                    verified.add(abs(sum_v))
                    verified.add(round(abs(sum_v), 2))
            if "purchase_month" in work.columns and len(series) >= 2:
                vals = series.tolist()
                for idx in range(1, len(vals)):
                    prev_v, curr_v = float(vals[idx - 1]), float(vals[idx])
                    diff = curr_v - prev_v
                    verified.add(diff)
                    verified.add(round(diff, 2))
                    verified.add(abs(diff))
                    verified.add(round(abs(diff), 2))
                    if prev_v > 0:
                        pct = (diff / prev_v) * 100.0
                        verified.add(pct)
                        verified.add(round(pct, 2))
                        verified.add(abs(pct))
                        verified.add(round(abs(pct), 2))
    if completeness is not None:
        traj = summarize_complete_month_trajectory(completeness)
        if traj.get("has_data"):
            for key in ("first_revenue", "last_revenue", "net_revenue_change", "net_revenue_pct"):
                val = traj.get(key)
                if val is not None:
                    verified.add(float(val))
                    verified.add(round(float(val), 2))
                    verified.add(abs(float(val)))
                    verified.add(round(abs(float(val)), 2))
            for key in ("increasing_month_count", "decreasing_month_count"):
                verified.add(float(traj[key]))
            verified.add(float(len(traj.get("complete_months", []))))
    return verified


_NUM_EXTRACT_RE = re.compile(
    r"(?:R\$\s*)?(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"
    r"(?:\s*(million|billion|thousand|[KMB])\b)?",
    re.IGNORECASE,
)


def _extract_numeric_values(text: str) -> list[float]:
    values: list[float] = []
    scale_map = {"k": 1_000.0, "thousand": 1_000.0, "m": 1_000_000.0, "million": 1_000_000.0, "b": 1_000_000_000.0, "billion": 1_000_000_000.0}
    for num_str, suffix in _NUM_EXTRACT_RE.findall(text):
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue
        if suffix:
            val *= scale_map.get(suffix.strip().lower(), 1.0)
        values.append(val)
    return values


def _is_number_verified(val: float, verified_set: set[float]) -> bool:
    for ref in verified_set:
        tol = max(0.02, abs(ref) * 0.002)
        if abs(val - ref) <= tol:
            return True
    return False


def _validate_texts_against_evidence(
    texts: list[str],
    supporting_dfs: list[pd.DataFrame],
    has_temporal_evidence: bool,
    completeness: CompletenessAssessment | None = None,
    limitations: list[str] | None = None,
    question: str = "",
    supporting_task_ids: list[str] | None = None,
) -> None:
    if not texts:
        return
    task_ids_label = ", ".join(supporting_task_ids or []) or "unspecified"
    intents = classify_analytical_intent(question) if question else set()
    is_revenue_decline_only = (
        "decline" in intents
        and "order" not in question.lower()
        and "volume" not in question.lower()
    )

    for text in texts:
        if _CAUSAL_OVERCLAIM_RE.search(text):
            reason = "Unsupported causal overclaim; observational SQL data only supports correlation."
            logger.warning(
                "Verification rejected sentence=%r | reason=%s | tasks=[%s]",
                text, reason, task_ids_label,
            )
            raise InvestigationError(f"Report contains {reason}")
        if not has_temporal_evidence and analytics_agent._has_unnegated_temporal_claim(text):
            reason = "Time-series trend claim without supporting temporal columns."
            logger.warning(
                "Verification rejected sentence=%r | reason=%s | tasks=[%s]",
                text, reason, task_ids_label,
            )
            raise InvestigationError(f"Report claims {reason}")
        if is_revenue_decline_only and "on order_count" in text.lower():
            reason = "Order-volume comparison presented as primary evidence for a revenue decline question."
            logger.warning(
                "Verification rejected sentence=%r | reason=%s | tasks=[%s]",
                text, reason, task_ids_label,
            )
            raise InvestigationError(reason)

    if completeness is not None:
        incomplete_set = set(completeness.confirmed_incomplete_months) | set(
            completeness.suspicious_sparse_months
        )
        for text in texts:
            lowered = text.lower()
            for m in incomplete_set:
                if (
                    m in text
                    and (
                        "declin" in lowered
                        or "drop" in lowered
                        or "vs." in lowered
                        or "vs " in lowered
                        or "compared to" in lowered
                    )
                    and "excluded" not in lowered
                    and "incomplete" not in lowered
                    and "sparse" not in lowered
                ):
                    reason = f"Incomplete or sparse month {m} cannot be used in comparisons or cited as a business decline."
                    logger.warning(
                        "Verification rejected sentence=%r | claim=%s | reason=%s | tasks=[%s]",
                        text, m, reason, task_ids_label,
                    )
                    raise InvestigationError(reason)

    if not supporting_dfs:
        return

    verified_period_nums = _collect_verified_period_numbers(supporting_dfs, completeness)

    # Validate each text: numbers matching exact per-task aggregates/period changes pass;
    # any remaining numbers must pass analytics_agent._validate_numerical_claims on at least one supporting DataFrame.
    for text in texts:
        cleaned = re.sub(r"\b(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])\b", " ", text)
        cleaned = re.sub(r"\bT\d+\b", " ", cleaned)
        tokens = _extract_numeric_values(cleaned)
        unverified_tokens = [
            tok for tok in tokens if not _is_number_verified(tok, verified_period_nums)
        ]
        if unverified_tokens:
            # Strip already-verified tokens so analytics_agent only judges the remaining ones.
            passed_in_any_df = False
            last_error: Exception | None = None
            for df in supporting_dfs:
                try:
                    analytics_agent._validate_numerical_claims([text], df, plan=None)
                    passed_in_any_df = True
                    break
                except analytics_agent.AnalyticsError as exc:
                    last_error = exc
            if not passed_in_any_df and last_error is not None:
                logger.warning(
                    "Verification rejected sentence=%r | claims=%s | reason=%s | tasks=[%s]",
                    text, unverified_tokens, str(last_error), task_ids_label,
                )
                raise InvestigationError(str(last_error)) from last_error


def _build_deterministic_report(
    question: str,
    investigation_plan: InvestigationPlan,
    evidence: list[TaskEvidence],
    extra_limitation: str | None = None,
    completeness: CompletenessAssessment | None = None,
    comparable_periods: tuple[str, str, str] | None = None,
) -> InvestigationReport:
    successful = [
        ev for ev in evidence if ev.status == "ok" and ev.display_df is not None and not ev.display_df.empty
    ]
    failed = [ev for ev in evidence if ev.status != "ok"]
    total_sql = sum(ev.sql_executions_used for ev in evidence)

    if not successful:
        limitations = [
            "No investigation sub-queries returned non-empty data.",
            *[f"{ev.task.task_id} ({ev.status}): {ev.error}" for ev in failed if ev.error],
        ]
        if completeness:
            limitations.extend(completeness.disclosure_notes)
        if extra_limitation:
            limitations.append(extra_limitation)
        return InvestigationReport(
            question=question,
            investigation_plan=investigation_plan,
            evidence=evidence,
            executive_summary=(
                "The investigation could not gather sufficient supporting data from the "
                "available analytics tables."
            ),
            key_findings=[],
            supporting_numerical_evidence=[],
            segment_comparisons=[],
            business_recommendations=[
                "Verify filter scope or rephrase the question using exposed order or category metrics."
            ],
            limitations_and_uncertainties=limitations,
            sql_executions_total=total_sql,
            used_fallback_synthesis=True,
        )

    findings: list[InvestigationFinding] = []
    num_evidence: list[str] = []
    comparisons: list[str] = []
    intents = classify_analytical_intent(question)
    prefer_revenue = (
        "decline" in intents
        or "revenue" in question.lower()
        or ("order" not in question.lower() and "volume" not in question.lower())
    )
    period_label = (
        f"{comparable_periods[0]} vs. {comparable_periods[1]}"
        if comparable_periods is not None
        else "comparable complete periods"
    )

    for ev in successful:
        df = ev.display_df
        assert df is not None

        # Task with completeness_status: strictly filter to complete months for findings/comparisons.
        if "completeness_status" in df.columns:
            complete_df = (
                df[df["completeness_status"] == "complete"]
                .sort_values("purchase_month", kind="mergesort")
                .reset_index(drop=True)
            )
            if len(complete_df) >= 2:
                if comparable_periods is not None:
                    prev_p, curr_p, _ = comparable_periods
                    prev_rows = complete_df[complete_df["purchase_month"] == prev_p]
                    curr_rows = complete_df[complete_df["purchase_month"] == curr_p]
                    if not prev_rows.empty and not curr_rows.empty:
                        metric_col = "item_revenue" if prefer_revenue and "item_revenue" in complete_df.columns else "order_count"
                        p_val = float(prev_rows.iloc[0][metric_col])
                        c_val = float(curr_rows.iloc[0][metric_col])
                        diff = c_val - p_val
                        pct = (diff / p_val * 100.0) if p_val > 0 else 0.0
                        findings.append(
                            InvestigationFinding(
                                claim=(
                                    f"Comparable complete-month {metric_col} ({prev_p} vs. {curr_p}) "
                                    f"changed by {diff:,.2f} ({pct:+.2f}%), from {p_val:,.2f} to {c_val:,.2f}."
                                ),
                                evidence_task_ids=[ev.task.task_id],
                                category="trend",
                            )
                        )
                        num_evidence.append(
                            f"[{ev.task.task_id} | {prev_p} vs. {curr_p}] {metric_col}: {p_val:,.2f} -> {c_val:,.2f} ({diff:,.2f}, {pct:+.2f}%)."
                        )
                        comparisons.append(
                            f"[{ev.task.task_id}] {curr_p} ({c_val:,.2f}) vs. {prev_p} ({p_val:,.2f}) on {metric_col} ({diff:,.2f}, {pct:+.2f}%)."
                        )

                if completeness is not None:
                    traj = summarize_complete_month_trajectory(completeness)
                    if traj.get("has_data"):
                        yr = traj["year"]
                        first_p = traj["first_period"]
                        last_p = traj["last_period"]
                        first_r = traj["first_revenue"]
                        last_r = traj["last_revenue"]
                        net_chg = traj["net_revenue_change"]
                        net_pct = traj["net_revenue_pct"]
                        inc_n = traj["increasing_month_count"]
                        dec_n = traj["decreasing_month_count"]
                        pct_txt = f" ({net_pct:+.2f}%)" if net_pct is not None else ""
                        trend_word = "increased" if net_chg >= 0 else "decreased"
                        findings.append(
                            InvestigationFinding(
                                claim=(
                                    f"Across all {len(traj['complete_months'])} complete months in {yr} "
                                    f"({first_p} to {last_p}), monthly item_revenue {trend_word} overall by "
                                    f"{net_chg:+,.2f}{pct_txt} ({first_r:,.2f} to {last_r:,.2f}), with "
                                    f"{inc_n} monthly increases and {dec_n} monthly declines."
                                ),
                                evidence_task_ids=[ev.task.task_id],
                                category="trend",
                            )
                        )
                        comparisons.append(
                            f"[{ev.task.task_id} | {yr} complete months] {last_p} ({last_r:,.2f}) vs. {first_p} ({first_r:,.2f}) on item_revenue ({net_chg:+,.2f}{pct_txt})."
                        )
                continue

        if "revenue_change" in df.columns:
            label_col = "product_category" if "product_category" in df.columns else (
                "customer_state" if "customer_state" in df.columns else df.columns[0]
            )
            declining_rows = df[pd.to_numeric(df["revenue_change"], errors="coerce") < 0]
            if not declining_rows.empty:
                top_row = declining_rows.iloc[0]
                label = str(top_row[label_col])
                chg = float(top_row["revenue_change"])
                prev_v = float(top_row.get("previous_revenue", 0.0))
                curr_v = float(top_row.get("current_revenue", 0.0))
                pct_v = top_row.get("pct_change", top_row.get("revenue_pct_change"))
                pct_str = f" ({float(pct_v):+.2f}%)" if pd.notna(pct_v) else ""
                contrib = top_row.get("decline_contribution_pct")
                contrib_str = (
                    f", accounting for {float(contrib):.1f}% of negative category change"
                    if pd.notna(contrib) and float(contrib) > 0
                    else ""
                )
                claim = (
                    f"{ev.task.subquestion} ({period_label}): {label} experienced the largest revenue decline "
                    f"at {chg:,.2f}{pct_str} (from {prev_v:,.2f} to {curr_v:,.2f}){contrib_str}."
                )
                findings.append(
                    InvestigationFinding(
                        claim=claim,
                        evidence_task_ids=[ev.task.task_id],
                        category="driver",
                    )
                )
                num_evidence.append(
                    f"[{ev.task.task_id} | {period_label}] Largest decline: {label} ({chg:,.2f}{pct_str}, from {prev_v:,.2f} to {curr_v:,.2f})."
                )
                increasing_rows = df[pd.to_numeric(df["revenue_change"], errors="coerce") > 0]
                if not increasing_rows.empty:
                    inc_row = increasing_rows.sort_values(
                        by="revenue_change", ascending=False
                    ).iloc[0]
                    comparisons.append(
                        f"[{ev.task.task_id} | {period_label}] {label} declined {chg:,.2f} while "
                        f"{inc_row[label_col]} increased +{float(inc_row['revenue_change']):,.2f}."
                    )
                elif len(declining_rows) >= 2:
                    second_row = declining_rows.iloc[1]
                    comparisons.append(
                        f"[{ev.task.task_id} | {period_label}] {label} ({chg:,.2f}) vs. "
                        f"{second_row[label_col]} ({float(second_row['revenue_change']):,.2f}) on revenue_change."
                    )
                continue

        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = [c for c in df.columns if c not in num_cols]
        if num_cols:
            metric = "item_revenue" if prefer_revenue and "item_revenue" in num_cols else num_cols[0]
            series = pd.to_numeric(df[metric], errors="coerce").dropna()
            if not series.empty:
                top_idx = series.idxmax()
                top_val = float(df.loc[top_idx, metric])
                label = str(df.loc[top_idx, cat_cols[0]]) if cat_cols else f"row {top_idx}"
                claim = (
                    f"{ev.task.subquestion}: {label} recorded the highest {metric} "
                    f"at {top_val:,.2f} across {len(df)} returned rows."
                )
                findings.append(
                    InvestigationFinding(
                        claim=claim,
                        evidence_task_ids=[ev.task.task_id],
                        category="driver",
                    )
                )
                num_evidence.append(f"[{ev.task.task_id}] Peak {metric}: {top_val:,.2f} ({label}).")
                if len(series) >= 2:
                    low_idx = series.idxmin()
                    low_val = float(df.loc[low_idx, metric])
                    low_label = str(df.loc[low_idx, cat_cols[0]]) if cat_cols else f"row {low_idx}"
                    comparisons.append(
                        f"[{ev.task.task_id}] {label} ({top_val:,.2f}) vs. {low_label} ({low_val:,.2f}) on {metric}."
                    )
        else:
            findings.append(
                InvestigationFinding(
                    claim=f"{ev.task.subquestion}: returned {len(df)} rows.",
                    evidence_task_ids=[ev.task.task_id],
                    category="segment",
                )
            )

    summary_parts: list[str] = []
    if comparable_periods is not None:
        summary_parts.append(
            f"Comparable complete-period analysis ({comparable_periods[0]} vs. {comparable_periods[1]}): {comparable_periods[2]}"
        )
    if findings:
        summary_parts.extend(f.claim for f in findings[:2])
    else:
        summary_parts.append(
            f"Completed {len(successful)} of {len(evidence)} planned investigation tasks across {total_sql} validated SQL executions."
        )

    limitations = [
        "Observational query results show associations across segments and periods rather than proven causal proof.",
        *[f"{ev.task.task_id} ({ev.status}): {ev.error}" for ev in failed if ev.error],
    ]
    if completeness:
        limitations.extend(completeness.disclosure_notes)
    if extra_limitation:
        limitations.append(extra_limitation)

    return InvestigationReport(
        question=question,
        investigation_plan=investigation_plan,
        evidence=evidence,
        executive_summary=" ".join(summary_parts),
        key_findings=findings,
        supporting_numerical_evidence=num_evidence,
        segment_comparisons=comparisons,
        business_recommendations=[
            "Focus follow-up diagnostics on the categories and states showing the largest verified period-over-period declines."
        ],
        limitations_and_uncertainties=limitations,
        sql_executions_total=total_sql,
        used_fallback_synthesis=True,
        fallback_reason=extra_limitation,
    )


def verify_and_synthesize_report(
    question: str,
    investigation_plan: InvestigationPlan,
    evidence: list[TaskEvidence],
    completeness: CompletenessAssessment | None = None,
    comparable_periods: tuple[str, str, str] | None = None,
) -> InvestigationReport:
    """Synthesize evidence into a numerically and causally verified InvestigationReport."""
    successful = [
        ev for ev in evidence if ev.status == "ok" and ev.display_df is not None and not ev.display_df.empty
    ]
    total_sql = sum(ev.sql_executions_used for ev in evidence)
    if not successful:
        return _build_deterministic_report(
            question,
            investigation_plan,
            evidence,
            completeness=completeness,
            comparable_periods=comparable_periods,
        )

    valid_task_ids = {ev.task.task_id for ev in successful}
    supporting_dfs = [ev.display_df for ev in successful if ev.display_df is not None]
    has_temporal = any(
        any(
            token in str(col).lower()
            for token in ("date", "month", "year", "time", "day", "week", "quarter")
        )
        for df in supporting_dfs
        for col in df.columns
    )

    extra_context = ""
    if completeness and completeness.disclosure_notes:
        extra_context += "\n\nCOMPLETENESS ASSESSMENT:\n" + "\n".join(completeness.disclosure_notes)
    if comparable_periods:
        extra_context += (
            f"\n\nCOMPARABLE COMPLETE PERIODS: {comparable_periods[0]} vs {comparable_periods[1]} "
            f"({comparable_periods[2]})"
        )

    prompt = SYNTHESIS_PROMPT.format(
        question=question,
        evidence_context=_build_evidence_context(evidence) + extra_context,
    )
    try:
        logger.info("Starting Gemini synthesis for Deep Investigation (model=%s).", MODEL_NAME)
        raw_text = _call_gemini_text(prompt)
        payload = json.loads(_strip_json_fences(raw_text))
        if not isinstance(payload, dict):
            raise InvestigationError("Synthesis output must be a JSON object.")

        exec_summary = str(payload.get("executive_summary") or "").strip()
        if not exec_summary:
            raise InvestigationError("Synthesis output missing executive_summary.")

        raw_findings = payload.get("key_findings")
        if not isinstance(raw_findings, list) or not raw_findings:
            raise InvestigationError("Synthesis output missing key_findings.")

        findings: list[InvestigationFinding] = []
        for item in raw_findings:
            if not isinstance(item, dict):
                raise InvestigationError("Each key finding must be an object.")
            claim = str(item.get("claim") or "").strip()
            cited = [
                str(tid).strip()
                for tid in (item.get("evidence_task_ids") or [])
                if str(tid).strip() in valid_task_ids
            ]
            if not claim or not cited:
                raise InvestigationError(
                    "Each key finding must include a claim and valid evidence_task_ids."
                )
            cat = str(item.get("category") or "finding").strip()
            findings.append(
                InvestigationFinding(claim=claim, evidence_task_ids=cited, category=cat)
            )

        num_ev = [str(x).strip() for x in (payload.get("supporting_numerical_evidence") or []) if str(x).strip()]
        seg_comp = [str(x).strip() for x in (payload.get("segment_comparisons") or []) if str(x).strip()]
        recs = [str(x).strip() for x in (payload.get("business_recommendations") or []) if str(x).strip()]
        lims = [str(x).strip() for x in (payload.get("limitations_and_uncertainties") or []) if str(x).strip()]
        if completeness:
            for note in completeness.disclosure_notes:
                if note not in lims:
                    lims.append(note)

        texts_to_verify = [exec_summary] + [f.claim for f in findings] + num_ev + seg_comp
        _validate_texts_against_evidence(
            texts_to_verify,
            supporting_dfs,
            has_temporal,
            completeness=completeness,
            limitations=lims,
            question=question,
            supporting_task_ids=[ev.task.task_id for ev in successful],
        )

        logger.info("Gemini synthesis passed cross-report verification.")
        return InvestigationReport(
            question=question,
            investigation_plan=investigation_plan,
            evidence=evidence,
            executive_summary=exec_summary,
            key_findings=findings,
            supporting_numerical_evidence=num_ev,
            segment_comparisons=seg_comp,
            business_recommendations=recs,
            limitations_and_uncertainties=lims or [
                "Findings reflect observed marketplace data and correlation rather than controlled causal experiments."
            ],
            sql_executions_total=total_sql,
            used_fallback_synthesis=False,
            fallback_reason=None,
        )
    except Exception as exc:  # noqa: BLE001 - fall back deterministically if LLM synthesis fails grounding
        reason = f"{type(exc).__name__}: {exc}"
        logger.warning("Gemini synthesis fell back to deterministic report (%s).", reason)
        return _build_deterministic_report(
            question,
            investigation_plan,
            evidence,
            extra_limitation=f"Deterministic synthesis used ({reason}).",
            completeness=completeness,
            comparable_periods=comparable_periods,
        )


def _execute_validated_sql_step(
    task: InvestigationTask,
    sql_query: str,
    plan: AnalysisPlan,
) -> tuple[QueryResult | None, pd.DataFrame | None, str | None, str | None]:
    """Validate and execute a deterministic analytical SQL step via existing safeguards."""
    try:
        validated = validate_sql_for_execution(sql_query)
        qr = execute_query_with_metadata(validated.execution_sql)
        return qr, format_display_dataframe(qr.dataframe), validated.display_sql, None
    except Exception as exc:  # noqa: BLE001
        return None, None, None, str(exc)


def _run_decline_investigation(
    question: str,
    intents: set[str],
    effective_max_tasks: int,
    effective_max_sql: int,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> InvestigationReport:
    """Execute completeness-aware, period-over-period decline investigation."""
    tasks: list[InvestigationTask] = [
        InvestigationTask(
            task_id="T1",
            subquestion="Monthly revenue, order volume, and period completeness assessment",
            priority=1,
            rationale="Identify complete vs. incomplete/sparse months before comparing periods.",
            table="order_analytics",
        )
    ]
    if "category" in intents or "contribution" in intents:
        tasks.append(
            InvestigationTask(
                task_id="T2",
                subquestion="Product-category period-over-period revenue decline and contribution",
                priority=2,
                rationale="Measure actual category revenue change between comparable complete months.",
                table="category_monthly_analytics",
                depends_on=["T1"],
            )
        )
    if "state" in intents:
        tasks.append(
            InvestigationTask(
                task_id="T3",
                subquestion="Customer-state period-over-period revenue and order-volume decline",
                priority=3,
                rationale="Measure actual state-level revenue and order changes between comparable complete months.",
                table="order_analytics",
                depends_on=["T1"],
            )
        )

    tasks = tasks[:effective_max_tasks]
    inv_plan = InvestigationPlan(
        question=question,
        answerable=True,
        tasks=tasks,
        max_tasks=effective_max_tasks,
        max_sql_executions=effective_max_sql,
    )

    evidence: list[TaskEvidence] = []
    remaining_sql = effective_max_sql

    # Step T1: Monthly completeness & trend
    if progress_callback:
        progress_callback("Running T1: Assessing monthly completeness and trend", 1, len(tasks))

    t1_sql = (
        "SELECT strftime(order_purchase_timestamp, '%Y-%m') AS purchase_month, "
        "MIN(CAST(order_purchase_timestamp AS DATE)) AS min_date, "
        "MAX(CAST(order_purchase_timestamp AS DATE)) AS max_date, "
        "COUNT(DISTINCT order_id) AS order_count, "
        "SUM(item_revenue) AS item_revenue "
        "FROM order_analytics "
        "WHERE order_purchase_timestamp IS NOT NULL "
        "GROUP BY 1 ORDER BY 1 LIMIT 100"
    )
    t1_plan = AnalysisPlan(
        objective="Assess monthly revenue and period completeness",
        answerable=True,
        table="order_analytics",
        metrics=["order_count", "item_revenue"],
        dimensions=["purchase_month"],
        aggregation="mixed",
    )
    qr1, df1, disp_sql1, err1 = _execute_validated_sql_step(tasks[0], t1_sql, t1_plan)
    remaining_sql = max(0, remaining_sql - (1 if disp_sql1 or err1 else 0))

    if err1 or df1 is None:
        evidence.append(
            TaskEvidence(
                task=tasks[0],
                plan=t1_plan,
                raw_sql=t1_sql,
                validated_sql=disp_sql1,
                status="failed",
                error=err1,
                sql_executions_used=1,
            )
        )
        return verify_and_synthesize_report(question, inv_plan, evidence)

    assessment = assess_month_completeness(df1)
    comparable = select_comparable_periods(assessment, prefer_decline=("decline" in intents))
    complete_only_df = assessment.annotated_df[
        assessment.annotated_df["completeness_status"] == "complete"
    ][["purchase_month", "order_count", "item_revenue"]].reset_index(drop=True)
    viz1 = select_visualization(
        "Monthly item revenue and order count across complete months",
        t1_plan,
        complete_only_df if len(complete_only_df) >= 2 else assessment.annotated_df,
    )
    fig1 = (
        build_chart(
            viz1,
            complete_only_df if len(complete_only_df) >= 2 else assessment.annotated_df,
        )
        if viz1.should_display
        else None
    )
    evidence.append(
        TaskEvidence(
            task=tasks[0],
            plan=t1_plan,
            raw_sql=t1_sql,
            validated_sql=disp_sql1,
            query_result=qr1,
            display_df=assessment.annotated_df,
            viz_decision=viz1,
            chart_fig=fig1,
            status="ok",
            sql_executions_used=1,
        )
    )

    if comparable is None:
        return verify_and_synthesize_report(
            question, inv_plan, evidence, completeness=assessment, comparable_periods=None
        )

    prev_period, curr_period, _ = comparable

    for idx, task in enumerate(tasks[1:], start=2):
        if remaining_sql <= 0:
            evidence.append(
                TaskEvidence(
                    task=task,
                    status="skipped",
                    error="Maximum SQL execution budget reached.",
                )
            )
            continue

        if progress_callback:
            progress_callback(f"Running {task.task_id}: {task.subquestion}", idx, len(tasks))

        if task.task_id == "T2":
            t2_sql = (
                "SELECT product_category, purchase_month, SUM(item_revenue) AS item_revenue "
                "FROM category_monthly_analytics "
                f"WHERE purchase_month IN ('{prev_period}', '{curr_period}') "
                "GROUP BY product_category, purchase_month "
                "ORDER BY purchase_month ASC, item_revenue DESC LIMIT 100"
            )
            t2_plan = AnalysisPlan(
                objective="Category revenue change between comparable complete months",
                answerable=True,
                table="category_monthly_analytics",
                metrics=["revenue_change"],
                dimensions=["product_category"],
                aggregation="sum",
            )
            qr2, df2, disp_sql2, err2 = _execute_validated_sql_step(task, t2_sql, t2_plan)
            remaining_sql = max(0, remaining_sql - 1)
            if err2 or df2 is None:
                evidence.append(
                    TaskEvidence(
                        task=task,
                        plan=t2_plan,
                        raw_sql=t2_sql,
                        status="failed",
                        error=err2,
                        sql_executions_used=1,
                    )
                )
                continue
            cat_comp = compute_category_period_changes(df2, prev_period, curr_period)
            cat_table = cat_comp.comparison_df.head(15).copy()
            viz2 = select_visualization(task.subquestion, t2_plan, cat_table[["product_category", "revenue_change"]])
            fig2 = build_chart(viz2, cat_table[["product_category", "revenue_change"]]) if viz2.should_display else None
            evidence.append(
                TaskEvidence(
                    task=task,
                    plan=t2_plan,
                    raw_sql=t2_sql,
                    validated_sql=disp_sql2,
                    query_result=qr2,
                    display_df=cat_table,
                    viz_decision=viz2,
                    chart_fig=fig2,
                    status="ok",
                    sql_executions_used=1,
                )
            )

        elif task.task_id == "T3":
            t3_sql = (
                "SELECT customer_state, "
                "strftime(order_purchase_timestamp, '%Y-%m') AS purchase_month, "
                "COUNT(DISTINCT order_id) AS order_count, "
                "SUM(item_revenue) AS item_revenue "
                "FROM order_analytics "
                f"WHERE strftime(order_purchase_timestamp, '%Y-%m') IN ('{prev_period}', '{curr_period}') "
                "GROUP BY 1, 2 ORDER BY 2 ASC, 4 DESC LIMIT 100"
            )
            t3_plan = AnalysisPlan(
                objective="Customer-state revenue and order-volume change between comparable complete months",
                answerable=True,
                table="order_analytics",
                metrics=["revenue_change"],
                dimensions=["customer_state"],
                aggregation="sum",
            )
            qr3, df3, disp_sql3, err3 = _execute_validated_sql_step(task, t3_sql, t3_plan)
            remaining_sql = max(0, remaining_sql - 1)
            if err3 or df3 is None:
                evidence.append(
                    TaskEvidence(
                        task=task,
                        plan=t3_plan,
                        raw_sql=t3_sql,
                        status="failed",
                        error=err3,
                        sql_executions_used=1,
                    )
                )
                continue
            # Restore 2-letter state codes if format_display_dataframe translated them, or compute directly on qr3.dataframe
            raw_df3 = qr3.dataframe if qr3 is not None else df3
            state_comp = compute_state_period_changes(raw_df3, prev_period, curr_period)
            state_table = format_display_dataframe(state_comp.comparison_df.head(15).copy())
            viz3 = select_visualization(task.subquestion, t3_plan, state_table[["customer_state", "revenue_change"]])
            fig3 = build_chart(viz3, state_table[["customer_state", "revenue_change"]]) if viz3.should_display else None
            evidence.append(
                TaskEvidence(
                    task=task,
                    plan=t3_plan,
                    raw_sql=t3_sql,
                    validated_sql=disp_sql3,
                    query_result=qr3,
                    display_df=state_table,
                    viz_decision=viz3,
                    chart_fig=fig3,
                    status="ok",
                    sql_executions_used=1,
                )
            )

    if progress_callback:
        progress_callback("Verifying numerical evidence and synthesizing report", len(tasks), len(tasks))

    return verify_and_synthesize_report(
        question,
        inv_plan,
        evidence,
        completeness=assessment,
        comparable_periods=comparable,
    )


def run_investigation(
    question: str,
    max_tasks: int = MAX_INVESTIGATION_TASKS,
    max_sql_executions: int = MAX_SQL_EXECUTIONS,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> InvestigationReport:
    """Plan, execute safely within hard caps, and synthesize an InvestigationReport."""
    effective_max_tasks = max(1, min(int(max_tasks), MAX_INVESTIGATION_TASKS))
    effective_max_sql = max(1, min(int(max_sql_executions), MAX_SQL_EXECUTIONS))

    intents = classify_analytical_intent(question)
    if "decline" in intents:
        return _run_decline_investigation(
            question=question,
            intents=intents,
            effective_max_tasks=effective_max_tasks,
            effective_max_sql=effective_max_sql,
            progress_callback=progress_callback,
        )

    inv_plan = plan_investigation(question, max_tasks=effective_max_tasks)
    if not inv_plan.answerable:
        return InvestigationReport(
            question=question,
            investigation_plan=inv_plan,
            evidence=[],
            executive_summary=inv_plan.reason or "Question cannot be answered with available tables.",
            limitations_and_uncertainties=[
                inv_plan.reason or "Question falls outside the exposed analytics schema."
            ],
            sql_executions_total=0,
            used_fallback_synthesis=True,
        )

    evidence: list[TaskEvidence] = []
    remaining_sql = effective_max_sql
    total_tasks = min(len(inv_plan.tasks), effective_max_tasks)

    for idx, task in enumerate(inv_plan.tasks[:effective_max_tasks], start=1):
        if progress_callback is not None:
            progress_callback(f"Running {task.task_id}: {task.subquestion}", idx, total_tasks)
        ev = execute_investigation_task(
            task=task,
            prior_evidence=evidence,
            remaining_sql_budget=remaining_sql,
        )
        evidence.append(ev)
        remaining_sql = max(0, remaining_sql - ev.sql_executions_used)

    if progress_callback is not None:
        progress_callback("Verifying numerical evidence and synthesizing report", total_tasks, total_tasks)

    return verify_and_synthesize_report(question, inv_plan, evidence)
