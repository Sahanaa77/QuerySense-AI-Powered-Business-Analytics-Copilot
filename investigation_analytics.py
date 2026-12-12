from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import pandas as pd


_DECLINE_RE = re.compile(
    r"\b(declin\w*|drop\w*|decreas\w*|fell|fall\w*|dip\w*|slump\w*|loss\w*|shrink\w*|slowdown|downturn|affect\w*)\b",
    re.IGNORECASE,
)
_INCREASE_RE = re.compile(
    r"\b(increas\w*|grow\w*|ris\w*|surge\w*|improv\w*|gain\w*)\b",
    re.IGNORECASE,
)
_CATEGORY_RE = re.compile(
    r"\b(categor\w*|product\w*|segment\w*)\b",
    re.IGNORECASE,
)
_STATE_RE = re.compile(
    r"\b(state\w*|region\w*|geograph\w*|location\w*)\b",
    re.IGNORECASE,
)
_CONTRIBUTION_RE = re.compile(
    r"\b(contribut\w*|driver\w*|driven|share\s+of|why)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CompletenessAssessment:
    """Completeness classification across monthly dataset observations."""

    annotated_df: pd.DataFrame
    complete_months: list[str] = field(default_factory=list)
    confirmed_incomplete_months: list[str] = field(default_factory=list)
    suspicious_sparse_months: list[str] = field(default_factory=list)
    earliest_date: str | None = None
    latest_date: str | None = None
    disclosure_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CategoryPeriodComparison:
    """Period-over-period product-category revenue comparison."""

    previous_period: str
    current_period: str
    comparison_df: pd.DataFrame
    declining_df: pd.DataFrame
    increasing_df: pd.DataFrame
    insufficient_df: pd.DataFrame
    total_previous_revenue: float
    total_current_revenue: float
    total_revenue_change: float
    total_negative_decline: float


@dataclass(frozen=True)
class StatePeriodComparison:
    """Period-over-period customer-state revenue and order-volume comparison."""

    previous_period: str
    current_period: str
    comparison_df: pd.DataFrame
    declining_by_revenue_df: pd.DataFrame
    declining_by_orders_df: pd.DataFrame
    improving_df: pd.DataFrame
    insufficient_df: pd.DataFrame


def classify_analytical_intent(question: str) -> set[str]:
    """Identify analytical intent dimensions from a natural-language question."""
    text = str(question or "")
    intents: set[str] = set()
    if _DECLINE_RE.search(text):
        intents.add("decline")
    if _INCREASE_RE.search(text):
        intents.add("increase")
    if _CATEGORY_RE.search(text):
        intents.add("category")
    if _STATE_RE.search(text):
        intents.add("state")
    if _CONTRIBUTION_RE.search(text):
        intents.add("contribution")
    if "decline" in intents and "contribution" in intents and "category" not in intents:
        # Broad "why did revenue decline" questions benefit from category + state breakdown.
        intents.update({"category", "state"})
    return intents


def assess_month_completeness(monthly_df: pd.DataFrame) -> CompletenessAssessment:
    """Classify months as complete, confirmed_incomplete, or suspicious_sparse without hardcoding."""
    if monthly_df is None or monthly_df.empty:
        return CompletenessAssessment(
            annotated_df=pd.DataFrame(
                columns=[
                    "purchase_month",
                    "min_date",
                    "max_date",
                    "order_count",
                    "item_revenue",
                    "completeness_status",
                    "completeness_reason",
                ]
            ),
            disclosure_notes=["No monthly observations were returned."],
        )

    df = monthly_df.copy()
    df["purchase_month"] = df["purchase_month"].astype(str)
    df = df[df["purchase_month"].str.match(r"^\d{4}-\d{2}$", na=False)].copy()
    if df.empty:
        return CompletenessAssessment(
            annotated_df=monthly_df.copy(),
            disclosure_notes=["No valid YYYY-MM months found in monthly observations."],
        )

    df = df.sort_values("purchase_month", kind="mergesort").reset_index(drop=True)
    df["min_dt"] = pd.to_datetime(df["min_date"], errors="coerce")
    df["max_dt"] = pd.to_datetime(df["max_date"], errors="coerce")
    df["order_count"] = pd.to_numeric(df["order_count"], errors="coerce").fillna(0).astype(int)
    df["item_revenue"] = pd.to_numeric(df["item_revenue"], errors="coerce")

    df["days_in_month"] = df["purchase_month"].map(
        lambda m: int(pd.Period(m, freq="M").days_in_month)
    )
    df["observed_span_days"] = (
        (df["max_dt"] - df["min_dt"]).dt.days.fillna(0).astype(int) + 1
    )

    full_span_orders = df.loc[
        df["observed_span_days"] >= (df["days_in_month"] * 0.75), "order_count"
    ]
    positive_orders = df.loc[df["order_count"] > 0, "order_count"]
    baseline_series = full_span_orders if len(full_span_orders) >= 3 else positive_orders
    median_orders = float(baseline_series.median()) if not baseline_series.empty else 0.0

    earliest_dt = df["min_dt"].dropna().min()
    latest_dt = df["max_dt"].dropna().max()
    earliest_date = earliest_dt.strftime("%Y-%m-%d") if pd.notna(earliest_dt) else None
    latest_date = latest_dt.strftime("%Y-%m-%d") if pd.notna(latest_dt) else None

    statuses: list[str] = []
    reasons: list[str] = []
    last_idx = len(df) - 1

    for idx, row in df.iterrows():
        days_in_m = int(row["days_in_month"])
        span_days = int(row["observed_span_days"])
        orders = int(row["order_count"])
        rev = row["item_revenue"]
        min_d = row["min_dt"]
        max_d = row["max_dt"]

        is_boundary_first = idx == 0 and pd.notna(min_d) and int(min_d.day) > 1
        is_boundary_last = idx == last_idx and pd.notna(max_d) and int(max_d.day) < days_in_m
        missing_rev = pd.isna(rev) or float(rev) <= 0.0
        tiny_span = span_days <= 3 and days_in_m >= 28

        if is_boundary_first or is_boundary_last or missing_rev or tiny_span:
            statuses.append("confirmed_incomplete")
            parts: list[str] = []
            if is_boundary_first and pd.notna(min_d):
                parts.append(f"dataset starts {min_d.strftime('%Y-%m-%d')}")
            if is_boundary_last and pd.notna(max_d):
                parts.append(f"dataset ends {max_d.strftime('%Y-%m-%d')}")
            if missing_rev:
                parts.append("no valid item revenue")
            if tiny_span:
                parts.append(f"only {span_days} active day(s)")
            reasons.append("; ".join(parts) or "partial calendar coverage")
        elif (
            (median_orders >= 50 and orders < median_orders * 0.15)
            or span_days < (days_in_m * 0.75)
        ):
            statuses.append("suspicious_sparse")
            reasons.append(
                f"only {orders:,} orders vs. {median_orders:,.0f} median complete-month volume "
                f"(span {span_days}/{days_in_m} days)"
            )
        else:
            statuses.append("complete")
            reasons.append("full calendar coverage and normal order volume")

    df["completeness_status"] = statuses
    df["completeness_reason"] = reasons

    complete_months = df.loc[df["completeness_status"] == "complete", "purchase_month"].tolist()
    confirmed = df.loc[
        df["completeness_status"] == "confirmed_incomplete", "purchase_month"
    ].tolist()
    sparse = df.loc[
        df["completeness_status"] == "suspicious_sparse", "purchase_month"
    ].tolist()

    notes: list[str] = []
    if earliest_date and latest_date:
        notes.append(f"Dataset date coverage spans {earliest_date} through {latest_date}.")
    if confirmed:
        notes.append(
            "Confirmed incomplete months excluded from period comparisons: "
            + ", ".join(confirmed)
            + "."
        )
    if sparse:
        notes.append(
            "Suspiciously sparse months excluded from period comparisons: "
            + ", ".join(sparse)
            + "."
        )

    output_cols = [
        c
        for c in monthly_df.columns
        if c not in {"completeness_status", "completeness_reason"}
    ] + ["completeness_status", "completeness_reason"]

    return CompletenessAssessment(
        annotated_df=df[output_cols].copy(),
        complete_months=complete_months,
        confirmed_incomplete_months=confirmed,
        suspicious_sparse_months=sparse,
        earliest_date=earliest_date,
        latest_date=latest_date,
        disclosure_notes=notes,
    )


def select_comparable_periods(
    assessment: CompletenessAssessment,
    prefer_decline: bool = True,
) -> tuple[str, str, str] | None:
    """Select two comparable complete months (previous, current, rationale)."""
    complete = assessment.complete_months
    if len(complete) < 2:
        return None

    df = assessment.annotated_df
    complete_df = (
        df[df["purchase_month"].isin(complete)]
        .sort_values("purchase_month", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(complete_df) < 2:
        return None

    prev_latest = str(complete_df.iloc[-2]["purchase_month"])
    curr_latest = str(complete_df.iloc[-1]["purchase_month"])
    rev_prev = float(complete_df.iloc[-2]["item_revenue"])
    rev_curr = float(complete_df.iloc[-1]["item_revenue"])

    if not prefer_decline or rev_curr < rev_prev:
        return (
            prev_latest,
            curr_latest,
            f"Latest complete month ({curr_latest}) vs. prior complete month ({prev_latest}).",
        )

    # If the latest complete month grew, find the steepest complete-month-over-month decline.
    best_pair: tuple[str, str, float] | None = None
    for idx in range(1, len(complete_df)):
        p_m = str(complete_df.iloc[idx - 1]["purchase_month"])
        c_m = str(complete_df.iloc[idx]["purchase_month"])
        diff = float(complete_df.iloc[idx]["item_revenue"]) - float(
            complete_df.iloc[idx - 1]["item_revenue"]
        )
        if diff < 0 and (best_pair is None or diff < best_pair[2]):
            best_pair = (p_m, c_m, diff)

    if best_pair is not None:
        return (
            best_pair[0],
            best_pair[1],
            f"Largest complete-month revenue decline ({best_pair[0]} to {best_pair[1]}).",
        )

    return (
        prev_latest,
        curr_latest,
        f"Latest complete month ({curr_latest}) vs. prior complete month ({prev_latest}).",
    )


def compute_category_period_changes(
    df_period_cat: pd.DataFrame,
    previous_period: str,
    current_period: str,
) -> CategoryPeriodComparison:
    """Compute period-over-period category revenue changes and decline contributions."""
    cols = [
        "product_category",
        "previous_revenue",
        "current_revenue",
        "revenue_change",
        "pct_change",
        "decline_contribution_pct",
        "direction",
    ]
    if df_period_cat is None or df_period_cat.empty:
        empty = pd.DataFrame(columns=cols)
        return CategoryPeriodComparison(
            previous_period=previous_period,
            current_period=current_period,
            comparison_df=empty,
            declining_df=empty,
            increasing_df=empty,
            insufficient_df=empty,
            total_previous_revenue=0.0,
            total_current_revenue=0.0,
            total_revenue_change=0.0,
            total_negative_decline=0.0,
        )

    work = df_period_cat.copy()
    work["purchase_month"] = work["purchase_month"].astype(str)
    work["item_revenue"] = pd.to_numeric(work["item_revenue"], errors="coerce").fillna(0.0)
    work = work[work["purchase_month"].isin([previous_period, current_period])]

    grouped = (
        work.groupby(["product_category", "purchase_month"], as_index=False)["item_revenue"]
        .sum()
    )
    pivoted = grouped.pivot(
        index="product_category", columns="purchase_month", values="item_revenue"
    ).fillna(0.0)

    for period in (previous_period, current_period):
        if period not in pivoted.columns:
            pivoted[period] = 0.0

    comp = pd.DataFrame(
        {
            "product_category": pivoted.index.astype(str),
            "previous_revenue": pivoted[previous_period].astype(float).values,
            "current_revenue": pivoted[current_period].astype(float).values,
        }
    )
    comp["revenue_change"] = comp["current_revenue"] - comp["previous_revenue"]
    comp["pct_change"] = comp.apply(
        lambda r: (r["revenue_change"] / r["previous_revenue"]) * 100.0
        if r["previous_revenue"] > 0
        else None,
        axis=1,
    )

    neg_mask = (comp["previous_revenue"] > 0) & (comp["revenue_change"] < 0)
    total_neg_decline = float(abs(comp.loc[neg_mask, "revenue_change"].sum()))

    comp["decline_contribution_pct"] = 0.0
    if total_neg_decline > 0:
        comp.loc[neg_mask, "decline_contribution_pct"] = (
            comp.loc[neg_mask, "revenue_change"].abs() / total_neg_decline
        ) * 100.0

    def _direction(row: pd.Series) -> str:
        if row["previous_revenue"] <= 0:
            return "insufficient_baseline"
        if row["revenue_change"] < 0:
            return "decline"
        if row["revenue_change"] > 0:
            return "increase"
        return "flat"

    comp["direction"] = comp.apply(_direction, axis=1)
    comp = comp.sort_values(
        by=["revenue_change", "product_category"], ascending=[True, True], kind="mergesort"
    ).reset_index(drop=True)

    declining = comp[comp["direction"] == "decline"].reset_index(drop=True)
    increasing = (
        comp[comp["direction"] == "increase"]
        .sort_values(by="revenue_change", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    insufficient = comp[comp["direction"] == "insufficient_baseline"].reset_index(drop=True)

    total_prev = float(comp["previous_revenue"].sum())
    total_curr = float(comp["current_revenue"].sum())

    return CategoryPeriodComparison(
        previous_period=previous_period,
        current_period=current_period,
        comparison_df=comp[cols],
        declining_df=declining[cols],
        increasing_df=increasing[cols],
        insufficient_df=insufficient[cols],
        total_previous_revenue=total_prev,
        total_current_revenue=total_curr,
        total_revenue_change=total_curr - total_prev,
        total_negative_decline=total_neg_decline,
    )


def compute_state_period_changes(
    df_period_state: pd.DataFrame,
    previous_period: str,
    current_period: str,
) -> StatePeriodComparison:
    """Compute period-over-period customer-state revenue and order-volume changes."""
    cols = [
        "customer_state",
        "previous_revenue",
        "current_revenue",
        "revenue_change",
        "revenue_pct_change",
        "previous_orders",
        "current_orders",
        "order_change",
        "order_pct_change",
    ]
    if df_period_state is None or df_period_state.empty:
        empty = pd.DataFrame(columns=cols)
        return StatePeriodComparison(
            previous_period=previous_period,
            current_period=current_period,
            comparison_df=empty,
            declining_by_revenue_df=empty,
            declining_by_orders_df=empty,
            improving_df=empty,
            insufficient_df=empty,
        )

    work = df_period_state.copy()
    work["purchase_month"] = work["purchase_month"].astype(str)
    work["item_revenue"] = pd.to_numeric(work["item_revenue"], errors="coerce").fillna(0.0)
    work["order_count"] = pd.to_numeric(work["order_count"], errors="coerce").fillna(0).astype(int)
    work = work[work["purchase_month"].isin([previous_period, current_period])]

    grouped = (
        work.groupby(["customer_state", "purchase_month"], as_index=False)
        .agg(item_revenue=("item_revenue", "sum"), order_count=("order_count", "sum"))
    )
    rev_piv = grouped.pivot(
        index="customer_state", columns="purchase_month", values="item_revenue"
    ).fillna(0.0)
    ord_piv = grouped.pivot(
        index="customer_state", columns="purchase_month", values="order_count"
    ).fillna(0).astype(int)

    for period in (previous_period, current_period):
        if period not in rev_piv.columns:
            rev_piv[period] = 0.0
        if period not in ord_piv.columns:
            ord_piv[period] = 0

    comp = pd.DataFrame(
        {
            "customer_state": rev_piv.index.astype(str),
            "previous_revenue": rev_piv[previous_period].astype(float).values,
            "current_revenue": rev_piv[current_period].astype(float).values,
            "previous_orders": ord_piv[previous_period].astype(int).values,
            "current_orders": ord_piv[current_period].astype(int).values,
        }
    )
    comp["revenue_change"] = comp["current_revenue"] - comp["previous_revenue"]
    comp["revenue_pct_change"] = comp.apply(
        lambda r: (r["revenue_change"] / r["previous_revenue"]) * 100.0
        if r["previous_revenue"] > 0
        else None,
        axis=1,
    )
    comp["order_change"] = comp["current_orders"] - comp["previous_orders"]
    comp["order_pct_change"] = comp.apply(
        lambda r: (r["order_change"] / r["previous_orders"]) * 100.0
        if r["previous_orders"] > 0
        else None,
        axis=1,
    )

    eligible = comp[(comp["previous_revenue"] > 0) & (comp["previous_orders"] > 0)].copy()
    insufficient = comp[(comp["previous_revenue"] <= 0) | (comp["previous_orders"] <= 0)].copy()

    declining_rev = (
        eligible[eligible["revenue_change"] < 0]
        .sort_values(by=["revenue_change", "customer_state"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )
    declining_ord = (
        eligible[eligible["order_change"] < 0]
        .sort_values(by=["order_change", "customer_state"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )
    improving = (
        eligible[eligible["revenue_change"] > 0]
        .sort_values(by=["revenue_change", "customer_state"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    comp_sorted = comp.sort_values(
        by=["revenue_change", "customer_state"], ascending=[True, True], kind="mergesort"
    ).reset_index(drop=True)

    return StatePeriodComparison(
        previous_period=previous_period,
        current_period=current_period,
        comparison_df=comp_sorted[cols],
        declining_by_revenue_df=declining_rev[cols],
        declining_by_orders_df=declining_ord[cols],
        improving_df=improving[cols],
        insufficient_df=insufficient[cols].reset_index(drop=True),
    )


def summarize_complete_month_trajectory(
    assessment: CompletenessAssessment,
    target_year: str | None = None,
) -> dict[str, Any]:
    """Summarize month-over-month trajectory strictly across complete months."""
    df = assessment.annotated_df
    if df is None or df.empty or "completeness_status" not in df.columns:
        return {"has_data": False}

    complete_df = (
        df[df["completeness_status"] == "complete"]
        .sort_values("purchase_month", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(complete_df) < 2:
        return {"has_data": False}

    if target_year is None:
        target_year = str(complete_df.iloc[-1]["purchase_month"])[:4]

    year_df = (
        complete_df[complete_df["purchase_month"].astype(str).str.startswith(target_year)]
        .sort_values("purchase_month", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(year_df) < 2:
        year_df = complete_df

    year_df = year_df.copy()
    year_df["item_revenue"] = pd.to_numeric(year_df["item_revenue"], errors="coerce").fillna(0.0)
    year_df["order_count"] = pd.to_numeric(year_df["order_count"], errors="coerce").fillna(0).astype(int)
    year_df["mom_rev_change"] = year_df["item_revenue"].diff()
    year_df["mom_rev_pct"] = (
        year_df["mom_rev_change"] / year_df["item_revenue"].shift(1)
    ) * 100.0
    year_df["mom_ord_change"] = year_df["order_count"].diff()

    declines = year_df[year_df["mom_rev_change"] < 0]
    increases = year_df[year_df["mom_rev_change"] > 0]

    first_row = year_df.iloc[0]
    last_row = year_df.iloc[-1]
    net_rev_change = float(last_row["item_revenue"] - first_row["item_revenue"])
    net_rev_pct = (
        (net_rev_change / float(first_row["item_revenue"])) * 100.0
        if float(first_row["item_revenue"]) > 0
        else None
    )

    steepest_decline = None
    if not declines.empty:
        idx_min = declines["mom_rev_change"].idxmin()
        pos = year_df.index.get_loc(idx_min)
        prev_row = year_df.iloc[pos - 1]
        curr_row = year_df.iloc[pos]
        steepest_decline = {
            "previous_period": str(prev_row["purchase_month"]),
            "current_period": str(curr_row["purchase_month"]),
            "previous_revenue": float(prev_row["item_revenue"]),
            "current_revenue": float(curr_row["item_revenue"]),
            "revenue_change": float(curr_row["mom_rev_change"]),
            "pct_change": float(curr_row["mom_rev_pct"]) if pd.notna(curr_row["mom_rev_pct"]) else None,
        }

    return {
        "has_data": True,
        "year": target_year,
        "complete_months": year_df["purchase_month"].tolist(),
        "first_period": str(first_row["purchase_month"]),
        "last_period": str(last_row["purchase_month"]),
        "first_revenue": float(first_row["item_revenue"]),
        "last_revenue": float(last_row["item_revenue"]),
        "net_revenue_change": net_rev_change,
        "net_revenue_pct": net_rev_pct,
        "increasing_month_count": int(len(increases)),
        "decreasing_month_count": int(len(declines)),
        "steepest_decline": steepest_decline,
    }
