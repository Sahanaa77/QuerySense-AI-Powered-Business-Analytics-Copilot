
import argparse
import re
import time
from pathlib import Path

import pandas as pd

from evaluation_questions import EVALUATION_QUESTIONS
from query_executor import execute_query
from sql_generator import generate_sql
from sql_validator import validate_sql
from run_evaluation import (
    compare_results,
    check_expected_top_result,
)

PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"
RESULTS_FILE = EVALUATION_DIR / "nl_to_sql_results.csv"

UNSUPPORTED_QUESTIONS = set()


def clean_sql(output):
    output = output.strip()
    output = re.sub(
        r"^```(?:sql)?\s*",
        "",
        output,
        flags=re.IGNORECASE,
    )
    output = re.sub(r"\s*```$", "", output)
    return output.strip()


def evaluate_question(test_case):
    question = test_case["question"]
    expected_abstention = question in UNSUPPORTED_QUESTIONS

    record = {
        "question": question,
        "generated_sql": "",
        "generation_passed": False,
        "validation_passed": False,
        "execution_passed": False,
        "accuracy_passed": False,
        "top_result_passed": False,
        "latency_seconds": 0.0,
        "status": "FAIL",
        "error": "",
    }

    start = time.monotonic()

    try:
        generated = clean_sql(generate_sql(question))

        record["latency_seconds"] = round(
            time.monotonic() - start, 2
        )
        record["generated_sql"] = generated

        if not generated:
            raise ValueError("Gemini returned empty SQL.")

        record["generation_passed"] = True

        if generated.strip().upper().rstrip(";") == "INVALID":
            if expected_abstention:
                record["validation_passed"] = True
                record["execution_passed"] = True
                record["accuracy_passed"] = True
                record["top_result_passed"] = True
                record["status"] = "PASS"
                record["error"] = (
                    "Correctly abstained: unsupported schema"
                )
            else:
                record["error"] = (
                    "Gemini returned INVALID for a supported question."
                )

            return record

        if expected_abstention:
            record["error"] = (
                "Expected INVALID because product categories require "
                "tables not included in the generator schema."
            )
            return record

        safe_sql = validate_sql(generated)
        record["validation_passed"] = True

        actual = execute_query(safe_sql)
        record["execution_passed"] = True

        reference_path = (
            EVALUATION_DIR / test_case["reference_file"]
        )

        if not reference_path.exists():
            raise FileNotFoundError(
                f"Missing reference file: {reference_path.name}"
            )

        expected = pd.read_csv(reference_path)

        actual_for_checks = actual.copy()

        # Map generated aliases to benchmark column names.
        column_aliases = {
            "order_count": "total_orders",
            "total_item_revenue": "total_revenue",
            "average_delivery_delay": "avg_delay_days",
            "delivered_orders_count": "delivered_orders",
            "total_payment_amount": "total_payment",
            "average_item_count": "avg_items",
            "avg_item_count": "avg_items",
            "average_freight_cost": "avg_freight",
            "average_review_score": "avg_review_score",
            "unique_customers_count": "unique_customers",
            "avg_delivery_delay": "avg_delay_days",
            "item_count": "total_items",
            "items_sold": "total_items",
            "total_items_sold": "total_items",
            "item_revenue": "total_revenue",
            "revenue_contribution": "revenue_share_pct",
            "revenue_percentage": "revenue_share_pct",
        }

        actual_for_checks = actual_for_checks.rename(
            columns=column_aliases
        )

        # Align columns and sort by categorical keys only.
        actual_sorted = actual_for_checks.copy()
        expected_sorted = expected.copy()

        if set(actual_sorted.columns) == set(expected_sorted.columns):
            actual_sorted = actual_sorted[expected_sorted.columns]

            sort_columns = [
                col
                for col in expected_sorted.columns
                if not pd.api.types.is_numeric_dtype(
                    expected_sorted[col]
                )
            ]

            if sort_columns:
                actual_sorted = actual_sorted.sort_values(
                    by=sort_columns,
                    kind="mergesort",
                    na_position="last",
                ).reset_index(drop=True)

                expected_sorted = expected_sorted.sort_values(
                    by=sort_columns,
                    kind="mergesort",
                    na_position="last",
                ).reset_index(drop=True)

        accuracy, accuracy_message = compare_results(
            actual_sorted,
            expected_sorted,
            test_case["expected_columns"],
        )

        record["accuracy_passed"] = accuracy

        top_passed, top_message = check_expected_top_result(
            actual_for_checks,
            test_case.get("expected_top_result", {}),
        )

        record["top_result_passed"] = top_passed

        checks = [
            record["generation_passed"],
            record["validation_passed"],
            record["execution_passed"],
            record["accuracy_passed"],
            record["top_result_passed"],
        ]

        if all(checks):
            record["status"] = "PASS"
        else:
            record["error"] = (
                f"Accuracy: {accuracy_message}; "
                f"Top result: {top_message}"
            )

    except Exception as error:
        record["latency_seconds"] = round(
            time.monotonic() - start, 2
        )
        record["error"] = (
            f"{type(error).__name__}: {error}"
        )

    return record


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate QuerySense Gemini-generated SQL."
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every evaluation question.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of questions to run (default: 5).",
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1.")

    tests = (
        EVALUATION_QUESTIONS
        if args.all
        else EVALUATION_QUESTIONS[:args.limit]
    )

    results = []

    print("=" * 65)
    print("QUERYSENSE - END-TO-END NL-to-SQL EVALUATION")
    print(f"Questions selected: {len(tests)}")
    print("Gemini API calls will be made.")
    print("=" * 65)

    for index, test_case in enumerate(tests, start=1):
        print(f"\nTest {index}/{len(tests)}")
        print(f"Question: {test_case['question']}")
        print("Generating SQL...")

        record = evaluate_question(test_case)
        results.append(record)

        print(
            f"Generation: "
            f"{'PASS' if record['generation_passed'] else 'FAIL'}"
        )

        print(
            f"Validation: "
            f"{'PASS' if record['validation_passed'] else 'FAIL'}"
        )

        print(
            f"Execution: "
            f"{'PASS' if record['execution_passed'] else 'FAIL'}"
        )

        print(
            f"Result accuracy: "
            f"{'PASS' if record['accuracy_passed'] else 'FAIL'}"
        )

        print(f"Latency: {record['latency_seconds']} seconds")
        print(f"Status: {record['status']}")

        if record["error"]:
            print(f"Details: {record['error']}")

        if record["generated_sql"]:
            print("Generated SQL:")
            print(record["generated_sql"])

        if (
            "SQL generation failed" in record["error"]
            or "429" in record["error"]
            or "quota" in record["error"].lower()
        ):
            print(
                "\nStopping early because Gemini may be unavailable."
            )
            break

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(results)
    summary.to_csv(RESULTS_FILE, index=False)

    passed = (summary["status"] == "PASS").sum()
    attempted = len(summary)

    print("\n" + "=" * 65)
    print("NL-to-SQL EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Passed: {passed}/{attempted}")

    print(
        f"Pass rate: {passed / attempted * 100:.1f}%"
        if attempted
        else "Pass rate: N/A"
    )

    print("\nIndividual results:")

    print(
        summary[
            [
                "question",
                "generation_passed",
                "validation_passed",
                "execution_passed",
                "accuracy_passed",
                "status",
            ]
        ].to_string(index=False)
    )

    print(f"\nDetailed report saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
