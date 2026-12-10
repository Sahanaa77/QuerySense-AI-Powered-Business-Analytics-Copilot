
from pathlib import Path
import pandas as pd
from evaluation_questions import EVALUATION_QUESTIONS

PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"


def main():
    all_passed = True

    for item in EVALUATION_QUESTIONS:
        question = item["question"]
        reference_path = EVALUATION_DIR / item["reference_file"]

        try:
            if not reference_path.exists():
                print(f"FAIL: {question} — reference file missing")
                all_passed = False
                continue

            df = pd.read_csv(reference_path)

            missing_columns = item["expected_columns"] - set(df.columns)

            checks = [
                (not missing_columns, "expected columns exist"),
                (len(df) == item["expected_row_count"], "row count matches"),
                (not df.empty, "reference is not empty"),
            ]

            for passed, description in checks:
                print(
                    f"{'PASS' if passed else 'FAIL'}: "
                    f"{question} — {description}"
                )
                if not passed:
                    all_passed = False

            if df.empty or missing_columns:
                print()
                continue

            expected = item["expected_top_result"]

            # Find the correct row instead of always checking the first row.
            if "order_status" in expected:
                matching_rows = df[
                    df["order_status"] == expected["order_status"]
                ]
            elif "customer_state" in expected:
                matching_rows = df[
                    df["customer_state"] == expected["customer_state"]
                ]
            else:
                matching_rows = df.iloc[[0]]

            if matching_rows.empty:
                print(
                    f"FAIL: {question} — expected result row not found"
                )
                all_passed = False
                print()
                continue

            actual_row = matching_rows.iloc[0]

            for column, expected_value in expected.items():
                actual_value = actual_row[column]

                if isinstance(expected_value, (int, float)):
                    passed = (
                        abs(float(actual_value) - expected_value) < 0.02
                    )
                else:
                    passed = str(actual_value) == expected_value

                print(
                    f"{'PASS' if passed else 'FAIL'}: "
                    f"{question} — {column}"
                )

                if not passed:
                    print(
                        f"  Expected: {expected_value}; "
                        f"actual: {actual_value}"
                    )
                    all_passed = False

            print()

        except Exception as error:
            print(f"FAIL: {question} — {error}")
            all_passed = False

    print(
        "\nFINAL RESULT:",
        "ALL EVALUATION QUESTIONS PASSED"
        if all_passed
        else "SOME CHECKS FAILED",
    )


if __name__ == "__main__":
    main()
