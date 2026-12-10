
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = PROJECT_DIR / "evaluation"

EXPECTED_FILES = {
    "revenue_by_customer_state.csv": {
        "columns": {"customer_state", "total_revenue"},
    },
    "average_delivery_delay.csv": {
        "columns": {"avg_delay_days"},
    },
    "revenue_by_product_category.csv": {
        "columns": {"product_category", "total_revenue"},
    },
    "average_review_score_by_order_status.csv": {
        "columns": {"order_status", "avg_review_score"},
    },
}


def main():
    report = []

    for filename, details in EXPECTED_FILES.items():
        path = EVALUATION_DIR / filename

        if not path.exists():
            print(f"FAIL: Missing file: {filename}")
            report.append({
                "file": filename,
                "status": "FAIL",
                "rows": 0,
                "columns": "",
            })
            continue

        try:
            dataframe = pd.read_csv(path)
            actual_columns = set(dataframe.columns)
            missing_columns = details["columns"] - actual_columns

            if dataframe.empty:
                status = "FAIL: Empty file"
            elif missing_columns:
                status = f"FAIL: Missing columns {missing_columns}"
            else:
                status = "PASS"

            print(
                f"{status}: {filename} "
                f"({len(dataframe)} rows)"
            )

            report.append({
                "file": filename,
                "status": status,
                "rows": len(dataframe),
                "columns": ", ".join(dataframe.columns),
            })

        except Exception as error:
            print(f"FAIL: {filename}: {error}")
            report.append({
                "file": filename,
                "status": f"FAIL: {error}",
                "rows": 0,
                "columns": "",
            })

    report_path = EVALUATION_DIR / "evaluation_file_report.csv"
    pd.DataFrame(report).to_csv(report_path, index=False)

    print("\nReport saved to:", report_path)


if __name__ == "__main__":
    main()
