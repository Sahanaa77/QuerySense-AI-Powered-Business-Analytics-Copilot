
import pandas as pd

from sql_generator import generate_sql
from sql_validator import validate_sql
from query_executor import execute_query


UNSEEN_QUESTIONS = [
    "What percentage of all orders were delivered?",
    "Which customer state has the highest total freight cost?",
    "What is the minimum and maximum review score?",
    "How many orders were cancelled?",
    "What are the top five customer states by total revenue?",
    "What is the average payment amount per order?",
    "How many orders have a delivery delay greater than 7 days?",
    "What percentage of orders received a review?",
    "Which order status has the highest average payment amount?",
    "How many distinct customers are present in the dataset?",
]


def run_tests():
    results = []

    print("=" * 65)
    print("QUERYSENSE - UNSEEN QUESTION EVALUATION")
    print("=" * 65)

    for index, question in enumerate(UNSEEN_QUESTIONS, start=1):
        print(f"\nTest {index}/{len(UNSEEN_QUESTIONS)}")
        print("Question:", question)

        try:
            print("Generating SQL...")
            sql = generate_sql(question)

            print("Generated SQL:")
            print(sql)

            if sql.strip().upper() == "INVALID":
                print("Status: ABSTAINED")
                status = "ABSTAINED"
                result_preview = "Unsupported question"

            else:
                validated_sql = validate_sql(sql)

                if not validated_sql:
                    print("Validation: FAILED")
                    status = "VALIDATION_FAILED"
                    result_preview = ""
                else:
                    print("Validation: PASS")

                    output = execute_query(validated_sql)

                    print("Execution: PASS")
                    print("Result:")
                    print(output.head(5))

                    status = "PASS"
                    result_preview = str(output.head(5).to_dict())

        except Exception as error:
            print("Error:", error)
            status = "ERROR"
            result_preview = str(error)

        results.append({
            "question": question,
            "generated_sql": sql if "sql" in locals() else "",
            "status": status,
            "result_preview": result_preview,
        })

    results_df = pd.DataFrame(results)

    output_path = "evaluation/unseen_question_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("UNSEEN QUESTION EVALUATION SUMMARY")
    print("=" * 65)

    print(results_df[["question", "status"]].to_string(index=False))
    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    run_tests()
