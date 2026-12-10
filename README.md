# QuerySense – AI-Powered Business Analytics Copilot

<div align="center">

![QuerySense Banner](images/querysense-banner.png)

</div>

QuerySense is a generative AI-powered business analytics copilot that converts natural-language questions into SQL queries and presents data-driven results, interactive visualizations, and evidence-grounded business insights.

Built using Python and the Brazilian Olist E-Commerce dataset, QuerySense makes business analytics more accessible to users without SQL expertise.

## Project Highlights

- **~99K orders:** Brazilian Olist e-commerce dataset.
- **Natural Language to SQL:** Convert business questions into SQL.
- **AI Planning:** Plan analytical queries before generation.
- **SQL Safety:** Validate generated SQL using SQLGlot.
- **DuckDB:** Execute analytical queries efficiently.
- **Interactive Charts:** Generate visualizations using Plotly.
- **Business Insights:** Present findings grounded in query results.
- **Evaluation:** 18/18 local reference questions passing.

## Key Features

- **Natural Language to SQL:** Ask business questions in plain English.
- **AI Analysis Planning:** Plans the analysis before generating SQL.
- **SQL Validation:** Uses SQLGlot to validate generated SQL before execution.
- **Analytical Query Execution:** Executes validated queries using DuckDB.
- **Interactive Visualizations:** Automatically selects suitable charts using Plotly.
- **AI Business Insights:** Generates summaries, findings, patterns, implications, and recommendations grounded in query results.
- **Business Analytics Dashboard:** Displays order metrics, revenue trends, delivery outcomes, and customer review information.
- **Evaluation Framework:** Includes reference questions and automated evaluation of natural-language-to-SQL performance.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas |
| Analytical Database | DuckDB |
| Generative AI | Google Gemini |
| SQL Validation | SQLGlot |
| Web Application | Streamlit |
| Data Visualization | Plotly |

## Architecture

1. **User Input:** The user submits a business question in natural language.
2. **Analysis Planner:** Determines whether the question can be answered using the available analytical data.
3. **SQL Generator:** Uses Gemini to generate an SQL query based on the question and analysis plan.
4. **SQL Validator:** Validates the generated query before execution.
5. **Query Executor:** Executes the validated query against the DuckDB analytical database.
6. **Visualization Agent:** Selects an appropriate visualization for the returned results.
7. **Analytics Agent:** Generates evidence-grounded business insights from the query results.
8. **Result Presentation:** Displays SQL, tabular results, charts, and business insights through Streamlit.

## Dataset

QuerySense uses the Brazilian E-Commerce Public Dataset by Olist.

- Approximately 99,000 orders.
- Customer, order, payment, review, product, and seller information.
- Delivery timestamps and delivery performance information.
- Product category information and English category translations.

The raw dataset is not included in this repository. Download it separately and place the required CSV files in `data/raw/`.

Required files:

- `olist_orders_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `product_category_name_translation.csv`

## Project Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sahanaa77/QuerySense-AI-Powered-Business-Analytics-Copilot.git
cd QuerySense-AI-Powered-Business-Analytics-Copilot
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Create the following directory structure and place the eight required Olist CSV files inside `data/raw/`.

```text
data/
└── raw/
    ├── olist_orders_dataset.csv
    ├── olist_customers_dataset.csv
    ├── olist_order_items_dataset.csv
    ├── olist_order_payments_dataset.csv
    ├── olist_order_reviews_dataset.csv
    ├── olist_products_dataset.csv
    ├── olist_sellers_dataset.csv
    └── product_category_name_translation.csv
```

### 5. Prepare the data

```powershell
python prepare_data.py
```

### 6. Build analytical datasets

```powershell
python build_analytics.py
```

### 7. Create the DuckDB database

```powershell
python setup_database.py
```

### 8. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep your API key private. Never commit the `.env` file.

### 9. Launch QuerySense

```powershell
python -m streamlit run app.py
```

## Evaluation

QuerySense includes a local evaluation framework with 18 reference questions for checking analytical query correctness.

The latest recorded local benchmark result is **18/18 passing**.

The project also includes automated unit tests for the planner, SQL validator, query executor, analytics agent, visualization agent, and result presenter.

Run the reference evaluation:

```powershell
python run_evaluation.py
```

Run the unit tests:

```powershell
python -m unittest test_analytics_agent test_visualization_agent test_planner_agent test_result_presenter test_sql_validator test_query_executor -v
```

## Project Structure

```text
QuerySense/
├── app.py
├── analytics_agent.py
├── planner_agent.py
├── sql_generator.py
├── sql_validator.py
├── query_executor.py
├── visualization_agent.py
├── result_presenter.py
├── prepare_data.py
├── build_analytics.py
├── setup_database.py
├── evaluation_questions.py
├── evaluation_ground_truth.py
├── run_evaluation.py
├── requirements.txt
├── .gitignore
└── data/
    ├── raw/                 # Local dataset files
    └── processed/           # Generated analytical datasets
```

## Objective

The objective of QuerySense is to simplify business analytics by combining generative AI, natural-language-to-SQL, analytical data processing, query validation, and automated insight generation in one application.

---

**Developed as an AI/ML and data analytics portfolio project.**
