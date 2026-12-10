
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd


DATABASE_PATH = Path(__file__).resolve().parent / "querysense.duckdb"
MAX_RESULT_ROWS = 100


@dataclass(frozen=True)
class QueryResult:
    """Query result DataFrame paired with row-truncation metadata."""

    dataframe: pd.DataFrame
    truncated: bool


def _deduplicate_columns(columns: list[str]) -> list[str]:
    """Make duplicate SQL column names unique (matching DuckDB fetchdf style)."""
    seen: set[str] = set()
    unique_columns: list[str] = []

    for column in columns:
        candidate = column
        suffix = 1
        while candidate in seen:
            candidate = f"{column}_{suffix}"
            suffix += 1
        seen.add(candidate)
        unique_columns.append(candidate)

    return unique_columns


def execute_query_with_metadata(sql: str) -> QueryResult:
    """Execute validated SQL in read-only mode and report truncation."""
    connection = duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    )

    try:
        connection.execute("SET threads = 2")
        cursor = connection.execute(sql)
        raw_columns = [
            description[0]
            for description in (cursor.description or ())
        ]
        columns = _deduplicate_columns(raw_columns)
        rows = cursor.fetchmany(MAX_RESULT_ROWS + 1)
        truncated = len(rows) > MAX_RESULT_ROWS
        if truncated:
            rows = rows[:MAX_RESULT_ROWS]
        dataframe = pd.DataFrame(rows, columns=columns)
        return QueryResult(dataframe=dataframe, truncated=truncated)
    finally:
        connection.close()


def execute_query(sql: str) -> pd.DataFrame:
    """Execute validated SQL against DuckDB in read-only mode."""
    return execute_query_with_metadata(sql).dataframe
