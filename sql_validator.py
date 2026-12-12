
from dataclasses import dataclass

import sqlglot
from sqlglot import exp


MAX_RESULT_ROWS = 100


@dataclass(frozen=True)
class ValidatedQuery:
    """Validated SQL for user display and truncation-aware execution."""

    display_sql: str
    execution_sql: str
    limit_capped: bool


ALLOWED_TABLE_COLUMNS = {
    "order_analytics": {
        "order_id", "customer_id", "order_status",
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date", "delivery_delay_days",
        "customer_unique_id", "customer_state", "item_count",
        "unique_products", "unique_sellers", "item_revenue",
        "total_freight", "payment_total", "payment_record_count",
        "payment_methods", "review_count", "average_review_score",
        "delivery_outcome",
    },
    "category_analytics": {
        "product_category", "product_category_name", "item_count",
        "order_count", "unique_products", "unique_sellers",
        "item_revenue", "total_freight", "average_item_price",
        "average_freight", "revenue_share_pct",
    },
    "category_monthly_analytics": {
        "product_category", "product_category_name", "purchase_month",
        "customer_state", "order_count", "item_quantity",
        "item_revenue", "total_freight",
    },
    "order_items": {
        "order_id", "order_item_id", "product_id", "seller_id",
        "shipping_limit_date", "price", "freight_value",
    },
    "products": {
        "product_id", "product_category_name", "product_category_english",
        "product_name_length", "product_description_length",
        "product_photos_qty", "product_weight_g", "product_length_cm",
        "product_height_cm", "product_width_cm",
    },
}

ALLOWED_TABLES = set(ALLOWED_TABLE_COLUMNS)

FORBIDDEN_NODES = (
    exp.Command, exp.Copy, exp.Insert, exp.Update, exp.Delete,
    exp.Drop, exp.Alter, exp.Create, exp.Merge, exp.Pragma,
    exp.Set, exp.Transaction, exp.Into,
)


def _contains_forbidden_node(expression):
    """Return True only if a forbidden node actually exists."""
    for node_type in FORBIDDEN_NODES:
        if any(expression.find_all(node_type)):
            return True
    return False


def _validate_limit_clause(limit_node) -> int | None:
    """Validate a LIMIT clause and return its non-negative integer value."""
    if limit_node is None:
        return None

    if not isinstance(limit_node, exp.Limit):
        raise ValueError("Unsupported row limit clause.")

    limit_expr = limit_node.expression

    if not isinstance(limit_expr, exp.Literal) or limit_expr.is_string:
        raise ValueError("LIMIT must be a non-negative integer.")

    try:
        limit_value = int(limit_expr.this)
    except ValueError as error:
        raise ValueError("LIMIT must be a non-negative integer.") from error

    if limit_value < 0:
        raise ValueError("LIMIT must be a non-negative integer.")

    return limit_value


def _collect_ctes(with_clause, base_cte_columns, outer_sources=None):
    """Validate CTEs sequentially and return the accumulated CTE column map."""
    cte_columns = dict(base_cte_columns or {})
    if with_clause is None:
        return cte_columns

    for cte in with_clause.expressions:
        if not isinstance(cte.this, exp.Select):
            raise ValueError("Only SELECT-based CTEs are allowed.")

        _validate_select(cte.this, cte_columns, outer_sources=outer_sources)

        cte_name = cte.alias.lower()

        if cte_name in cte_columns:
            raise ValueError(f"Duplicate CTE name '{cte.alias}'.")

        cte_columns[cte_name] = {
            projection.alias_or_name.lower()
            for projection in cte.this.expressions
            if projection.alias_or_name
        }

        if not cte_columns[cte_name]:
            raise ValueError("CTEs must expose named output columns.")

    return cte_columns


def _validate_select(select, cte_columns=None, outer_sources=None):
    """Validate a SELECT within its own table, CTE, and outer scope."""
    cte_columns = cte_columns or {}
    outer_sources = outer_sources or {}

    if not isinstance(select, exp.Select):
        raise ValueError("Only SELECT queries are allowed.")

    if select.args.get("into") is not None:
        raise ValueError("SELECT INTO is not allowed.")

    if _contains_forbidden_node(select):
        raise ValueError("Unsupported SQL operation.")

    _validate_limit_clause(select.args.get("limit"))

    local_cte_columns = _collect_ctes(
        select.args.get("with_"),
        cte_columns,
        outer_sources=outer_sources,
    )

    # Build this SELECT's local source scopes.
    sources = {}
    from_clause = select.args.get("from_")
    from_or_join_subqueries = set()

    source_nodes = []
    if from_clause is not None and from_clause.this is not None:
        source_nodes.append(from_clause.this)

    for join in select.args.get("joins") or []:
        source_nodes.append(join.this)

    for source in source_nodes:
        if isinstance(source, exp.Table):
            name = source.name.lower()

            if source.db or source.catalog:
                raise ValueError(
                    "Database-qualified table names are not allowed."
                )

            alias = source.alias.lower() if source.alias else name

            if name in local_cte_columns:
                sources[alias] = local_cte_columns[name]
            elif name in ALLOWED_TABLE_COLUMNS:
                sources[alias] = ALLOWED_TABLE_COLUMNS[name]
            else:
                raise ValueError(
                    f"Table or CTE '{source.name}' is not allowed."
                )

        elif isinstance(source, exp.Subquery):
            from_or_join_subqueries.add(id(source))
            inner = source.this

            if not isinstance(inner, exp.Select):
                raise ValueError("Only SELECT subqueries are allowed.")

            _validate_select(inner, local_cte_columns)

            output_columns = {
                projection.alias_or_name.lower()
                for projection in inner.expressions
                if projection.alias_or_name
            }

            alias = source.alias.lower() if source.alias else ""
            if not alias:
                raise ValueError("Subqueries must have an alias.")

            sources[alias] = output_columns

        else:
            raise ValueError("Unsupported FROM/JOIN source.")

    if not sources:
        raise ValueError("The query must reference an allowed table.")

    # Reject wildcard projections.
    for projection in select.expressions:
        if isinstance(projection, exp.Star):
            raise ValueError("SELECT * is not allowed.")

        if isinstance(projection, exp.Column) and isinstance(
            projection.this, exp.Star
        ):
            raise ValueError("SELECT table.* is not allowed.")

    # Names introduced by SELECT are valid in ORDER BY.
    select_aliases = {
        projection.alias.lower()
        for projection in select.expressions
        if projection.alias
    }

    # Validate column references belonging to this SELECT only.
    for column in select.find_all(exp.Column):
        ancestor = column.parent
        inside_nested_select = False

        while ancestor is not None and ancestor is not select:
            if isinstance(ancestor, exp.Select):
                inside_nested_select = True
                break
            ancestor = ancestor.parent

        if inside_nested_select:
            continue

        name = column.name.lower()

        # Permit COUNT(*) but reject other wildcard column usage.
        if name == "*":
            if isinstance(column.parent, exp.Count):
                continue
            raise ValueError("Wildcard columns are not allowed.")

        if column.table:
            qualifier = column.table.lower()

            if qualifier in sources:
                allowed_cols = sources[qualifier]
            elif qualifier in outer_sources:
                allowed_cols = outer_sources[qualifier]
            else:
                raise ValueError(
                    f"Table qualifier '{column.table}' is not allowed."
                )

            if name not in allowed_cols:
                raise ValueError(
                    f"Column '{column.name}' is not available "
                    f"from source '{column.table}'."
                )

        else:
            if name in select_aliases:
                continue

            matching_sources = [
                alias
                for alias, columns in sources.items()
                if name in columns
            ]

            if not matching_sources and outer_sources:
                matching_sources = [
                    alias
                    for alias, columns in outer_sources.items()
                    if name in columns
                ]

            if not matching_sources:
                raise ValueError(
                    f"Column '{column.name}' is not allowed."
                )

            if len(matching_sources) > 1:
                raise ValueError(
                    f"Ambiguous column '{column.name}'. "
                    "Qualify it with a table alias."
                )

    # Validate expression subqueries (e.g., in WHERE, SELECT, HAVING).
    with_clause = select.args.get("with_")
    merged_outer_sources = dict(outer_sources)
    merged_outer_sources.update(sources)

    for nested_select in select.find_all(exp.Select):
        if nested_select is select:
            continue

        ancestor = nested_select.parent
        under_intermediate_select = False
        while ancestor is not None and ancestor is not select:
            if isinstance(ancestor, exp.Select):
                under_intermediate_select = True
                break
            ancestor = ancestor.parent

        if under_intermediate_select:
            continue

        parent = nested_select.parent
        if isinstance(parent, exp.CTE) and parent.parent is with_clause:
            continue

        if (
            isinstance(parent, exp.Subquery)
            and id(parent) in from_or_join_subqueries
        ):
            continue

        _validate_select(
            nested_select,
            local_cte_columns,
            outer_sources=merged_outer_sources,
        )


def _validate_query_ast(sql: str) -> exp.Select:
    """Parse and validate SQL into a read-only SELECT AST."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query must be a non-empty string.")

    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except Exception as error:
        raise ValueError("Invalid SQL syntax.") from error

    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Only one SQL statement is allowed.")

    query = statements[0]

    if not isinstance(
        query, (exp.Select, exp.Union, exp.Intersect, exp.Except)
    ):
        raise ValueError("Only SELECT queries are allowed.")

    if _contains_forbidden_node(query):
        raise ValueError("Unsupported SQL operation.")

    if not isinstance(query, exp.Select):
        raise ValueError("Only SELECT queries are allowed.")

    _validate_select(query)

    return query


def validate_sql_for_execution(sql: str) -> ValidatedQuery:
    """Validate SQL and return both display (<=100) and probe (<=101) SQL."""
    query = _validate_query_ast(sql)
    limit_value = _validate_limit_clause(query.args.get("limit"))

    if limit_value is None or limit_value > MAX_RESULT_ROWS:
        display_sql = query.limit(MAX_RESULT_ROWS).sql(dialect="duckdb")
        execution_sql = query.limit(MAX_RESULT_ROWS + 1).sql(
            dialect="duckdb"
        )
        return ValidatedQuery(
            display_sql=display_sql,
            execution_sql=execution_sql,
            limit_capped=True,
        )

    sql_text = query.sql(dialect="duckdb")
    return ValidatedQuery(
        display_sql=sql_text,
        execution_sql=sql_text,
        limit_capped=False,
    )


def validate_sql(sql: str) -> str:
    """Validate a single read-only SELECT using table/column allowlists."""
    return validate_sql_for_execution(sql).display_sql


if __name__ == "__main__":
    print("SQL validator loaded successfully.")
