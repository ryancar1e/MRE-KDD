"""Multidimensional Cubing Functions (MCF) over DuckDB data marts.

Implements the six formal OLAP operators from the MRE-KDD+ framework
(Cuzzocrea & Bringas, IJDWM 2025):
  1. View Extraction (V)
  2. Range Aggregate (Q)
  3. Top-K (K)
  4. Drill-down (U)
  5. Roll-up (R)
  6. Pivot (P)
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

import duckdb
import pandas as pd

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Standard dimensional hierarchies across D_h, D_k, and D_w
HIERARCHIES: dict[str, list[str]] = {
    "time": ["order_year", "order_quarter", "order_month", "day_of_week"],
    "geography": ["region", "customer_city"],
    "product": ["product_category", "category", "sub_category"],
    "demographics": ["age_group", "age_band", "education_level"],
    "delay": ["delay_severity", "delay_reason"],
}


def _validate_ident(name: str) -> str:
    """Validate SQL table/column identifiers to prevent injection."""
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def _format_literal(val: Any) -> str:
    """Format a Python scalar cleanly as a SQL literal."""
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, float)):
        return str(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def _build_where_clause(
    filters: Optional[dict[str, Any]] = None,
    range_filters: Optional[dict[str, tuple[Optional[Any], Optional[Any]]]] = None,
) -> str:
    """Build a parameterized-safe WHERE clause from equality/in and range filters."""
    clauses: list[str] = []
    if filters:
        for col, val in filters.items():
            c = _validate_ident(col)
            if isinstance(val, (list, tuple, set)):
                vals = ", ".join(_format_literal(v) for v in val)
                clauses.append(f"{c} IN ({vals})")
            elif val is None:
                clauses.append(f"{c} IS NULL")
            else:
                clauses.append(f"{c} = {_format_literal(val)}")

    if range_filters:
        for col, (low, high) in range_filters.items():
            c = _validate_ident(col)
            if low is not None:
                clauses.append(f"{c} >= {_format_literal(low)}")
            if high is not None:
                clauses.append(f"{c} <= {_format_literal(high)}")

    return f"WHERE {' AND '.join(clauses)}" if clauses else ""


def register_view(
    conn: duckdb.DuckDBPyConnection,
    view_name: str,
    df: pd.DataFrame,
) -> str:
    """Materialize a Pandas DataFrame as a reusable DuckDB table/view."""
    vname = _validate_ident(view_name)
    tmp_name = f"_tmp_{vname}"
    conn.register(tmp_name, df)
    conn.execute(f"CREATE OR REPLACE TABLE {vname} AS SELECT * FROM {tmp_name}")
    conn.unregister(tmp_name)
    return vname


# ---------------------------------------------------------------------------
# 1. View Extraction (V)
# ---------------------------------------------------------------------------
def view_extraction(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    dimensions: Sequence[str],
    measures: Optional[Sequence[str]] = None,
    filters: Optional[dict[str, Any]] = None,
    range_filters: Optional[dict[str, tuple[Optional[Any], Optional[Any]]]] = None,
    distinct: bool = False,
    materialize_as: Optional[str] = None,
) -> pd.DataFrame:
    """MCF Operator V (View Extraction): slice/dice & project a multidimensional view."""
    src = _validate_ident(source)
    cols = [_validate_ident(c) for c in dimensions]
    if measures:
        cols.extend(_validate_ident(m) for m in measures)
    # Preserve order while deduplicating
    cols = list(dict.fromkeys(cols))
    select_kw = "SELECT DISTINCT" if distinct else "SELECT"
    where_sql = _build_where_clause(filters=filters, range_filters=range_filters)
    sql = f"{select_kw} {', '.join(cols)} FROM {src} {where_sql}".strip()

    if materialize_as:
        vname = _validate_ident(materialize_as)
        conn.execute(f"CREATE OR REPLACE TABLE {vname} AS {sql}")
        return conn.execute(f"SELECT * FROM {vname}").df()

    return conn.execute(sql).df()


# ---------------------------------------------------------------------------
# 2. Range Aggregate (Q)
# ---------------------------------------------------------------------------
def range_aggregate(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    dimensions: Sequence[str],
    aggregations: dict[str, str],
    filters: Optional[dict[str, Any]] = None,
    range_filters: Optional[dict[str, tuple[Optional[Any], Optional[Any]]]] = None,
    having: Optional[str] = None,
    order_by: Optional[str] = None,
    materialize_as: Optional[str] = None,
) -> pd.DataFrame:
    """MCF Operator Q (Range Aggregate): aggregate measures over bounded dimension ranges.

    Example:
        aggregations={
            "order_count": "COUNT(*)",
            "cancel_rate": "AVG(CAST(is_cancellation AS DOUBLE))",
            "total_revenue": "SUM(item_price)",
        }
    """
    src = _validate_ident(source)
    dims = [_validate_ident(d) for d in dimensions]
    agg_exprs = [f"{expr} AS {_validate_ident(alias)}" for alias, expr in aggregations.items()]

    select_parts = dims + agg_exprs
    where_sql = _build_where_clause(filters=filters, range_filters=range_filters)
    group_sql = f"GROUP BY {', '.join(dims)}" if dims else ""
    having_sql = f"HAVING {having}" if having else ""
    order_sql = f"ORDER BY {order_by}" if order_by else (f"ORDER BY {', '.join(dims)}" if dims else "")

    sql = f"SELECT {', '.join(select_parts)} FROM {src} {where_sql} {group_sql} {having_sql} {order_sql}".strip()
    if materialize_as:
        vname = _validate_ident(materialize_as)
        conn.execute(f"CREATE OR REPLACE TABLE {vname} AS {sql}")
        return conn.execute(f"SELECT * FROM {vname}").df()
    return conn.execute(sql).df()


# ---------------------------------------------------------------------------
# 3. Top-K (K)
# ---------------------------------------------------------------------------
def top_k(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    order_by: str,
    k: int = 10,
    descending: bool = True,
    dimensions: Optional[Sequence[str]] = None,
    aggregations: Optional[dict[str, str]] = None,
    filters: Optional[dict[str, Any]] = None,
    range_filters: Optional[dict[str, tuple[Optional[Any], Optional[Any]]]] = None,
) -> pd.DataFrame:
    """MCF Operator K (Top-K): retrieve top-K cells ordered by an aggregate or measure."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    src = _validate_ident(source)
    order_col = _validate_ident(order_by)
    direction = "DESC" if descending else "ASC"
    where_sql = _build_where_clause(filters=filters, range_filters=range_filters)

    if dimensions and aggregations:
        dims = [_validate_ident(d) for d in dimensions]
        agg_exprs = [f"{expr} AS {_validate_ident(alias)}" for alias, expr in aggregations.items()]
        sql = (
            f"SELECT {', '.join(dims + agg_exprs)} "
            f"FROM {src} {where_sql} "
            f"GROUP BY {', '.join(dims)} "
            f"ORDER BY {order_col} {direction} "
            f"LIMIT {int(k)}"
        )
    else:
        select_cols = ", ".join(_validate_ident(d) for d in dimensions) if dimensions else "*"
        sql = (
            f"SELECT {select_cols} FROM {src} {where_sql} "
            f"ORDER BY {order_col} {direction} LIMIT {int(k)}"
        )
    return conn.execute(sql).df()


# ---------------------------------------------------------------------------
# 4. Drill-down (U)
# ---------------------------------------------------------------------------
def drill_down(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    hierarchy: Sequence[str],
    current_level: int,
    aggregations: dict[str, str],
    steps: int = 1,
    extra_dimensions: Optional[Sequence[str]] = None,
    filters: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """MCF Operator U (Drill-down): descend `steps` levels along a dimensional hierarchy."""
    if not hierarchy:
        raise ValueError("Hierarchy must contain at least one level")
    target_level = min(len(hierarchy) - 1, current_level + max(1, steps))
    dims = [_validate_ident(c) for c in hierarchy[: target_level + 1]]
    if extra_dimensions:
        for ed in extra_dimensions:
            validated = _validate_ident(ed)
            if validated not in dims:
                dims.append(validated)
    return range_aggregate(
        conn=conn,
        source=source,
        dimensions=dims,
        aggregations=aggregations,
        filters=filters,
    )


# ---------------------------------------------------------------------------
# 5. Roll-up (R)
# ---------------------------------------------------------------------------
def roll_up(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    hierarchy: Sequence[str],
    current_level: int,
    aggregations: dict[str, str],
    steps: int = 1,
    extra_dimensions: Optional[Sequence[str]] = None,
    filters: Optional[dict[str, Any]] = None,
    include_rollup_totals: bool = False,
) -> pd.DataFrame:
    """MCF Operator R (Roll-up): ascend `steps` levels along a dimensional hierarchy.

    When `include_rollup_totals=True`, executes DuckDB `GROUP BY ROLLUP(...)` to
    include hierarchical subtotals and grand totals.
    """
    if not hierarchy:
        raise ValueError("Hierarchy must contain at least one level")
    target_level = max(0, current_level - max(1, steps))
    dims = [_validate_ident(c) for c in hierarchy[: target_level + 1]]
    if extra_dimensions:
        for ed in extra_dimensions:
            validated = _validate_ident(ed)
            if validated not in dims:
                dims.append(validated)

    if not include_rollup_totals:
        return range_aggregate(
            conn=conn,
            source=source,
            dimensions=dims,
            aggregations=aggregations,
            filters=filters,
        )

    src = _validate_ident(source)
    agg_exprs = [f"{expr} AS {_validate_ident(alias)}" for alias, expr in aggregations.items()]
    where_sql = _build_where_clause(filters=filters)
    sql = (
        f"SELECT {', '.join(dims + agg_exprs)} "
        f"FROM {src} {where_sql} "
        f"GROUP BY ROLLUP({', '.join(dims)})"
    )
    return conn.execute(sql).df()


# ---------------------------------------------------------------------------
# 6. Pivot (P)
# ---------------------------------------------------------------------------
def pivot(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    index_dim: str,
    pivot_dim: str,
    measure_expr: str = "COUNT(*)",
    filters: Optional[dict[str, Any]] = None,
    fill_value: float = 0.0,
) -> pd.DataFrame:
    """MCF Operator P (Pivot): cross-tabulate a measure across two OLAP dimensions using DuckDB PIVOT."""
    src = _validate_ident(source)
    idx = _validate_ident(index_dim)
    piv = _validate_ident(pivot_dim)
    where_sql = _build_where_clause(filters=filters)

    subquery = f"(SELECT * FROM {src} {where_sql})" if where_sql else src
    sql = f"PIVOT {subquery} ON {piv} USING {measure_expr} GROUP BY {idx} ORDER BY {idx}"
    result = conn.execute(sql).df()
    numeric_cols = [c for c in result.columns if c != idx]
    if numeric_cols:
        result[numeric_cols] = result[numeric_cols].fillna(fill_value)
    return result
