"""Multidimensional Cubing Function Extensions (MCFE) for MRE-KDD+.

Implements multi-mart JOIN variants (Transform-then-Join vs. Join-then-Transform),
view partitioning (DS(Q) vs ¬DS(Q)), and view-pattern intersection (O_f ∩ O_g).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import duckdb
import pandas as pd

from mre_kdd.olap.mcf import _build_where_clause, _validate_ident, register_view


@dataclass
class JoinResult:
    """Result container for MCFE multi-mart join strategies."""

    dataframe: pd.DataFrame
    strategy: str
    left_input_rows: int
    right_input_rows: int
    output_rows: int
    sql: str


@dataclass
class PartitionResult:
    """Complementary views DS(Q) and ¬DS(Q) produced by OLAP view partitioning."""

    positive: pd.DataFrame
    negative: pd.DataFrame
    predicate_label: str
    positive_count: int
    negative_count: int
    positive_ratio: float


def transform_then_join(
    conn: duckdb.DuckDBPyConnection,
    left_source: str,
    right_source: str,
    join_keys: Sequence[str],
    left_filters: Optional[dict[str, Any]] = None,
    right_filters: Optional[dict[str, Any]] = None,
    left_select: Optional[Sequence[str]] = None,
    right_select: Optional[Sequence[str]] = None,
    left_aggregations: Optional[dict[str, str]] = None,
    right_aggregations: Optional[dict[str, str]] = None,
    join_type: str = "INNER",
    materialize_as: Optional[str] = None,
) -> JoinResult:
    """MCFE Variant 1: Transform-then-Join.

    Applies OLAP transformations (slicing/filtering and optional roll-up/aggregation)
    independently to each data mart BEFORE joining on `join_keys`, minimizing
    intermediate join cardinality.
    """
    l_src = _validate_ident(left_source)
    r_src = _validate_ident(right_source)
    keys = [_validate_ident(k) for k in join_keys]
    jtype = join_type.upper()
    if jtype not in {"INNER", "LEFT", "RIGHT", "FULL"}:
        raise ValueError(f"Unsupported join_type: {join_type}")

    def _build_branch_cte(
        src: str,
        filters: Optional[dict[str, Any]],
        select_cols: Optional[Sequence[str]],
        aggs: Optional[dict[str, str]],
    ) -> str:
        where_sql = _build_where_clause(filters=filters)
        if aggs:
            dims = list(dict.fromkeys(keys + ([_validate_ident(c) for c in select_cols] if select_cols else [])))
            agg_exprs = [f"{expr} AS {_validate_ident(alias)}" for alias, expr in aggs.items()]
            return f"SELECT {', '.join(dims + agg_exprs)} FROM {src} {where_sql} GROUP BY {', '.join(dims)}"
        if select_cols:
            cols = list(dict.fromkeys(keys + [_validate_ident(c) for c in select_cols]))
            return f"SELECT {', '.join(cols)} FROM {src} {where_sql}"
        return f"SELECT * FROM {src} {where_sql}"

    left_cte = _build_branch_cte(l_src, left_filters, left_select, left_aggregations)
    right_cte = _build_branch_cte(r_src, right_filters, right_select, right_aggregations)

    left_input_rows = int(conn.execute(f"SELECT COUNT(*) FROM ({left_cte})").fetchone()[0])
    right_input_rows = int(conn.execute(f"SELECT COUNT(*) FROM ({right_cte})").fetchone()[0])

    # Avoid duplicate non-key column collisions by prefixing overlapping right columns
    left_cols = [c[0] for c in conn.execute(f"DESCRIBE SELECT * FROM ({left_cte})").fetchall()]
    right_cols = [c[0] for c in conn.execute(f"DESCRIBE SELECT * FROM ({right_cte})").fetchall()]

    proj_parts = [f"l.{_validate_ident(c)}" for c in left_cols]
    for rc in right_cols:
        if rc in keys:
            continue
        if rc in left_cols:
            proj_parts.append(f"r.{_validate_ident(rc)} AS r_{_validate_ident(rc)}")
        else:
            proj_parts.append(f"r.{_validate_ident(rc)}")

    on_clause = " AND ".join(f"l.{k} = r.{k}" for k in keys)
    sql = (
        f"WITH left_t AS ({left_cte}), right_t AS ({right_cte}) "
        f"SELECT {', '.join(proj_parts)} "
        f"FROM left_t l {jtype} JOIN right_t r ON {on_clause}"
    )

    df = conn.execute(sql).df()
    if materialize_as:
        register_view(conn, materialize_as, df)

    return JoinResult(
        dataframe=df,
        strategy="transform_then_join",
        left_input_rows=left_input_rows,
        right_input_rows=right_input_rows,
        output_rows=len(df),
        sql=sql,
    )


def join_then_transform(
    conn: duckdb.DuckDBPyConnection,
    left_source: str,
    right_source: str,
    join_keys: Sequence[str],
    post_filters: Optional[dict[str, Any]] = None,
    dimensions: Optional[Sequence[str]] = None,
    aggregations: Optional[dict[str, str]] = None,
    join_type: str = "INNER",
    materialize_as: Optional[str] = None,
) -> JoinResult:
    """MCFE Variant 2: Join-then-Transform.

    Joins the raw/base data marts FIRST on `join_keys` and applies OLAP filtering
    and aggregation transformations AFTER the join.
    """
    l_src = _validate_ident(left_source)
    r_src = _validate_ident(right_source)
    keys = [_validate_ident(k) for k in join_keys]
    jtype = join_type.upper()
    if jtype not in {"INNER", "LEFT", "RIGHT", "FULL"}:
        raise ValueError(f"Unsupported join_type: {join_type}")

    left_input_rows = int(conn.execute(f"SELECT COUNT(*) FROM {l_src}").fetchone()[0])
    right_input_rows = int(conn.execute(f"SELECT COUNT(*) FROM {r_src}").fetchone()[0])

    left_cols = [c[0] for c in conn.execute(f"DESCRIBE {l_src}").fetchall()]
    right_cols = [c[0] for c in conn.execute(f"DESCRIBE {r_src}").fetchall()]

    joined_proj = [f"l.{_validate_ident(c)}" for c in left_cols]
    for rc in right_cols:
        if rc in keys:
            continue
        if rc in left_cols:
            joined_proj.append(f"r.{_validate_ident(rc)} AS r_{_validate_ident(rc)}")
        else:
            joined_proj.append(f"r.{_validate_ident(rc)}")

    on_clause = " AND ".join(f"l.{k} = r.{k}" for k in keys)
    joined_cte = f"SELECT {', '.join(joined_proj)} FROM {l_src} l {jtype} JOIN {r_src} r ON {on_clause}"
    where_sql = _build_where_clause(filters=post_filters)

    if aggregations:
        dims = [_validate_ident(d) for d in (dimensions or keys)]
        agg_exprs = [f"{expr} AS {_validate_ident(alias)}" for alias, expr in aggregations.items()]
        sql = (
            f"WITH joined AS ({joined_cte}) "
            f"SELECT {', '.join(dims + agg_exprs)} FROM joined {where_sql} "
            f"GROUP BY {', '.join(dims)}"
        )
    elif dimensions:
        dims = [_validate_ident(d) for d in dimensions]
        sql = f"WITH joined AS ({joined_cte}) SELECT {', '.join(dims)} FROM joined {where_sql}"
    else:
        sql = f"WITH joined AS ({joined_cte}) SELECT * FROM joined {where_sql}"

    df = conn.execute(sql).df()
    if materialize_as:
        register_view(conn, materialize_as, df)

    return JoinResult(
        dataframe=df,
        strategy="join_then_transform",
        left_input_rows=left_input_rows,
        right_input_rows=right_input_rows,
        output_rows=len(df),
        sql=sql,
    )


def partition_view(
    view_df: pd.DataFrame,
    predicate: Callable[[pd.DataFrame], pd.Series],
    predicate_label: str,
) -> PartitionResult:
    """Partition an OLAP multidimensional view into complementary views DS(Q) and ¬DS(Q)."""
    mask = predicate(view_df).astype(bool)
    pos = view_df.loc[mask].reset_index(drop=True)
    neg = view_df.loc[~mask].reset_index(drop=True)
    total = len(view_df)
    ratio = (len(pos) / total) if total > 0 else 0.0
    return PartitionResult(
        positive=pos,
        negative=neg,
        predicate_label=predicate_label,
        positive_count=len(pos),
        negative_count=len(neg),
        positive_ratio=round(ratio, 4),
    )


def intersect_view_with_rules(
    view_df: pd.DataFrame,
    rules_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute O_f ∩ O_g: intersect multidimensional view O_f with mined rule patterns O_g.

    Each rule in O_g defines a conjunction of `attr=value` predicates (antecedents ∪ consequents).
    Records in O_f satisfying at least one discovered rule form the intersected view slice,
    and each rule in O_g is enriched with its exact matched record count and revenue impact in O_f.
    Rules with zero coverage in O_f are pruned out of the intersection.

    Returns:
        (intersected_records_df, intersected_rules_df)
    """
    if view_df.empty or rules_df.empty:
        return view_df.iloc[0:0].copy(), rules_df.iloc[0:0].copy()

    overall_mask = pd.Series(False, index=view_df.index)
    matched_counts: list[int] = []
    matched_revenue: list[float] = []
    has_price = "item_price" in view_df.columns

    for _, rule in rules_df.iterrows():
        items = list(rule["antecedents"]) + list(rule["consequents"])
        rule_mask = pd.Series(True, index=view_df.index)
        for token in items:
            if "=" not in token:
                continue
            col, val = token.split("=", 1)
            if col in view_df.columns:
                rule_mask &= view_df[col].astype(str) == val
            else:
                rule_mask &= False
        cnt = int(rule_mask.sum())
        matched_counts.append(cnt)
        if has_price and cnt > 0:
            matched_revenue.append(round(float(view_df.loc[rule_mask, "item_price"].sum()), 2))
        else:
            matched_revenue.append(0.0)
        if cnt > 0:
            overall_mask |= rule_mask

    enriched_rules = rules_df.copy()
    enriched_rules["matched_records"] = matched_counts
    enriched_rules["revenue_at_risk"] = matched_revenue
    enriched_rules = enriched_rules.loc[enriched_rules["matched_records"] > 0].reset_index(drop=True)
    intersected_records = view_df.loc[overall_mask].reset_index(drop=True)
    return intersected_records, enriched_rules
