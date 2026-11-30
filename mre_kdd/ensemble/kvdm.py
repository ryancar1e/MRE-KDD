"""Knowledge Visualization Data Mart (KVDM, cube L) backed by DuckDB.

Stores ensembled association rules from heterogeneous KDT branches as a
multidimensional OLAP cube with dimensions:
  - branch, partition, mining_path, algorithm
  - primary_antecedent_attr, primary_consequent_attr, antecedent_attrs, consequent_attrs
and measures:
  - support, confidence, lift, leverage, conviction, matched_records, revenue_at_risk, interest_score
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import duckdb
import pandas as pd

from mre_kdd.olap.mcf import _build_where_clause, _validate_ident


class KnowledgeVisualizationDataMart:
    """Queryable DuckDB cube (L) for slicing, dicing, rolling up, and ranking discovered rules."""

    TABLE_NAME = "KVDM_L"

    def __init__(self, conn: Optional[duckdb.DuckDBPyConnection] = None) -> None:
        self._owns_conn = conn is None
        self.conn = conn if conn is not None else duckdb.connect(":memory:")
        self._df = pd.DataFrame()

    def load(self, ensembled_df: pd.DataFrame) -> None:
        """Materialize the ensembled rule set into DuckDB table KVDM_L."""
        self._df = ensembled_df.copy()
        # Store serializable string versions of tuple columns for DuckDB SQL querying
        sql_df = self._df.drop(columns=[c for c in ("antecedents", "consequents") if c in self._df.columns])
        self.conn.register("_tmp_kvdm", sql_df)
        self.conn.execute(f"CREATE OR REPLACE TABLE {self.TABLE_NAME} AS SELECT * FROM _tmp_kvdm")
        self.conn.unregister("_tmp_kvdm")

    @property
    def rules_df(self) -> pd.DataFrame:
        """Return full KVDM rule DataFrame."""
        return self._df.copy()

    def row_count(self) -> int:
        if self._df.empty:
            return 0
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {self.TABLE_NAME}").fetchone()[0])

    def slice_dice(
        self,
        branch: Optional[str] = None,
        partition: Optional[str] = None,
        primary_antecedent_attr: Optional[str] = None,
        primary_consequent_attr: Optional[str] = None,
        min_support: Optional[float] = None,
        min_confidence: Optional[float] = None,
        min_lift: Optional[float] = None,
        order_by: str = "interest_score",
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Execute OLAP slice & dice over the KVDM cube L."""
        if self._df.empty:
            return self._df.copy()

        filters: dict[str, Any] = {}
        if branch and branch != "All":
            filters["branch"] = branch
        if partition and partition != "All":
            filters["partition"] = partition
        if primary_antecedent_attr and primary_antecedent_attr != "All":
            filters["primary_antecedent_attr"] = primary_antecedent_attr
        if primary_consequent_attr and primary_consequent_attr != "All":
            filters["primary_consequent_attr"] = primary_consequent_attr

        range_filters: dict[str, tuple[Optional[Any], Optional[Any]]] = {}
        if min_support is not None:
            range_filters["support"] = (float(min_support), None)
        if min_confidence is not None:
            range_filters["confidence"] = (float(min_confidence), None)
        if min_lift is not None:
            range_filters["lift"] = (float(min_lift), None)

        where_sql = _build_where_clause(filters=filters, range_filters=range_filters)
        order_col = _validate_ident(order_by)
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
        sql = f"SELECT * FROM {self.TABLE_NAME} {where_sql} ORDER BY {order_col} DESC {limit_sql}".strip()
        return self.conn.execute(sql).df()

    def rollup_by(self, dimensions: Sequence[str]) -> pd.DataFrame:
        """Roll-up KVDM measures across specified rule dimensions."""
        if self._df.empty:
            return pd.DataFrame()
        dims = [_validate_ident(d) for d in dimensions]
        sql = (
            f"SELECT {', '.join(dims)}, "
            f"COUNT(*) AS rule_count, "
            f"ROUND(AVG(support), 4) AS avg_support, "
            f"ROUND(AVG(confidence), 4) AS avg_confidence, "
            f"ROUND(AVG(lift), 4) AS avg_lift, "
            f"ROUND(MAX(lift), 4) AS max_lift, "
            f"ROUND(AVG(interest_score), 4) AS avg_interest "
            f"FROM {self.TABLE_NAME} "
            f"GROUP BY {', '.join(dims)} "
            f"ORDER BY avg_lift DESC, rule_count DESC"
        )
        return self.conn.execute(sql).df()

    def branch_summary(self) -> pd.DataFrame:
        """Return branch- and partition-level aggregated KVDM metrics."""
        return self.rollup_by(["branch", "partition", "mining_path"])

    def top_rules(self, k: int = 10, metric: str = "lift", branch: Optional[str] = None) -> pd.DataFrame:
        """Retrieve top-K rules ranked by support, confidence, lift, or interest_score."""
        return self.slice_dice(branch=branch, order_by=metric, limit=k)

    def extract_business_insights(self, top_per_partition: int = 2) -> list[dict[str, Any]]:
        """Translate top KVDM rules across each branch/partition into actionable CSP insights."""
        if self._df.empty:
            return []
        insights: list[dict[str, Any]] = []
        grouped = self._df.sort_values(
            by=["interest_score", "lift", "confidence"], ascending=False
        ).groupby(["branch", "partition"], sort=False)

        for (branch, partition), group in grouped:
            for _, row in group.head(top_per_partition).iterrows():
                ant = row["antecedent_str"]
                con = row["consequent_str"]
                sup = float(row["support"])
                conf = float(row["confidence"])
                lift = float(row["lift"])
                matched = int(row.get("matched_records", 0))
                rev = float(row.get("revenue_at_risk", 0.0))

                if branch == "Upper Branch":
                    action = (
                        "Prioritize weekend delay mitigation, proactive tracking alerts, "
                        "and expedited escalation queues for affected high-value categories."
                        if "Weekend" in str(partition)
                        else "Tighten product description accuracy, pricing validation, and weekday cancellation save-offers."
                    )
                else:
                    action = (
                        "Assign dedicated VIP retention specialists and proactive SLA credits for high-spend 40+ customers."
                        if ("Age > 40" in str(partition) or "Age>40" in str(partition))
                        else "Deploy mobile-first self-service resolution, instant price-match chat, and tailored onboarding for <=40 segments."
                    )

                insights.append(
                    {
                        "branch": str(branch),
                        "partition": str(partition),
                        "mining_path": str(row["mining_path"]),
                        "rule_text": str(row["rule_text"]),
                        "antecedent": ant,
                        "consequent": con,
                        "support": sup,
                        "confidence": conf,
                        "lift": lift,
                        "matched_records": matched,
                        "revenue_at_risk": rev,
                        "recommendation": action,
                    }
                )
        return insights

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()
