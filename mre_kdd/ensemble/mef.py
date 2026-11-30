"""Multidimensional Ensembling Function (MEF) for MRE-KDD+.

Harmonizes and merges heterogeneous rule outputs produced across multiple KDT
branches and partitions into a single unified Knowledge Visualization Data Mart (KVDM, cube L).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

from mre_kdd.ensemble.kvdm import KnowledgeVisualizationDataMart


@dataclass
class BranchRuleBundle:
    """Tagged rule output produced by a KDT branch/partition mining step."""

    branch: str
    partition: str
    mining_path: str
    algorithm: str
    rules: pd.DataFrame
    source_rows: int = 0


KVDM_SCHEMA_COLUMNS = [
    "rule_id",
    "branch",
    "partition",
    "mining_path",
    "algorithm",
    "antecedent_str",
    "consequent_str",
    "antecedent_attrs",
    "consequent_attrs",
    "primary_antecedent_attr",
    "primary_consequent_attr",
    "rule_text",
    "rule_length",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "matched_records",
    "revenue_at_risk",
    "interest_score",
    "source_rows",
]


class MultidimensionalEnsemblingFunction:
    """Implements MRE-KDD+ MEF: unifies heterogeneous branch outputs into KVDM cube L."""

    def __init__(
        self,
        support_weight: float = 0.25,
        confidence_weight: float = 0.35,
        lift_weight: float = 0.40,
    ) -> None:
        self.support_weight = support_weight
        self.confidence_weight = confidence_weight
        self.lift_weight = lift_weight

    def ensemble(
        self,
        bundles: Sequence[BranchRuleBundle],
        conn: Optional[duckdb.DuckDBPyConnection] = None,
    ) -> KnowledgeVisualizationDataMart:
        """Merge all BranchRuleBundles into a unified, queryable KVDM cube L."""
        frames: list[pd.DataFrame] = []

        for bundle in bundles:
            if bundle.rules is None or bundle.rules.empty:
                continue
            df = bundle.rules.copy()
            df["branch"] = bundle.branch
            df["partition"] = bundle.partition
            df["mining_path"] = bundle.mining_path
            df["algorithm"] = bundle.algorithm
            df["source_rows"] = int(bundle.source_rows)

            if "matched_records" not in df.columns:
                df["matched_records"] = (df["support"] * max(1, bundle.source_rows)).round().astype(int)
            else:
                df["matched_records"] = df["matched_records"].fillna(0).astype(int)

            if "revenue_at_risk" not in df.columns:
                df["revenue_at_risk"] = 0.0
            else:
                df["revenue_at_risk"] = df["revenue_at_risk"].fillna(0.0).round(2)

            frames.append(df)

        kvdm = KnowledgeVisualizationDataMart(conn=conn)
        if not frames:
            kvdm.load(pd.DataFrame(columns=KVDM_SCHEMA_COLUMNS))
            return kvdm

        merged = pd.concat(frames, ignore_index=True)

        # Deduplicate exact identical rules within the same branch & partition
        merged = (
            merged.sort_values(by=["lift", "confidence", "support"], ascending=False)
            .drop_duplicates(subset=["branch", "partition", "rule_text"], keep="first")
            .reset_index(drop=True)
        )

        # Compute normalized composite interest score across the ensemble
        sup_norm = merged["support"] / max(float(merged["support"].max()), 1e-6)
        conf_norm = merged["confidence"] / max(float(merged["confidence"].max()), 1e-6)
        lift_clipped = np.clip(merged["lift"] - 1.0, 0.0, None)
        lift_max = max(float(lift_clipped.max()), 1e-6)
        lift_norm = lift_clipped / lift_max

        merged["interest_score"] = (
            self.support_weight * sup_norm
            + self.confidence_weight * conf_norm
            + self.lift_weight * lift_norm
        ).round(4)

        merged = merged.sort_values(
            by=["interest_score", "lift", "confidence"], ascending=False
        ).reset_index(drop=True)
        merged["rule_id"] = [f"KVDM-{i + 1:04d}" for i in range(len(merged))]

        ordered_cols = [c for c in KVDM_SCHEMA_COLUMNS if c in merged.columns]
        extra_cols = [c for c in merged.columns if c not in ordered_cols]
        merged = merged[ordered_cols + extra_cols]

        kvdm.load(merged)
        return kvdm
