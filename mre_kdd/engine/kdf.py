"""Knowledge Discovery Functions (KDF) and Conditional Mining Rules (MR) for MRE-KDD+."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import duckdb
import pandas as pd


class NodeType(str, Enum):
    """Formal node categories in a MRE-KDD+ Knowledge Discovery Task (KDT) DAG."""

    DATA_MART = "DATA_MART"
    OLAP_QUERY = "OLAP_QUERY"
    MINING_RULE = "MINING_RULE"
    PARTITION = "PARTITION"
    JOIN = "JOIN"
    MINING_ALGO = "MINING_ALGO"
    INTERSECT = "INTERSECT"
    COMBINE = "COMBINE"
    ENSEMBLE_KVDM = "ENSEMBLE_KVDM"


class NodeStatus(str, Enum):
    """Execution status of a KDT node."""

    PENDING = "PENDING"
    EXECUTED = "EXECUTED"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"


@dataclass
class MiningRuleEvaluation:
    """Result of evaluating a conditional Mining Rule (MR) on a multidimensional view."""

    rule_id: str
    passed: bool
    observed_value: float
    threshold: float
    metric_name: str
    trigger_entity: str
    summary: str
    breakdown: dict[str, float] = field(default_factory=dict)


@dataclass
class MiningRule:
    """Conditional Mining Rule (MR) governing KDT branching (TRUE vs FALSE)."""

    rule_id: str
    name: str
    description: str
    threshold: float
    evaluator: Callable[[pd.DataFrame, float], MiningRuleEvaluation]

    def evaluate(self, view_df: pd.DataFrame) -> MiningRuleEvaluation:
        return self.evaluator(view_df, self.threshold)


@dataclass
class KDFNode:
    """A single executable Knowledge Discovery Function node inside a KDT DAG."""

    node_id: str
    label: str
    node_type: NodeType
    branch: str
    description: str
    executor: Callable[["KDFContext"], Any]
    layer: int = 0
    row_slot: float = 0.0


@dataclass
class KDFContext:
    """Shared runtime state passed through KDT execution."""

    conn: duckdb.DuckDBPyConnection
    artifacts: dict[str, Any] = field(default_factory=dict)
    rule_evaluations: dict[str, MiningRuleEvaluation] = field(default_factory=dict)
    node_statuses: dict[str, NodeStatus] = field(default_factory=dict)
    node_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


def regional_return_cancellation_density_rule(
    threshold: float = 0.35,
) -> MiningRule:
    """Case Study 1 Mining Rule R_p:
    Checks whether the maximum regional return + cancellation density in view O_i
    exceeds the configurable threshold.

    - TRUE  (> threshold): Triggers weekend delay deep-dive (Q_l -> DS(Q_l) JOIN D_w -> O_f -> A_g -> O_f ∩ O_g).
    - FALSE (<= threshold): Runs general cancellation/item/weekday Apriori mining (A_y) directly on O_i.
    """

    def _eval(view_df: pd.DataFrame, thresh: float) -> MiningRuleEvaluation:
        if view_df.empty or "region" not in view_df.columns:
            return MiningRuleEvaluation(
                rule_id="R_p",
                passed=False,
                observed_value=0.0,
                threshold=thresh,
                metric_name="max_regional_return_cancel_density",
                trigger_entity="None",
                summary="Empty O_i view; R_p evaluates to FALSE.",
            )

        is_rc = (
            view_df["is_return"].astype(bool) | view_df["is_cancellation"].astype(bool)
        )
        regional = (
            view_df.assign(_is_rc=is_rc)
            .groupby("region")["_is_rc"]
            .mean()
            .sort_values(ascending=False)
        )
        breakdown = {str(k): round(float(v), 4) for k, v in regional.items()}
        top_region = str(regional.index[0])
        observed = round(float(regional.iloc[0]), 4)
        passed = observed > float(thresh)

        summary = (
            f"Max regional return/cancellation density = {observed:.1%} in {top_region} "
            f"({'>' if passed else '<='} threshold {thresh:.1%}) -> R_p is {'TRUE' if passed else 'FALSE'}."
        )
        return MiningRuleEvaluation(
            rule_id="R_p",
            passed=passed,
            observed_value=observed,
            threshold=float(thresh),
            metric_name="max_regional_return_cancel_density",
            trigger_entity=top_region,
            summary=summary,
            breakdown=breakdown,
        )

    return MiningRule(
        rule_id="R_p",
        name="Regional Return & Cancellation Density Rule (R_p)",
        description=(
            "Evaluates whether any geographic region in O_i exhibits a combined "
            "return and cancellation density exceeding the configured threshold."
        ),
        threshold=threshold,
        evaluator=_eval,
    )
