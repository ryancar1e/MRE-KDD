"""Knowledge Discovery Task (KDT) Directed Acyclic Graph Engine built on NetworkX.

Supports conditional Mining Rule (MR) branching (TRUE vs FALSE), complementary view
partitioning (DS(Q) vs ¬DS(Q)), execution tracing, and the exact Case Study 1
(Figure 9 from Cuzzocrea & Bringas, IJDWM 2025) two-branch CSP workflow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import duckdb
import networkx as nx
import pandas as pd

from mre_kdd.engine.kdf import (
    KDFContext,
    KDFNode,
    MiningRuleEvaluation,
    NodeStatus,
    NodeType,
    regional_return_cancellation_density_rule,
)
from mre_kdd.ensemble.kvdm import KnowledgeVisualizationDataMart
from mre_kdd.ensemble.mef import BranchRuleBundle, MultidimensionalEnsemblingFunction
from mre_kdd.mining.apriori_miner import AprioriMiner
from mre_kdd.olap.mcf import register_view, view_extraction
from mre_kdd.olap.mcfe import (
    intersect_view_with_rules,
    join_then_transform,
    partition_view,
    transform_then_join,
)


@dataclass
class KDTExecutionResult:
    """Complete execution trace, graph, intermediate artifacts, and KVDM cube L."""

    graph: nx.DiGraph
    context: KDFContext
    kvdm: KnowledgeVisualizationDataMart
    rp_evaluation: MiningRuleEvaluation
    execution_order: list[str]
    active_nodes: list[str]
    skipped_nodes: list[str]
    insights: list[dict[str, Any]] = field(default_factory=list)


class KDTEngine:
    """Directed Graph KDT workflow engine supporting conditional MR branching."""

    def __init__(self, name: str = "MRE-KDD+ KDT") -> None:
        self.name = name
        self.graph: nx.DiGraph = nx.DiGraph()
        self.nodes: dict[str, KDFNode] = {}

    def add_node(self, node: KDFNode) -> None:
        self.nodes[node.node_id] = node
        self.graph.add_node(
            node.node_id,
            label=node.label,
            node_type=node.node_type.value,
            branch=node.branch,
            description=node.description,
            layer=node.layer,
            row_slot=node.row_slot,
        )

    def add_edge(
        self,
        source: str,
        target: str,
        label: str = "",
        condition: Optional[tuple[str, bool]] = None,
    ) -> None:
        """Add a directed dependency edge, optionally gated by a Mining Rule result.

        Args:
            source: Upstream node_id.
            target: Downstream node_id.
            label: Edge caption for visual DAG rendering (e.g., 'R_p = TRUE', 'DS(Q_s)').
            condition: Optional `(rule_id, expected_bool)` tuple gating activation.
        """
        if source not in self.nodes or target not in self.nodes:
            raise KeyError(f"Both source ({source}) and target ({target}) must be registered nodes.")
        self.graph.add_edge(
            source,
            target,
            label=label,
            condition=condition,
        )

    def _is_node_activated(self, node_id: str, ctx: KDFContext) -> bool:
        """Determine whether a node should execute based on incoming edges & MR conditions.

        - Root nodes (in-degree 0) are always active.
        - A node with incoming edges is active if at least one incoming edge has:
            (a) its source EXECUTED, and
            (b) its optional condition `(rule_id, expected_bool)` satisfied.
        - Special case for JOIN nodes: all incoming sources must be EXECUTED.
        """
        in_edges = list(self.graph.in_edges(node_id, data=True))
        if not in_edges:
            return True

        node = self.nodes[node_id]
        satisfied_edges = 0
        for src, _, data in in_edges:
            if ctx.node_statuses.get(src) != NodeStatus.EXECUTED:
                continue
            cond = data.get("condition")
            if cond is not None:
                rule_id, expected = cond
                ev = ctx.rule_evaluations.get(rule_id)
                if ev is None or ev.passed != expected:
                    continue
            satisfied_edges += 1

        if node.node_type == NodeType.JOIN:
            # Join requires all conditional/unconditional upstream feeds to be active
            return satisfied_edges == len(in_edges)

        return satisfied_edges > 0

    def execute(self, ctx: KDFContext) -> list[str]:
        """Topologically traverse and execute the KDT DAG, honoring MR conditions."""
        if not nx.is_directed_acyclic_graph(self.graph):
            raise ValueError("KDT graph must be a Directed Acyclic Graph (DAG).")

        topo_order = list(nx.topological_sort(self.graph))
        for nid in topo_order:
            ctx.node_statuses[nid] = NodeStatus.PENDING

        for nid in topo_order:
            if not self._is_node_activated(nid, ctx):
                ctx.node_statuses[nid] = NodeStatus.SKIPPED
                ctx.node_metrics[nid] = {"status": "SKIPPED"}
                continue

            node = self.nodes[nid]
            result = node.executor(ctx)
            ctx.artifacts[nid] = result
            ctx.node_statuses[nid] = NodeStatus.EXECUTED

        return topo_order


def build_case_study_1_kdt(
    rp_threshold: float = 0.35,
    min_support: float = 0.05,
    min_confidence: float = 0.30,
    join_strategy: str = "transform_then_join",
) -> KDTEngine:
    """Construct the exact two-branch Case Study 1 KDT DAG (Figure 9, Cuzzocrea & Bringas 2025).

    Upper Branch (Product & Time-Based Cancellations):
      D_h -> Q_t (O_i) -> R_p:
        - FALSE -> A_y (cancellation reasons, item features, weekdays) -> MEF
        - TRUE  -> Q_l (DS(Q_l) weekend vs ¬DS(Q_l) weekday)
                   DS(Q_l) JOIN D_w -> O_f -> A_g (O_g) -> O_f ∩ O_g -> MEF

    Lower Branch (Customer Demographics & Spending):
      D_k -> Q_o (O_j) -> Q_s (DS(Q_s): Age > 40 vs ¬DS(Q_s): Age <= 40)
        - DS(Q_s)  -> A_s_pos (high cancellations vs total spending)
        - ¬DS(Q_s) -> A_s_neg (high cancellations vs education levels)
        -> Combine_Lower -> MEF

    Ensemble Layer:
      MEF -> KVDM cube L
    """
    engine = KDTEngine(name="Case Study 1: Optimizing E-Commerce CSP (Figure 9)")
    miner = AprioriMiner(min_support=min_support, min_confidence=min_confidence, min_lift=1.0, max_len=3)
    rp_rule = regional_return_cancellation_density_rule(threshold=rp_threshold)

    # ------------------------------------------------------------------
    # UPPER BRANCH NODES
    # ------------------------------------------------------------------
    def _exec_dh(ctx: KDFContext) -> int:
        cnt = int(ctx.conn.execute("SELECT COUNT(*) FROM D_h").fetchone()[0])
        ctx.node_metrics["D_h"] = {"rows": cnt, "mart": "D_h"}
        return cnt

    def _exec_dw(ctx: KDFContext) -> int:
        cnt = int(ctx.conn.execute("SELECT COUNT(*) FROM D_w").fetchone()[0])
        ctx.node_metrics["D_w"] = {"rows": cnt, "mart": "D_w"}
        return cnt

    def _exec_qt(ctx: KDFContext) -> pd.DataFrame:
        oi = view_extraction(
            conn=ctx.conn,
            source="D_h",
            dimensions=[
                "order_id",
                "unique_id",
                "product_category",
                "region",
                "customer_city",
                "day_of_week",
                "is_weekend",
                "price_tier",
                "category",
                "sub_category",
                "channel_name",
                "order_history_band",
                "csat_band",
            ],
            measures=[
                "item_price",
                "is_return",
                "is_cancellation",
                "is_complaint",
                "csat_score",
            ],
            materialize_as="O_i",
        )
        ctx.node_metrics["Q_t"] = {
            "view": "O_i",
            "rows": len(oi),
            "cancellations": int(oi["is_cancellation"].sum()),
            "returns": int(oi["is_return"].sum()),
        }
        return oi

    def _exec_rp(ctx: KDFContext) -> MiningRuleEvaluation:
        oi: pd.DataFrame = ctx.artifacts["Q_t"]
        evaluation = rp_rule.evaluate(oi)
        ctx.rule_evaluations["R_p"] = evaluation
        ctx.node_metrics["R_p"] = {
            "passed": evaluation.passed,
            "observed": evaluation.observed_value,
            "threshold": evaluation.threshold,
            "trigger_region": evaluation.trigger_entity,
            "breakdown": evaluation.breakdown,
        }
        return evaluation

    def _exec_ay(ctx: KDFContext) -> BranchRuleBundle:
        oi: pd.DataFrame = ctx.artifacts["Q_t"]
        # Focus on cancellations & returns to surface cancellation reasons, item features & weekdays
        focus_df = oi.loc[oi["is_cancellation"] | oi["is_return"]].copy()
        if focus_df.empty:
            focus_df = oi.copy()
        res = miner.mine(
            df=focus_df,
            feature_columns=["sub_category", "product_category", "price_tier", "day_of_week", "channel_name"],
            algorithm_id="A_y",
            consequent_prefixes=("sub_category=", "day_of_week=", "product_category="),
            top_n=35,
        )
        # Attach matched record counts & revenue at risk for consistency in KVDM
        _, enriched_rules = intersect_view_with_rules(focus_df, res.rules)
        final_rules = enriched_rules if not enriched_rules.empty else res.rules
        ctx.node_metrics["A_y"] = {
            "input_rows": len(focus_df),
            "frequent_itemsets": len(res.frequent_itemsets),
            "rules_found": len(final_rules),
        }
        return BranchRuleBundle(
            branch="Upper Branch",
            partition="All Orders (R_p=FALSE: Cancellations & Weekdays)",
            mining_path="D_h -> Q_t(O_i) -> R_p[FALSE] -> A_y",
            algorithm="Apriori (A_y)",
            rules=final_rules,
            source_rows=len(focus_df),
        )

    def _exec_ql(ctx: KDFContext) -> Any:
        oi: pd.DataFrame = ctx.artifacts["Q_t"]
        cancel_view = oi.loc[oi["is_cancellation"].astype(bool)].copy()
        part = partition_view(
            view_df=cancel_view,
            predicate=lambda d: d["is_weekend"].astype(bool),
            predicate_label="is_weekend == TRUE (Weekend Cancellations)",
        )
        register_view(ctx.conn, "DS_Ql", part.positive)
        register_view(ctx.conn, "NOT_DS_Ql", part.negative)
        ctx.node_metrics["Q_l"] = {
            "total_cancellations": len(cancel_view),
            "DS_Ql_weekend": part.positive_count,
            "NOT_DS_Ql_weekday": part.negative_count,
            "weekend_ratio": part.positive_ratio,
        }
        return part

    def _exec_join_of(ctx: KDFContext) -> Any:
        if join_strategy == "join_then_transform":
            join_res = join_then_transform(
                conn=ctx.conn,
                left_source="DS_Ql",
                right_source="D_w",
                join_keys=["order_id"],
                join_type="INNER",
                materialize_as="O_f",
            )
        else:
            join_res = transform_then_join(
                conn=ctx.conn,
                left_source="DS_Ql",
                right_source="D_w",
                join_keys=["order_id"],
                right_select=[
                    "response_delay_min",
                    "delivery_delay_days",
                    "delay_severity",
                    "delay_reason",
                ],
                join_type="INNER",
                materialize_as="O_f",
            )
        ctx.node_metrics["Join_Of"] = {
            "view": "O_f",
            "strategy": join_res.strategy,
            "left_rows": join_res.left_input_rows,
            "right_rows": join_res.right_input_rows,
            "output_rows": join_res.output_rows,
        }
        return join_res

    def _exec_ag(ctx: KDFContext) -> Any:
        o_f: pd.DataFrame = ctx.artifacts["Join_Of"].dataframe
        res = miner.mine(
            df=o_f,
            feature_columns=[
                "product_category",
                "region",
                "price_tier",
                "delay_severity",
                "sub_category",
                "csat_band",
                "channel_name",
            ],
            algorithm_id="A_g",
            consequent_prefixes=("delay_severity=", "csat_band=", "sub_category="),
            top_n=35,
        )
        ctx.node_metrics["A_g"] = {
            "view": "O_g",
            "input_rows": len(o_f),
            "frequent_itemsets": len(res.frequent_itemsets),
            "rules_found": len(res.rules),
        }
        return res

    def _exec_intersect(ctx: KDFContext) -> dict[str, Any]:
        o_f: pd.DataFrame = ctx.artifacts["Join_Of"].dataframe
        o_g_rules: pd.DataFrame = ctx.artifacts["A_g"].rules
        matched_records_df, enriched_rules_df = intersect_view_with_rules(o_f, o_g_rules)
        register_view(ctx.conn, "O_f_intersect_O_g", matched_records_df)
        bundle = BranchRuleBundle(
            branch="Upper Branch",
            partition="DS(Q_l) ⋈ D_w (Weekend Delayed Cancellations)",
            mining_path="D_h -> Q_t -> R_p[TRUE] -> Q_l -> DS(Q_l)⋈D_w(O_f) -> A_g(O_g) -> O_f∩O_g",
            algorithm="Apriori (A_g) ∩ O_f",
            rules=enriched_rules_df,
            source_rows=len(o_f),
        )
        ctx.node_metrics["Intersect_Of_Og"] = {
            "of_rows": len(o_f),
            "matched_of_rows": len(matched_records_df),
            "coverage_ratio": round(len(matched_records_df) / max(1, len(o_f)), 4),
            "rules_retained": len(enriched_rules_df),
            "total_revenue_at_risk": round(float(matched_records_df["item_price"].sum()), 2)
            if ("item_price" in matched_records_df.columns and not matched_records_df.empty)
            else 0.0,
        }
        return {
            "records": matched_records_df,
            "rules": enriched_rules_df,
            "bundle": bundle,
        }

    # ------------------------------------------------------------------
    # LOWER BRANCH NODES
    # ------------------------------------------------------------------
    def _exec_dk(ctx: KDFContext) -> int:
        cnt = int(ctx.conn.execute("SELECT COUNT(*) FROM D_k").fetchone()[0])
        ctx.node_metrics["D_k"] = {"rows": cnt, "mart": "D_k"}
        return cnt

    def _exec_qo(ctx: KDFContext) -> pd.DataFrame:
        oj = view_extraction(
            conn=ctx.conn,
            source="D_k",
            dimensions=[
                "customer_id",
                "region",
                "age",
                "age_group",
                "age_band",
                "education_level",
                "spending_tier",
                "cancellation_band",
                "preferred_channel",
            ],
            measures=[
                "total_orders",
                "cancelled_orders",
                "total_spending",
                "cancellation_rate",
                "avg_csat",
            ],
            materialize_as="O_j",
        )
        ctx.node_metrics["Q_o"] = {
            "view": "O_j",
            "rows": len(oj),
            "avg_spending": round(float(oj["total_spending"].mean()), 2) if not oj.empty else 0.0,
            "avg_cancel_rate": round(float(oj["cancellation_rate"].mean()), 4) if not oj.empty else 0.0,
        }
        return oj

    def _exec_qs(ctx: KDFContext) -> Any:
        oj: pd.DataFrame = ctx.artifacts["Q_o"]
        part = partition_view(
            view_df=oj,
            predicate=lambda d: d["age"] > 40,
            predicate_label="age > 40",
        )
        register_view(ctx.conn, "DS_Qs", part.positive)
        register_view(ctx.conn, "NOT_DS_Qs", part.negative)
        ctx.node_metrics["Q_s"] = {
            "DS_Qs_age_gt_40": part.positive_count,
            "NOT_DS_Qs_age_le_40": part.negative_count,
            "gt_40_ratio": part.positive_ratio,
        }
        return part

    def _exec_as_pos(ctx: KDFContext) -> BranchRuleBundle:
        ds_pos: pd.DataFrame = ctx.artifacts["Q_s"].positive
        res = miner.mine(
            df=ds_pos,
            feature_columns=["cancellation_band", "spending_tier", "region", "preferred_channel"],
            algorithm_id="A_s (Age>40)",
            consequent_prefixes=("cancellation_band=", "spending_tier="),
            top_n=25,
        )
        ctx.node_metrics["A_s_pos"] = {
            "partition": "DS(Q_s): Age > 40",
            "input_rows": len(ds_pos),
            "rules_found": len(res.rules),
        }
        return BranchRuleBundle(
            branch="Lower Branch",
            partition="DS(Q_s): Age > 40 (Spending vs Cancellations)",
            mining_path="D_k -> Q_o(O_j) -> Q_s -> DS(Q_s) -> Apriori",
            algorithm="Apriori (Age > 40)",
            rules=res.rules,
            source_rows=len(ds_pos),
        )

    def _exec_as_neg(ctx: KDFContext) -> BranchRuleBundle:
        ds_neg: pd.DataFrame = ctx.artifacts["Q_s"].negative
        res = miner.mine(
            df=ds_neg,
            feature_columns=["cancellation_band", "education_level", "preferred_channel", "region"],
            algorithm_id="A_s (Age<=40)",
            consequent_prefixes=("cancellation_band=", "education_level="),
            top_n=25,
        )
        ctx.node_metrics["A_s_neg"] = {
            "partition": "¬DS(Q_s): Age <= 40",
            "input_rows": len(ds_neg),
            "rules_found": len(res.rules),
        }
        return BranchRuleBundle(
            branch="Lower Branch",
            partition="¬DS(Q_s): Age <= 40 (Education vs Cancellations)",
            mining_path="D_k -> Q_o(O_j) -> Q_s -> ¬DS(Q_s) -> Apriori",
            algorithm="Apriori (Age <= 40)",
            rules=res.rules,
            source_rows=len(ds_neg),
        )

    def _exec_combine_lower(ctx: KDFContext) -> list[BranchRuleBundle]:
        bundles = [ctx.artifacts["A_s_pos"], ctx.artifacts["A_s_neg"]]
        total_rules = sum(len(b.rules) for b in bundles)
        ctx.node_metrics["Combine_Lower"] = {
            "partitions_merged": 2,
            "total_lower_rules": total_rules,
        }
        return bundles

    # ------------------------------------------------------------------
    # ENSEMBLE LAYER (MEF -> KVDM cube L)
    # ------------------------------------------------------------------
    def _exec_mef(ctx: KDFContext) -> KnowledgeVisualizationDataMart:
        bundles: list[BranchRuleBundle] = []
        if ctx.node_statuses.get("Intersect_Of_Og") == NodeStatus.EXECUTED:
            bundles.append(ctx.artifacts["Intersect_Of_Og"]["bundle"])
        elif ctx.node_statuses.get("A_y") == NodeStatus.EXECUTED:
            bundles.append(ctx.artifacts["A_y"])

        if ctx.node_statuses.get("Combine_Lower") == NodeStatus.EXECUTED:
            bundles.extend(ctx.artifacts["Combine_Lower"])

        mef = MultidimensionalEnsemblingFunction()
        kvdm = mef.ensemble(bundles, conn=ctx.conn)
        ctx.node_metrics["MEF"] = {
            "cube": "KVDM (L)",
            "total_ensembled_rules": kvdm.row_count(),
            "bundles_merged": len(bundles),
        }
        return kvdm

    # Register all nodes with clean DAG layout coordinates (layer, row_slot)
    nodes = [
        # Upper branch
        KDFNode("D_h", "D_h (Product & Order Mart)", NodeType.DATA_MART, "Upper Branch",
                "Subject-oriented DuckDB data mart of products, orders, returns, cancellations, and CSAT.", _exec_dh, layer=0, row_slot=3.0),
        KDFNode("Q_t", "Q_t -> O_i (OLAP View)", NodeType.OLAP_QUERY, "Upper Branch",
                "Extracts multidimensional view O_i across product categories, regions, pricing, returns, and weekdays.", _exec_qt, layer=1, row_slot=3.0),
        KDFNode("R_p", "R_p (Mining Rule)", NodeType.MINING_RULE, "Upper Branch",
                f"Checks if max regional return/cancellation density > {rp_threshold:.0%}.", _exec_rp, layer=2, row_slot=3.0),
        KDFNode("A_y", "A_y (Apriori: Reasons & Weekdays)", NodeType.MINING_ALGO, "Upper Branch",
                "Runs Apriori on O_i when R_p=FALSE to link cancellation reasons, item features, and weekdays.", _exec_ay, layer=4, row_slot=4.3),
        KDFNode("Q_l", "Q_l (Time Partition)", NodeType.PARTITION, "Upper Branch",
                "Partitions O_i cancellations into weekend DS(Q_l) and weekday ¬DS(Q_l).", _exec_ql, layer=3, row_slot=2.2),
        KDFNode("D_w", "D_w (Delayed Orders Mart)", NodeType.DATA_MART, "Upper Branch",
                "Orders experiencing delivery transit delays or support SLA breaches.", _exec_dw, layer=3, row_slot=1.1),
        KDFNode("Join_Of", "DS(Q_l) ⋈ D_w -> O_f", NodeType.JOIN, "Upper Branch",
                f"MCFE {join_strategy} integrating weekend cancellations DS(Q_l) with delayed orders D_w.", _exec_join_of, layer=4, row_slot=2.0),
        KDFNode("A_g", "A_g (Apriori -> O_g)", NodeType.MINING_ALGO, "Upper Branch",
                "Runs Apriori on O_f to discover weekend delay & cancellation association rules O_g.", _exec_ag, layer=5, row_slot=2.0),
        KDFNode("Intersect_Of_Og", "O_f ∩ O_g (Intersection)", NodeType.INTERSECT, "Upper Branch",
                "Intersects delayed weekend orders O_f with mined rule patterns O_g to quantify revenue at risk.", _exec_intersect, layer=6, row_slot=2.0),
        # Lower branch
        KDFNode("D_k", "D_k (Customer Info Mart)", NodeType.DATA_MART, "Lower Branch",
                "Customer-level DuckDB mart of spending, cancellation rates, age groups, and education.", _exec_dk, layer=0, row_slot=-1.5),
        KDFNode("Q_o", "Q_o -> O_j (Customer View)", NodeType.OLAP_QUERY, "Lower Branch",
                "Aggregates total spending, cancellation rate, age, and education into view O_j.", _exec_qo, layer=1, row_slot=-1.5),
        KDFNode("Q_s", "Q_s (Age Partition)", NodeType.PARTITION, "Lower Branch",
                "Partitions O_j into DS(Q_s) (Age > 40) and ¬DS(Q_s) (Age <= 40).", _exec_qs, layer=2, row_slot=-1.5),
        KDFNode("A_s_pos", "Apriori: DS(Q_s) Age > 40", NodeType.MINING_ALGO, "Lower Branch",
                "Discovers association rules between high cancellations and total spending for Age > 40.", _exec_as_pos, layer=4, row_slot=-0.6),
        KDFNode("A_s_neg", "Apriori: ¬DS(Q_s) Age <= 40", NodeType.MINING_ALGO, "Lower Branch",
                "Discovers association rules between high cancellations and education levels for Age <= 40.", _exec_as_neg, layer=4, row_slot=-2.4),
        KDFNode("Combine_Lower", "Combine Lower Branch", NodeType.COMBINE, "Lower Branch",
                "Unifies Age > 40 and Age <= 40 rule sets before final ensembling.", _exec_combine_lower, layer=6, row_slot=-1.5),
        # Ensemble Layer
        KDFNode("MEF", "MEF -> KVDM Cube (L)", NodeType.ENSEMBLE_KVDM, "Ensemble",
                "Multidimensional Ensembling Function merging active Upper & Lower branches into queryable KVDM L.", _exec_mef, layer=7, row_slot=0.6),
    ]
    for node in nodes:
        engine.add_node(node)

    # Wire Upper Branch edges
    engine.add_edge("D_h", "Q_t", label="OLAP Q_t")
    engine.add_edge("Q_t", "R_p", label="View O_i")
    engine.add_edge("R_p", "A_y", label="R_p = FALSE", condition=("R_p", False))
    engine.add_edge("R_p", "Q_l", label="R_p = TRUE", condition=("R_p", True))
    engine.add_edge("Q_l", "Join_Of", label="DS(Q_l) Weekend")
    engine.add_edge("D_w", "Join_Of", label="Delayed Mart")
    engine.add_edge("Join_Of", "A_g", label="View O_f")
    engine.add_edge("A_g", "Intersect_Of_Og", label="Patterns O_g")
    engine.add_edge("Join_Of", "Intersect_Of_Og", label="O_f")
    engine.add_edge("A_y", "MEF", label="Upper Rules (FALSE)")
    engine.add_edge("Intersect_Of_Og", "MEF", label="Upper Rules (O_f ∩ O_g)")

    # Wire Lower Branch edges
    engine.add_edge("D_k", "Q_o", label="OLAP Q_o")
    engine.add_edge("Q_o", "Q_s", label="View O_j")
    engine.add_edge("Q_s", "A_s_pos", label="DS(Q_s): Age > 40")
    engine.add_edge("Q_s", "A_s_neg", label="¬DS(Q_s): Age <= 40")
    engine.add_edge("A_s_pos", "Combine_Lower", label="Spending Rules")
    engine.add_edge("A_s_neg", "Combine_Lower", label="Education Rules")
    engine.add_edge("Combine_Lower", "MEF", label="Lower Rules")

    return engine


def run_case_study_1(
    conn: duckdb.DuckDBPyConnection,
    rp_threshold: float = 0.35,
    min_support: float = 0.05,
    min_confidence: float = 0.30,
    join_strategy: str = "transform_then_join",
) -> KDTExecutionResult:
    """Execute the complete Case Study 1 (Figure 9) MRE-KDD+ pipeline on DuckDB marts."""
    engine = build_case_study_1_kdt(
        rp_threshold=rp_threshold,
        min_support=min_support,
        min_confidence=min_confidence,
        join_strategy=join_strategy,
    )
    ctx = KDFContext(
        conn=conn,
        params={
            "rp_threshold": rp_threshold,
            "min_support": min_support,
            "min_confidence": min_confidence,
            "join_strategy": join_strategy,
        },
    )
    order = engine.execute(ctx)
    kvdm: KnowledgeVisualizationDataMart = ctx.artifacts["MEF"]
    rp_eval: MiningRuleEvaluation = ctx.rule_evaluations["R_p"]

    active = [n for n in order if ctx.node_statuses[n] == NodeStatus.EXECUTED]
    skipped = [n for n in order if ctx.node_statuses[n] == NodeStatus.SKIPPED]
    insights = kvdm.extract_business_insights(top_per_partition=2)

    return KDTExecutionResult(
        graph=engine.graph,
        context=ctx,
        kvdm=kvdm,
        rp_evaluation=rp_eval,
        execution_order=order,
        active_nodes=active,
        skipped_nodes=skipped,
        insights=insights,
    )
