"""End-to-end execution script for MRE-KDD+ Case Study 1 (Figure 9).

Runs both R_p == TRUE and R_p == FALSE execution paths on the DuckDB data marts,
prints the top extracted business insights, and exports a JSON snapshot of real
OLAP, KDT, and KVDM results to `public/mre_kdd_snapshot.json` for the interactive
web dashboard.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mre_kdd.data.loader import load_ecommerce_csp_dataset
from mre_kdd.engine.kdf import NodeStatus
from mre_kdd.engine.kdt import KDTExecutionResult, run_case_study_1
from mre_kdd.olap.mcf import HIERARCHIES, drill_down, pivot, range_aggregate, roll_up, top_k
from mre_kdd.olap.mcfe import join_then_transform, transform_then_join
from mre_kdd.olap.mmf import MultidimensionalMappingFunction


def serialize_execution(res: KDTExecutionResult) -> dict[str, Any]:
    """Convert a KDTExecutionResult into clean JSON-serializable structures."""
    nodes = []
    for nid, ndata in res.graph.nodes(data=True):
        nodes.append(
            {
                "id": nid,
                "label": ndata["label"],
                "type": ndata["node_type"],
                "branch": ndata["branch"],
                "description": ndata["description"],
                "layer": ndata["layer"],
                "rowSlot": ndata["row_slot"],
                "status": res.context.node_statuses[nid].value,
                "metrics": res.context.node_metrics.get(nid, {}),
            }
        )

    edges = []
    for src, dst, edata in res.graph.edges(data=True):
        src_ok = res.context.node_statuses.get(src) == NodeStatus.EXECUTED
        dst_ok = res.context.node_statuses.get(dst) == NodeStatus.EXECUTED
        cond = edata.get("condition")
        cond_ok = True
        if cond is not None:
            ev = res.context.rule_evaluations.get(cond[0])
            cond_ok = ev is not None and ev.passed == cond[1]
        edges.append(
            {
                "source": src,
                "target": dst,
                "label": edata.get("label", ""),
                "active": bool(src_ok and dst_ok and cond_ok),
            }
        )

    rules_df = res.kvdm.rules_df
    rule_cols = [
        "rule_id",
        "branch",
        "partition",
        "mining_path",
        "algorithm",
        "antecedent_str",
        "consequent_str",
        "primary_antecedent_attr",
        "primary_consequent_attr",
        "rule_text",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
        "matched_records",
        "revenue_at_risk",
        "interest_score",
    ]
    present_cols = [c for c in rule_cols if c in rules_df.columns]
    rules_records = rules_df[present_cols].to_dict(orient="records") if not rules_df.empty else []

    branch_summary = res.kvdm.branch_summary().to_dict(orient="records") if not rules_df.empty else []

    intersect_summary = res.context.node_metrics.get("Intersect_Of_Og")

    return {
        "rp": {
            "ruleId": res.rp_evaluation.rule_id,
            "passed": res.rp_evaluation.passed,
            "observed": res.rp_evaluation.observed_value,
            "threshold": res.rp_evaluation.threshold,
            "triggerRegion": res.rp_evaluation.trigger_entity,
            "summary": res.rp_evaluation.summary,
            "breakdown": res.rp_evaluation.breakdown,
        },
        "activeNodes": res.active_nodes,
        "skippedNodes": res.skipped_nodes,
        "nodes": nodes,
        "edges": edges,
        "branchSummary": branch_summary,
        "rules": rules_records,
        "insights": res.insights,
        "intersectionMetrics": intersect_summary,
    }


def run_and_export(
    csv_path: str | None = None,
    n_rows: int = 12000,
    export_path: Path | None = Path("public/mre_kdd_snapshot.json"),
) -> dict[str, Any]:
    raw_df, source_label = load_ecommerce_csp_dataset(csv_path=csv_path, n_synthetic_rows=n_rows, seed=42)
    mmf = MultidimensionalMappingFunction(db_path=":memory:")
    summaries = mmf.build_marts(raw_df)

    # Run both R_p == TRUE (threshold 0.35) and R_p == FALSE (threshold 0.70) paths
    res_true = run_case_study_1(mmf.conn, rp_threshold=0.35, min_support=0.05, min_confidence=0.30, join_strategy="transform_then_join")
    res_false = run_case_study_1(mmf.conn, rp_threshold=0.70, min_support=0.05, min_confidence=0.30, join_strategy="transform_then_join")

    # OLAP summaries across D_h, D_k, D_w for interactive explorer
    dh_by_region_cat = range_aggregate(
        mmf.conn,
        "D_h",
        dimensions=["region", "product_category"],
        aggregations={
            "orders": "COUNT(*)",
            "cancellations": "SUM(CAST(is_cancellation AS INTEGER))",
            "returns": "SUM(CAST(is_return AS INTEGER))",
            "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
            "return_rate": "ROUND(AVG(CAST(is_return AS DOUBLE)), 4)",
            "avg_price": "ROUND(AVG(item_price), 2)",
            "avg_csat": "ROUND(AVG(csat_score), 2)",
        },
        order_by="orders DESC",
    )
    dh_pivot = pivot(
        mmf.conn,
        "D_h",
        index_dim="product_category",
        pivot_dim="region",
        measure_expr="ROUND(AVG(CAST(is_cancellation AS DOUBLE)) * 100, 1)",
    )
    dh_drill_geo = drill_down(
        mmf.conn,
        "D_h",
        HIERARCHIES["geography"],
        current_level=0,
        aggregations={
            "orders": "COUNT(*)",
            "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
            "return_rate": "ROUND(AVG(CAST(is_return AS DOUBLE)), 4)",
            "avg_csat": "ROUND(AVG(csat_score), 2)",
        },
    )
    dh_rollup_time = roll_up(
        mmf.conn,
        "D_h",
        HIERARCHIES["time"],
        current_level=2,
        aggregations={
            "orders": "COUNT(*)",
            "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
            "avg_price": "ROUND(AVG(item_price), 2)",
        },
    )
    dk_by_age_edu = range_aggregate(
        mmf.conn,
        "D_k",
        dimensions=["age_group", "education_level", "spending_tier"],
        aggregations={
            "customers": "COUNT(*)",
            "avg_spending": "ROUND(AVG(total_spending), 2)",
            "avg_cancel_rate": "ROUND(AVG(cancellation_rate), 4)",
            "avg_csat": "ROUND(AVG(avg_csat), 2)",
        },
        order_by="avg_cancel_rate DESC",
    )
    dw_by_region_sev = range_aggregate(
        mmf.conn,
        "D_w",
        dimensions=["region", "delay_severity", "is_weekend"],
        aggregations={
            "delayed_orders": "COUNT(*)",
            "avg_resp_delay_min": "ROUND(AVG(response_delay_min), 1)",
            "avg_delivery_delay_days": "ROUND(AVG(delivery_delay_days), 2)",
            "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
            "avg_csat": "ROUND(AVG(csat_score), 2)",
        },
        order_by="delayed_orders DESC",
    )
    top_cities = top_k(
        mmf.conn,
        "D_h",
        order_by="cancellations",
        k=10,
        dimensions=["customer_city", "region"],
        aggregations={
            "orders": "COUNT(*)",
            "cancellations": "SUM(CAST(is_cancellation AS INTEGER))",
            "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
            "avg_csat": "ROUND(AVG(csat_score), 2)",
        },
    )

    # Compare MCFE join variants
    t_join = transform_then_join(
        mmf.conn,
        left_source="D_h",
        right_source="D_w",
        join_keys=["order_id"],
        left_filters={"is_weekend": True, "is_cancellation": True},
        right_filters={"delay_severity": ["Severe", "Critical"]},
        left_select=["product_category", "region", "item_price"],
        right_select=["delay_severity", "response_delay_min"],
    )
    j_trans = join_then_transform(
        mmf.conn,
        left_source="D_h",
        right_source="D_w",
        join_keys=["order_id"],
        post_filters={"is_weekend": True, "is_cancellation": True, "delay_severity": ["Severe", "Critical"]},
        dimensions=["order_id", "product_category", "region", "item_price", "delay_severity", "response_delay_min"],
    )

    payload = {
        "sourceLabel": source_label,
        "marts": {
            name: {
                "name": s.name,
                "description": s.description,
                "rowCount": s.row_count,
                "columns": s.columns,
            }
            for name, s in summaries.items()
        },
        "olap": {
            "dhByRegionCategory": dh_by_region_cat.to_dict(orient="records"),
            "dhCancelPivot": dh_pivot.to_dict(orient="records"),
            "dhDrillGeography": dh_drill_geo.to_dict(orient="records"),
            "dhRollupTime": dh_rollup_time.to_dict(orient="records"),
            "dkByAgeEducation": dk_by_age_edu.to_dict(orient="records"),
            "dwByRegionSeverity": dw_by_region_sev.to_dict(orient="records"),
            "topCancellationCities": top_cities.to_dict(orient="records"),
            "mcfeComparison": {
                "transformThenJoin": {
                    "leftInputRows": t_join.left_input_rows,
                    "rightInputRows": t_join.right_input_rows,
                    "outputRows": t_join.output_rows,
                },
                "joinThenTransform": {
                    "leftInputRows": j_trans.left_input_rows,
                    "rightInputRows": j_trans.right_input_rows,
                    "outputRows": j_trans.output_rows,
                },
            },
        },
        "runs": {
            "rp_true": serialize_execution(res_true),
            "rp_false": serialize_execution(res_false),
        },
    }

    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print executive summary to stdout
    print("=" * 78)
    print("MRE-KDD+ Case Study 1: Optimizing E-Commerce CSP (Figure 9)")
    print(f"Dataset: {source_label}")
    print(
        f"Marts  : D_h={summaries['D_h'].row_count:,} | "
        f"D_k={summaries['D_k'].row_count:,} | D_w={summaries['D_w'].row_count:,}"
    )
    print("=" * 78)

    for label, res in [("RUN A (R_p = TRUE, threshold=0.35)", res_true), ("RUN B (R_p = FALSE, threshold=0.70)", res_false)]:
        print(f"\n>>> {label}")
        print(f"    {res.rp_evaluation.summary}")
        print(f"    Active nodes : {', '.join(res.active_nodes)}")
        print(f"    Skipped nodes: {', '.join(res.skipped_nodes)}")
        print(f"    KVDM (L) rules: {res.kvdm.row_count()}")
        print("    Top Extracted Business Insights:")
        for i, ins in enumerate(res.insights, start=1):
            print(
                f"      {i}. [{ins['branch']} | {ins['partition']}] {ins['rule_text']} "
                f"(sup={ins['support']:.3f}, conf={ins['confidence']:.1%}, lift={ins['lift']:.2f})"
            )
            print(f"         -> Action: {ins['recommendation']}")

    mmf.close()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MRE-KDD+ Case Study 1 end-to-end pipeline.")
    parser.add_argument("--csv", type=str, default=None, help="Path to Kaggle eCommerce CSP CSV file.")
    parser.add_argument("--rows", type=int, default=12000, help="Synthetic row count when no CSV supplied.")
    args = parser.parse_args()
    run_and_export(csv_path=args.csv, n_rows=args.rows)


if __name__ == "__main__":
    main()
