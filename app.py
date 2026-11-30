"""KBMiner — Interactive Visual Dashboard for MRE-KDD+ (Case Study 1: E-Commerce CSP).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from mre_kdd.data.loader import load_ecommerce_csp_dataset
from mre_kdd.engine.kdf import NodeStatus
from mre_kdd.engine.kdt import KDTExecutionResult, run_case_study_1
from mre_kdd.olap.mcf import (
    HIERARCHIES,
    drill_down,
    pivot,
    range_aggregate,
    roll_up,
    top_k,
    view_extraction,
)
from mre_kdd.olap.mcfe import join_then_transform, transform_then_join
from mre_kdd.olap.mmf import MultidimensionalMappingFunction

st.set_page_config(
    page_title="KBMiner — MRE-KDD+ OLAM Framework",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Building DuckDB OLAP Data Marts (D_h, D_k, D_w)...")
def init_warehouse(
    csv_bytes: bytes | None,
    csv_name: str | None,
    n_synthetic_rows: int,
    seed: int,
) -> tuple[MultidimensionalMappingFunction, str, dict[str, Any]]:
    csv_path: Path | None = None
    if csv_bytes is not None and csv_name is not None:
        tmp = Path(tempfile.gettempdir()) / f"mre_kdd_upload_{csv_name}"
        tmp.write_bytes(csv_bytes)
        csv_path = tmp

    raw_df, source_label = load_ecommerce_csp_dataset(
        csv_path=csv_path,
        n_synthetic_rows=n_synthetic_rows,
        seed=seed,
    )
    mmf = MultidimensionalMappingFunction(db_path=":memory:")
    summaries = mmf.build_marts(raw_df)
    return mmf, source_label, summaries


def build_kdt_dag_figure(result: KDTExecutionResult) -> go.Figure:
    """Render an interactive Plotly DAG of Figure 9 highlighting active vs skipped paths."""
    g: nx.DiGraph = result.graph
    ctx = result.context

    pos: dict[str, tuple[float, float]] = {
        nid: (float(data["layer"]) * 1.65, float(data["row_slot"]))
        for nid, data in g.nodes(data=True)
    }

    fig = go.Figure()

    # Draw directed edges (active vs inactive)
    for src, dst, edata in g.edges(data=True):
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        src_ok = ctx.node_statuses.get(src) == NodeStatus.EXECUTED
        dst_ok = ctx.node_statuses.get(dst) == NodeStatus.EXECUTED
        cond = edata.get("condition")
        cond_ok = True
        if cond is not None:
            ev = ctx.rule_evaluations.get(cond[0])
            cond_ok = ev is not None and ev.passed == cond[1]
        active_edge = src_ok and dst_ok and cond_ok

        color = "#2563EB" if active_edge else "#CBD5E1"
        width = 2.6 if active_edge else 1.4
        dash = "solid" if active_edge else "dot"

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="none",
                showlegend=False,
            )
        )

        # Edge caption annotation
        if edata.get("label"):
            fig.add_annotation(
                x=(x0 + x1) / 2.0,
                y=(y0 + y1) / 2.0 + 0.16,
                text=edata["label"],
                showarrow=False,
                font=dict(
                    size=10,
                    color="#1E3A8A" if active_edge else "#94A3B8",
                ),
                bgcolor="rgba(255,255,255,0.85)",
            )

        # Subtle arrowhead
        fig.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.1,
            arrowwidth=1.8 if active_edge else 1.0,
            arrowcolor=color,
            standoff=18,
        )

    # Node styling by type & execution state
    type_symbols = {
        "DATA_MART": "square",
        "OLAP_QUERY": "circle",
        "MINING_RULE": "diamond",
        "PARTITION": "hexagon",
        "JOIN": "triangle-up",
        "MINING_ALGO": "circle",
        "INTERSECT": "star",
        "COMBINE": "pentagon",
        "ENSEMBLE_KVDM": "hexagon2",
    }

    node_x, node_y, node_text, node_hover, node_colors, node_borders, node_symbols = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for nid, ndata in g.nodes(data=True):
        x, y = pos[nid]
        status = ctx.node_statuses.get(nid, NodeStatus.PENDING)
        metrics = ctx.node_metrics.get(nid, {})
        metric_lines = "<br>".join(f"{k}: {v}" for k, v in metrics.items() if k != "breakdown")
        hover = (
            f"<b>{ndata['label']}</b><br>"
            f"Branch: {ndata['branch']}<br>"
            f"Type: {ndata['node_type']}<br>"
            f"Status: <b>{status.value}</b><br>"
            f"{ndata['description']}"
            + (f"<br><br>{metric_lines}" if metric_lines else "")
        )

        if status == NodeStatus.EXECUTED:
            if ndata["node_type"] == "MINING_RULE":
                fill = "#D97706"
            elif ndata["node_type"] == "ENSEMBLE_KVDM":
                fill = "#16A34A"
            elif ndata["branch"] == "Upper Branch":
                fill = "#2563EB"
            else:
                fill = "#0F766E"
            border = "#0F172A"
        else:
            fill = "#E2E8F0"
            border = "#94A3B8"

        node_x.append(x)
        node_y.append(y)
        node_text.append(nid)
        node_hover.append(hover)
        node_colors.append(fill)
        node_borders.append(border)
        node_symbols.append(type_symbols.get(ndata["node_type"], "circle"))

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="bottom center",
            textfont=dict(size=11, color="#0F172A"),
            hovertext=node_hover,
            hoverinfo="text",
            marker=dict(
                size=26,
                color=node_colors,
                symbol=node_symbols,
                line=dict(width=1.8, color=node_borders),
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                f"Figure 9 KDT Execution DAG — R_p = "
                f"{'TRUE (Weekend Delay Deep-Dive)' if result.rp_evaluation.passed else 'FALSE (General Weekday Apriori)'}"
            ),
            font=dict(size=15),
        ),
        height=540,
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.8, 12.6]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-3.2, 5.1]),
    )
    return fig


def main() -> None:
    st.title("KBMiner — MRE-KDD+ OLAM Framework")
    st.caption(
        "Case Study 1: Optimizing E-Commerce Company Customer Service Processes (CSP) · "
        "Cuzzocrea & Bringas (IJDWM, 2025)"
    )

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Data Source & Parameters")
        uploaded = st.file_uploader(
            "Kaggle CSP CSV (optional)",
            type=["csv"],
            help="Upload Kaggle 'eCommerce Customer Service Satisfaction' CSV (20 columns) or use the synthetic fallback.",
        )
        n_rows = st.slider(
            "Synthetic rows (when no CSV uploaded)",
            min_value=2000,
            max_value=85907,
            value=12000,
            step=2000,
            disabled=uploaded is not None,
        )
        seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42, step=1)

        st.divider()
        st.subheader("Mining Rule R_p & Apriori")
        rp_threshold = st.slider(
            "R_p density threshold (max regional return+cancel rate)",
            min_value=0.10,
            max_value=0.75,
            value=0.35,
            step=0.02,
            help="When observed regional density exceeds this threshold, R_p evaluates TRUE and executes weekend delay joining with D_w.",
        )
        min_support = st.slider("Apriori min_support", 0.02, 0.25, 0.05, 0.01)
        min_confidence = st.slider("Apriori min_confidence", 0.15, 0.85, 0.30, 0.05)
        join_strategy = st.radio(
            "MCFE Join Variant (DS(Q_l) ⋈ D_w)",
            options=["transform_then_join", "join_then_transform"],
            index=0,
        )

    csv_bytes = uploaded.getvalue() if uploaded is not None else None
    csv_name = uploaded.name if uploaded is not None else None
    mmf, source_label, summaries = init_warehouse(csv_bytes, csv_name, n_rows, int(seed))

    # Execute Case Study 1 KDT pipeline
    kdt_result = run_case_study_1(
        conn=mmf.conn,
        rp_threshold=rp_threshold,
        min_support=min_support,
        min_confidence=min_confidence,
        join_strategy=join_strategy,
    )

    # Top KPI strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("D_h Orders Mart", f"{summaries['D_h'].row_count:,}")
    c2.metric("D_k Customer Mart", f"{summaries['D_k'].row_count:,}")
    c3.metric("D_w Delayed Mart", f"{summaries['D_w'].row_count:,}")
    c4.metric(
        "KVDM (L) Rules",
        f"{kdt_result.kvdm.row_count():,}",
        delta=f"R_p = {'TRUE' if kdt_result.rp_evaluation.passed else 'FALSE'}",
    )
    st.caption(f"Active Dataset: {source_label}")

    tab_olap, tab_kdt, tab_kvdm = st.tabs(
        [
            "1. Data Marts & OLAP Explorer",
            "2. KDT Workflow & Mining Rules",
            "3. KVDM Knowledge Explorer",
        ]
    )

    # ==================================================================
    # TAB 1: Data Marts & OLAP Explorer
    # ==================================================================
    with tab_olap:
        st.subheader("Subject-Oriented DuckDB Data Marts (MMF) & Cubing Operators (MCF / MCFE)")

        mart_choice = st.selectbox("Select Data Mart", ["D_h", "D_k", "D_w"], index=0)
        st.caption(summaries[mart_choice].description)

        col_ctrl, col_out = st.columns([1, 2])
        with col_ctrl:
            operator = st.selectbox(
                "MCF / MCFE Operator",
                [
                    "View Extraction (V) — Slice & Dice",
                    "Range Aggregate (Q)",
                    "Top-K (K)",
                    "Roll-up (R) & Drill-down (U)",
                    "Pivot (P)",
                    "MCFE Multi-Mart Join Comparison (D_h ⋈ D_w)",
                ],
            )

            if mart_choice == "D_h":
                regions = sorted(mmf.query("SELECT DISTINCT region FROM D_h ORDER BY region")["region"].tolist())
                cats = sorted(
                    mmf.query("SELECT DISTINCT product_category FROM D_h ORDER BY product_category")["product_category"].tolist()
                )
                sel_regions = st.multiselect("Slice Region", regions, default=regions)
                sel_cats = st.multiselect("Slice Product Category", cats, default=cats[:5])
                filters = {}
                if sel_regions and len(sel_regions) < len(regions):
                    filters["region"] = sel_regions
                if sel_cats and len(sel_cats) < len(cats):
                    filters["product_category"] = sel_cats
            elif mart_choice == "D_k":
                age_groups = ["Age>40", "Age<=40"]
                sel_age = st.multiselect("Slice Age Group", age_groups, default=age_groups)
                filters = {"age_group": sel_age} if sel_age and len(sel_age) < 2 else {}
            else:
                sevs = ["Moderate", "Severe", "Critical"]
                sel_sev = st.multiselect("Slice Delay Severity", sevs, default=sevs)
                filters = {"delay_severity": sel_sev} if sel_sev and len(sel_sev) < 3 else {}

        with col_out:
            if operator.startswith("View Extraction"):
                dims = summaries[mart_choice].columns[:9]
                df_v = view_extraction(mmf.conn, mart_choice, dimensions=dims, filters=filters)
                st.write(f"Extracted **{len(df_v):,}** records from `{mart_choice}` (showing first 100).")
                st.dataframe(df_v.head(100), width="stretch")

            elif operator.startswith("Range Aggregate"):
                if mart_choice == "D_h":
                    price_range = st.slider("Item price range", 0, 95000, (1000, 60000), step=1000)
                    df_q = range_aggregate(
                        mmf.conn,
                        "D_h",
                        dimensions=["region", "product_category"],
                        aggregations={
                            "orders": "COUNT(*)",
                            "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
                            "return_rate": "ROUND(AVG(CAST(is_return AS DOUBLE)), 4)",
                            "avg_price": "ROUND(AVG(item_price), 2)",
                            "avg_csat": "ROUND(AVG(csat_score), 2)",
                        },
                        filters=filters,
                        range_filters={"item_price": (price_range[0], price_range[1])},
                        order_by="cancel_rate DESC",
                    )
                    fig_q = px.bar(
                        df_q.head(20),
                        x="product_category",
                        y="cancel_rate",
                        color="region",
                        barmode="group",
                        title="Range Aggregate (Q): Cancellation Rate by Product Category & Region",
                    )
                    st.plotly_chart(fig_q, width="stretch")
                    st.dataframe(df_q, width="stretch")
                elif mart_choice == "D_k":
                    df_q = range_aggregate(
                        mmf.conn,
                        "D_k",
                        dimensions=["age_group", "education_level"],
                        aggregations={
                            "customers": "COUNT(*)",
                            "avg_spending": "ROUND(AVG(total_spending), 2)",
                            "avg_cancel_rate": "ROUND(AVG(cancellation_rate), 4)",
                        },
                        filters=filters,
                        order_by="avg_cancel_rate DESC",
                    )
                    fig_q = px.bar(
                        df_q,
                        x="education_level",
                        y="avg_cancel_rate",
                        color="age_group",
                        barmode="group",
                        title="Range Aggregate (Q): Cancellation Rate by Education & Age Group",
                    )
                    st.plotly_chart(fig_q, width="stretch")
                    st.dataframe(df_q, width="stretch")
                else:
                    df_q = range_aggregate(
                        mmf.conn,
                        "D_w",
                        dimensions=["region", "delay_severity"],
                        aggregations={
                            "delayed_orders": "COUNT(*)",
                            "avg_resp_delay_min": "ROUND(AVG(response_delay_min), 1)",
                            "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
                        },
                        filters=filters,
                        order_by="delayed_orders DESC",
                    )
                    st.dataframe(df_q, width="stretch")

            elif operator.startswith("Top-K"):
                k_val = st.slider("K", 3, 20, 10)
                if mart_choice == "D_h":
                    df_k = top_k(
                        mmf.conn,
                        "D_h",
                        order_by="cancellations",
                        k=k_val,
                        dimensions=["customer_city", "product_category"],
                        aggregations={
                            "orders": "COUNT(*)",
                            "cancellations": "SUM(CAST(is_cancellation AS INTEGER))",
                            "avg_csat": "ROUND(AVG(csat_score), 2)",
                        },
                        filters=filters,
                    )
                elif mart_choice == "D_k":
                    df_k = top_k(
                        mmf.conn,
                        "D_k",
                        order_by="total_spending",
                        k=k_val,
                        dimensions=["customer_id", "age", "education_level", "total_spending", "cancellation_rate"],
                        filters=filters,
                    )
                else:
                    df_k = top_k(
                        mmf.conn,
                        "D_w",
                        order_by="response_delay_min",
                        k=k_val,
                        dimensions=["order_id", "region", "product_category", "delay_severity", "response_delay_min", "csat_score"],
                        filters=filters,
                    )
                st.dataframe(df_k, width="stretch")

            elif operator.startswith("Roll-up"):
                hier_options = (
                    ["geography", "time", "product"]
                    if mart_choice == "D_h"
                    else (["demographics"] if mart_choice == "D_k" else ["geography", "delay"])
                )
                h_name = st.selectbox("Hierarchy", hier_options)
                hierarchy = HIERARCHIES[h_name]
                nav_mode = st.radio("Operation", ["Drill-down (U)", "Roll-up (R)"], horizontal=True)
                level = st.slider(
                    f"Starting level in {hierarchy}",
                    0,
                    len(hierarchy) - 1,
                    0 if nav_mode.startswith("Drill") else len(hierarchy) - 1,
                )
                aggs = (
                    {
                        "records": "COUNT(*)",
                        "cancel_rate": "ROUND(AVG(CAST(is_cancellation AS DOUBLE)), 4)",
                    }
                    if mart_choice != "D_k"
                    else {
                        "customers": "COUNT(*)",
                        "avg_spending": "ROUND(AVG(total_spending), 2)",
                        "avg_cancel_rate": "ROUND(AVG(cancellation_rate), 4)",
                    }
                )
                if nav_mode.startswith("Drill"):
                    df_nav = drill_down(mmf.conn, mart_choice, hierarchy, level, aggs, filters=filters)
                else:
                    df_nav = roll_up(
                        mmf.conn,
                        mart_choice,
                        hierarchy,
                        level,
                        aggs,
                        filters=filters,
                        include_rollup_totals=True,
                    )
                st.dataframe(df_nav, width="stretch")

            elif operator.startswith("Pivot"):
                if mart_choice == "D_h":
                    df_p = pivot(
                        mmf.conn,
                        "D_h",
                        index_dim="product_category",
                        pivot_dim="region",
                        measure_expr="ROUND(AVG(CAST(is_cancellation AS DOUBLE)) * 100, 1)",
                        filters=filters,
                    )
                    st.caption("Cancellation Rate (%) — Product Category × Region")
                elif mart_choice == "D_k":
                    df_p = pivot(
                        mmf.conn,
                        "D_k",
                        index_dim="education_level",
                        pivot_dim="age_group",
                        measure_expr="ROUND(AVG(cancellation_rate) * 100, 1)",
                        filters=filters,
                    )
                    st.caption("Mean Customer Cancellation Rate (%) — Education × Age Group")
                else:
                    df_p = pivot(
                        mmf.conn,
                        "D_w",
                        index_dim="region",
                        pivot_dim="delay_severity",
                        measure_expr="COUNT(*)",
                        filters=filters,
                    )
                    st.caption("Delayed Order Volume — Region × Delay Severity")
                st.dataframe(df_p, width="stretch")

            else:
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
                mc1, mc2 = st.columns(2)
                mc1.metric(
                    "Transform-then-Join Input Cardinality",
                    f"{t_join.left_input_rows:,} × {t_join.right_input_rows:,}",
                    delta=f"Output: {t_join.output_rows:,} rows",
                )
                mc2.metric(
                    "Join-then-Transform Input Cardinality",
                    f"{j_trans.left_input_rows:,} × {j_trans.right_input_rows:,}",
                    delta=f"Output: {j_trans.output_rows:,} rows",
                )
                st.dataframe(t_join.dataframe.head(50), width="stretch")

    # ==================================================================
    # TAB 2: KDT Workflow & Mining Rules
    # ==================================================================
    with tab_kdt:
        st.subheader("Case Study 1 KDT Workflow (Figure 9) & Mining Rule R_p")

        rp = kdt_result.rp_evaluation
        if rp.passed:
            st.success(f"**Mining Rule R_p = TRUE** — {rp.summary}")
        else:
            st.warning(f"**Mining Rule R_p = FALSE** — {rp.summary}")

        dag_fig = build_kdt_dag_figure(kdt_result)
        st.plotly_chart(dag_fig, width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Regional Return & Cancellation Density (R_p Evidence)")
            rp_df = pd.DataFrame(
                [{"region": r, "density": v} for r, v in rp.breakdown.items()]
            )
            fig_rp = px.bar(
                rp_df,
                x="region",
                y="density",
                text_auto=".1%",
                title="Combined Return + Cancellation Rate by Region vs R_p Threshold",
            )
            fig_rp.add_hline(
                y=rp.threshold,
                line_dash="dash",
                line_color="#DC2626",
                annotation_text=f"R_p threshold ({rp.threshold:.0%})",
            )
            st.plotly_chart(fig_rp, width="stretch")

        with c_right:
            st.markdown("#### Node Execution Trace")
            trace_rows = []
            for nid in kdt_result.execution_order:
                ndata = kdt_result.graph.nodes[nid]
                status = kdt_result.context.node_statuses[nid].value
                metrics = kdt_result.context.node_metrics.get(nid, {})
                metric_summary = ", ".join(
                    f"{k}={v}" for k, v in metrics.items() if k not in ("breakdown", "status")
                )
                trace_rows.append(
                    {
                        "Node": nid,
                        "Branch": ndata["branch"],
                        "Type": ndata["node_type"],
                        "Status": status,
                        "Metrics": metric_summary,
                    }
                )
            st.dataframe(pd.DataFrame(trace_rows), width="stretch", height=340)

        if rp.passed and "Intersect_Of_Og" in kdt_result.context.artifacts:
            st.markdown("#### Upper Branch Intersection Output: O_f ∩ O_g (Weekend Delayed Orders Matching Mined Patterns)")
            inter = kdt_result.context.artifacts["Intersect_Of_Og"]
            m_info = kdt_result.context.node_metrics["Intersect_Of_Og"]
            ic1, ic2, ic3 = st.columns(3)
            ic1.metric("Weekend Delayed Orders (O_f)", f"{m_info['of_rows']:,}")
            ic2.metric("Orders Matched by O_g (O_f ∩ O_g)", f"{m_info['matched_of_rows']:,}", delta=f"{m_info['coverage_ratio']:.1%} coverage")
            ic3.metric("Revenue at Risk (O_f ∩ O_g)", f"{m_info['total_revenue_at_risk']:,.0f}")
            st.dataframe(inter["records"].head(50), width="stretch")

    # ==================================================================
    # TAB 3: KVDM Knowledge Explorer
    # ==================================================================
    with tab_kvdm:
        st.subheader("KVDM Cube (L) — Ensembled Cross-Branch Knowledge Explorer")

        kvdm = kdt_result.kvdm
        rules_all = kvdm.rules_df
        if rules_all.empty:
            st.info(
                "No rules met the current min_support / min_confidence thresholds. "
                "Lower Apriori thresholds in the sidebar to inspect discovered patterns."
            )
        else:
            f1, f2, f3, f4 = st.columns(4)
            branches = ["All"] + sorted(rules_all["branch"].unique().tolist())
            partitions = ["All"] + sorted(rules_all["partition"].unique().tolist())
            sel_branch = f1.selectbox("Filter Branch", branches)
            sel_part = f2.selectbox("Filter Partition", partitions)
            min_lift_filter = f3.slider("Min Lift", 1.0, float(max(2.0, rules_all["lift"].max())), 1.0, 0.05)
            sort_metric = f4.selectbox("Rank By", ["interest_score", "lift", "confidence", "support"])

            filtered = kvdm.slice_dice(
                branch=sel_branch,
                partition=sel_part,
                min_lift=min_lift_filter,
                order_by=sort_metric,
            )

            col_sc, col_br = st.columns([3, 2])
            with col_sc:
                fig_scatter = px.scatter(
                    filtered,
                    x="support",
                    y="confidence",
                    size="lift",
                    color="partition",
                    hover_data=["rule_text", "lift", "matched_records", "interest_score"],
                    title="Support vs Confidence (Bubble Size = Lift)",
                )
                st.plotly_chart(fig_scatter, width="stretch")

            with col_br:
                summary_df = kvdm.branch_summary()
                fig_bar = px.bar(
                    summary_df,
                    x="partition",
                    y="avg_lift",
                    color="branch",
                    text_auto=".2f",
                    title="Average Lift Across KDT Partitions",
                )
                fig_bar.update_layout(xaxis_tickangle=-18)
                st.plotly_chart(fig_bar, width="stretch")

            st.markdown("#### Extracted Business Insights")
            for idx, ins in enumerate(kdt_result.insights, start=1):
                st.markdown(
                    f"**{idx}. [{ins['branch']} · {ins['partition']}]** `{ins['rule_text']}`  \n"
                    f"Support: `{ins['support']:.3f}` · Confidence: `{ins['confidence']:.1%}` · "
                    f"Lift: `{ins['lift']:.2f}` — *{ins['recommendation']}*"
                )

            st.markdown("#### Filterable KVDM Rule Cube")
            display_cols = [
                "rule_id",
                "branch",
                "partition",
                "rule_text",
                "support",
                "confidence",
                "lift",
                "matched_records",
                "interest_score",
            ]
            st.dataframe(filtered[display_cols], width="stretch")
            st.download_button(
                "Download KVDM Rules (CSV)",
                data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="kvdm_rules_case_study_1.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
