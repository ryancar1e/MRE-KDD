"""Tests for MEF ensembling, KVDM OLAP querying, and end-to-end Case Study 1 execution."""

from __future__ import annotations

from mre_kdd.data.loader import load_ecommerce_csp_dataset
from mre_kdd.engine.kdt import run_case_study_1
from mre_kdd.olap.mmf import MultidimensionalMappingFunction


def test_mef_and_kvdm_end_to_end():
    raw_df, _ = load_ecommerce_csp_dataset(n_synthetic_rows=4500, seed=42)
    mmf = MultidimensionalMappingFunction(db_path=":memory:")
    mmf.build_marts(raw_df)

    res = run_case_study_1(
        conn=mmf.conn,
        rp_threshold=0.25,
        min_support=0.05,
        min_confidence=0.30,
    )
    kvdm = res.kvdm
    rules = kvdm.rules_df

    assert not rules.empty
    # Must contain merged rules from BOTH Upper Branch and Lower Branch
    branches = set(rules["branch"].unique())
    assert "Upper Branch" in branches
    assert "Lower Branch" in branches

    # Lower branch should include both age partitions (>40 and <=40)
    partitions = set(rules["partition"].unique())
    assert any("Age > 40" in p for p in partitions)
    assert any("Age <= 40" in p for p in partitions)

    # KVDM OLAP slice & dice
    upper_only = kvdm.slice_dice(branch="Upper Branch", min_lift=1.0, order_by="lift", limit=5)
    assert not upper_only.empty
    assert set(upper_only["branch"].unique()) == {"Upper Branch"}
    assert upper_only["lift"].is_monotonic_decreasing

    # KVDM roll-up
    summary = kvdm.branch_summary()
    assert len(summary) >= 3
    assert {"branch", "partition", "rule_count", "avg_lift", "avg_confidence"}.issubset(summary.columns)

    # Business insights generated for both branches
    assert len(res.insights) >= 3
    assert {ins["branch"] for ins in res.insights} == {"Upper Branch", "Lower Branch"}

    mmf.close()
