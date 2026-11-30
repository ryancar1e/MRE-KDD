"""Unit tests for the KDT directed graph engine and conditional R_p branching."""

from __future__ import annotations

import pytest

from mre_kdd.data.loader import load_ecommerce_csp_dataset
from mre_kdd.engine.kdf import NodeStatus
from mre_kdd.engine.kdt import run_case_study_1
from mre_kdd.olap.mmf import MultidimensionalMappingFunction


@pytest.fixture(scope="module")
def mmf_warehouse():
    raw_df, _ = load_ecommerce_csp_dataset(n_synthetic_rows=4000, seed=42)
    mmf = MultidimensionalMappingFunction(db_path=":memory:")
    mmf.build_marts(raw_df)
    yield mmf
    mmf.close()


def test_kdt_rp_true_path(mmf_warehouse):
    # Low threshold guarantees R_p evaluates TRUE
    res = run_case_study_1(
        conn=mmf_warehouse.conn,
        rp_threshold=0.15,
        min_support=0.05,
        min_confidence=0.30,
        join_strategy="transform_then_join",
    )
    assert res.rp_evaluation.passed is True
    assert res.context.node_statuses["Q_l"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["Join_Of"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["A_g"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["Intersect_Of_Og"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["A_y"] == NodeStatus.SKIPPED
    # Lower branch executes unconditionally
    assert res.context.node_statuses["Q_s"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["A_s_pos"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["A_s_neg"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["MEF"] == NodeStatus.EXECUTED

    inter = res.context.artifacts["Intersect_Of_Og"]
    assert not inter["records"].empty
    assert not inter["rules"].empty
    assert res.kvdm.row_count() > 0


def test_kdt_rp_false_path(mmf_warehouse):
    # High threshold guarantees R_p evaluates FALSE
    res = run_case_study_1(
        conn=mmf_warehouse.conn,
        rp_threshold=0.95,
        min_support=0.05,
        min_confidence=0.25,
        join_strategy="join_then_transform",
    )
    assert res.rp_evaluation.passed is False
    assert res.context.node_statuses["A_y"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["Q_l"] == NodeStatus.SKIPPED
    assert res.context.node_statuses["Join_Of"] == NodeStatus.SKIPPED
    assert res.context.node_statuses["A_g"] == NodeStatus.SKIPPED
    assert res.context.node_statuses["Intersect_Of_Og"] == NodeStatus.SKIPPED
    # Lower branch & MEF still execute
    assert res.context.node_statuses["Combine_Lower"] == NodeStatus.EXECUTED
    assert res.context.node_statuses["MEF"] == NodeStatus.EXECUTED
    assert res.kvdm.row_count() > 0
