"""Unit tests for dataset loader, MMF data marts, all 6 MCF operators, and MCFE join variants."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mre_kdd.data.loader import KAGGLE_SCHEMA_COLUMNS, load_ecommerce_csp_dataset
from mre_kdd.olap.mcf import (
    HIERARCHIES,
    drill_down,
    pivot,
    range_aggregate,
    roll_up,
    top_k,
    view_extraction,
)
from mre_kdd.olap.mcfe import (
    intersect_view_with_rules,
    join_then_transform,
    partition_view,
    transform_then_join,
)
from mre_kdd.olap.mmf import MultidimensionalMappingFunction


@pytest.fixture(scope="module")
def warehouse():
    raw_df, _ = load_ecommerce_csp_dataset(n_synthetic_rows=3000, seed=7)
    mmf = MultidimensionalMappingFunction(db_path=":memory:")
    summaries = mmf.build_marts(raw_df)
    yield raw_df, mmf, summaries
    mmf.close()


def test_loader_schema_and_csv_roundtrip(tmp_path: Path):
    df, label = load_ecommerce_csp_dataset(n_synthetic_rows=200, seed=11)
    assert list(df.columns) == KAGGLE_SCHEMA_COLUMNS
    assert len(df) == 200
    assert "Synthetic" in label

    csv_file = tmp_path / "kaggle_csp_sample.csv"
    df.to_csv(csv_file, index=False)

    reloaded, csv_label = load_ecommerce_csp_dataset(csv_path=csv_file)
    assert list(reloaded.columns) == KAGGLE_SCHEMA_COLUMNS
    assert len(reloaded) == 200
    assert "CSV" in csv_label


def test_mmf_builds_three_subject_marts(warehouse):
    raw_df, mmf, summaries = warehouse
    assert set(summaries.keys()) == {"D_h", "D_k", "D_w"}
    assert summaries["D_h"].row_count == len(raw_df)
    assert summaries["D_k"].row_count > 0
    assert 0 < summaries["D_w"].row_count <= summaries["D_h"].row_count
    assert {"product_category", "region", "is_return", "is_cancellation", "csat_score"}.issubset(
        summaries["D_h"].columns
    )
    assert {"total_spending", "cancellation_rate", "age_group", "education_level"}.issubset(
        summaries["D_k"].columns
    )
    assert {"delay_severity", "response_delay_min", "delivery_delay_days"}.issubset(
        summaries["D_w"].columns
    )


def test_mcf_all_six_operators(warehouse):
    _, mmf, _ = warehouse
    conn = mmf.conn

    # 1. View Extraction (V)
    df_v = view_extraction(
        conn,
        source="D_h",
        dimensions=["order_id", "region", "product_category"],
        measures=["item_price", "is_cancellation"],
        filters={"region": "West"},
    )
    assert not df_v.empty
    assert set(df_v["region"].unique()) == {"West"}
    assert list(df_v.columns) == ["order_id", "region", "product_category", "item_price", "is_cancellation"]

    # 2. Range Aggregate (Q)
    df_q = range_aggregate(
        conn,
        source="D_h",
        dimensions=["region"],
        aggregations={"orders": "COUNT(*)", "avg_price": "AVG(item_price)"},
        range_filters={"item_price": (1000.0, 25000.0)},
    )
    assert not df_q.empty
    assert (df_q["avg_price"] >= 1000.0).all()
    assert (df_q["avg_price"] <= 25000.0).all()

    # 3. Top-K (K)
    df_k = top_k(
        conn,
        source="D_h",
        order_by="orders",
        k=3,
        dimensions=["product_category"],
        aggregations={"orders": "COUNT(*)"},
    )
    assert len(df_k) == 3
    assert df_k["orders"].is_monotonic_decreasing

    # 4. Drill-down (U): geography region -> customer_city
    df_u = drill_down(
        conn,
        source="D_h",
        hierarchy=HIERARCHIES["geography"],
        current_level=0,
        aggregations={"orders": "COUNT(*)"},
    )
    assert {"region", "customer_city", "orders"}.issubset(df_u.columns)
    assert len(df_u) > df_u["region"].nunique()

    # 5. Roll-up (R): geography customer_city -> region (and with ROLLUP totals)
    df_r = roll_up(
        conn,
        source="D_h",
        hierarchy=HIERARCHIES["geography"],
        current_level=1,
        aggregations={"orders": "COUNT(*)"},
        include_rollup_totals=True,
    )
    assert "region" in df_r.columns
    assert "customer_city" not in df_r.columns
    assert df_r["region"].isna().any()  # Grand total row from GROUP BY ROLLUP

    # 6. Pivot (P): product_category x region
    df_p = pivot(
        conn,
        source="D_h",
        index_dim="product_category",
        pivot_dim="region",
        measure_expr="COUNT(*)",
    )
    assert "product_category" in df_p.columns
    assert "West" in df_p.columns and "North" in df_p.columns
    assert len(df_p) >= 5


def test_mcfe_join_variants_consistency(warehouse):
    _, mmf, _ = warehouse
    conn = mmf.conn

    res_t_then_j = transform_then_join(
        conn,
        left_source="D_h",
        right_source="D_w",
        join_keys=["order_id"],
        left_filters={"is_weekend": True, "is_cancellation": True},
        right_filters={"delay_severity": ["Severe", "Critical"]},
        left_select=["product_category", "region"],
        right_select=["delay_severity", "response_delay_min"],
    )
    res_j_then_t = join_then_transform(
        conn,
        left_source="D_h",
        right_source="D_w",
        join_keys=["order_id"],
        post_filters={
            "is_weekend": True,
            "is_cancellation": True,
            "delay_severity": ["Severe", "Critical"],
        },
        dimensions=["order_id", "product_category", "region", "delay_severity", "response_delay_min"],
    )

    assert res_t_then_j.strategy == "transform_then_join"
    assert res_j_then_t.strategy == "join_then_transform"
    # Both join variants must return the exact same matching order_ids
    assert res_t_then_j.output_rows == res_j_then_t.output_rows
    assert set(res_t_then_j.dataframe["order_id"]) == set(res_j_then_t.dataframe["order_id"])
    # Transform-then-join reduces input rows fed into the join operator
    assert res_t_then_j.left_input_rows < res_j_then_t.left_input_rows


def test_partition_and_intersection():
    df = pd.DataFrame(
        {
            "order_id": ["O1", "O2", "O3", "O4"],
            "is_weekend": [True, False, True, False],
            "region": ["West", "North", "West", "South"],
            "delay_severity": ["Critical", "Moderate", "Critical", "Severe"],
            "item_price": [20000.0, 1500.0, 18000.0, 5000.0],
        }
    )
    part = partition_view(df, lambda d: d["is_weekend"], "is_weekend")
    assert part.positive_count == 2
    assert part.negative_count == 2

    rules = pd.DataFrame(
        {
            "antecedents": [("region=West",), ("region=East",)],
            "consequents": [("delay_severity=Critical",), ("delay_severity=Severe",)],
            "support": [0.5, 0.1],
            "confidence": [1.0, 0.5],
            "lift": [2.0, 1.0],
        }
    )
    matched_recs, matched_rules = intersect_view_with_rules(part.positive, rules)
    assert len(matched_recs) == 2
    assert len(matched_rules) == 1
    assert matched_rules.iloc[0]["matched_records"] == 2
    assert matched_rules.iloc[0]["revenue_at_risk"] == 38000.0
