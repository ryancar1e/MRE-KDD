"""Multidimensional Mapping Function (MMF) for MRE-KDD+.

Maps the operational e-commerce customer service dataset (Kaggle 20-column schema)
into three subject-oriented DuckDB OLAP data marts:
  - D_h: Product & order information mart
  - D_k: Customer demographics & spending information mart
  - D_w: Delayed orders mart (delivery/response delays)
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

from mre_kdd.data.loader import EDUCATION_LEVELS, map_city_to_region


@dataclass(frozen=True)
class MartSummary:
    """Summary metadata for a DuckDB data mart."""

    name: str
    description: str
    row_count: int
    columns: list[str]


def _extract_customer_id(order_id: object, unique_id: object) -> str:
    """Derive a stable customer identifier from Order id or Unique id."""
    if isinstance(order_id, str):
        match = re.match(r"^ORD-(\d{6})-\d+$", order_id.strip())
        if match:
            return f"CUST-{match.group(1)}"
        if order_id.strip():
            # Deterministic bucket across ~4,000 customers for external Kaggle CSVs
            h = int(hashlib.md5(order_id.strip().encode("utf-8")).hexdigest()[:8], 16)
            return f"CUST-{(h % 4000) + 1:06d}"
    fallback = str(unique_id) if unique_id is not None else "0"
    h = int(hashlib.md5(fallback.encode("utf-8")).hexdigest()[:8], 16)
    return f"CUST-{(h % 4000) + 1:06d}"


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    """Robustly parse Kaggle DD/MM/YYYY HH:MM or ISO datetime columns."""
    parsed = pd.to_datetime(series, format="%d/%m/%Y %H:%M", errors="coerce")
    if parsed.isna().mean() > 0.3:
        parsed_alt = pd.to_datetime(series, dayfirst=True, errors="coerce")
        parsed = parsed.fillna(parsed_alt)
    return parsed


def _derive_deterministic_demographics(customer_ids: pd.Series) -> pd.DataFrame:
    """Deterministically synthesize age & education when raw CSV lacks them."""
    unique_cids = pd.Index(customer_ids.unique())
    ages = []
    edus = []
    for cid in unique_cids:
        digest = int(hashlib.sha256(str(cid).encode("utf-8")).hexdigest()[:12], 16)
        age = 19 + (digest % 49)  # 19..67
        edu_idx = (digest >> 8) % len(EDUCATION_LEVELS)
        ages.append(age)
        edus.append(EDUCATION_LEVELS[edu_idx])
    return pd.DataFrame(
        {
            "customer_id": unique_cids,
            "age": ages,
            "education_level": edus,
        }
    )


class MultidimensionalMappingFunction:
    """Implements MRE-KDD+ MMF: transforms raw operational records into
    subject-oriented DuckDB data marts D_h, D_k, and D_w.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        response_delay_threshold_min: float = 90.0,
        delivery_delay_threshold_days: float = 3.0,
    ) -> None:
        self.db_path = db_path
        self.response_delay_threshold_min = response_delay_threshold_min
        self.delivery_delay_threshold_days = delivery_delay_threshold_days
        self.conn: duckdb.DuckDBPyConnection = duckdb.connect(db_path)
        self._built = False

    def build_marts(self, raw_df: pd.DataFrame) -> dict[str, MartSummary]:
        """Populate DuckDB tables D_h, D_k, and D_w from raw operational DataFrame."""
        df = raw_df.copy()

        # Parse core temporal columns cleanly
        order_dt = _parse_datetime_series(df["Order date time"])
        reported_dt = _parse_datetime_series(df["Issue reported at"])
        responded_dt = _parse_datetime_series(df["Issue responded"])

        # Fallback timestamps if rows have missing order_date_time (common in raw Kaggle CSV)
        order_dt = order_dt.fillna(reported_dt).fillna(pd.Timestamp("2024-06-15 12:00:00"))
        reported_dt = reported_dt.fillna(order_dt + pd.Timedelta(hours=24))
        responded_dt = responded_dt.fillna(reported_dt + pd.Timedelta(minutes=45))

        response_delay_min = (
            (responded_dt - reported_dt).dt.total_seconds().div(60.0).clip(lower=0.0).fillna(30.0)
        )
        delivery_delay_days = (
            (reported_dt - order_dt).dt.total_seconds().div(86400.0).clip(lower=0.0).fillna(1.0)
        )

        # Normalize key text & numeric fields
        customer_city = df["Customer city"].fillna("Unknown").astype(str).str.strip()
        customer_city = customer_city.replace({"": "Unknown", "nan": "Unknown"})
        region = customer_city.map(map_city_to_region)

        product_category = df["Product category"].fillna("General").astype(str).str.strip()
        product_category = product_category.replace({"": "General", "nan": "General"})

        category = df["Category"].fillna("Order Related").astype(str).str.strip()
        sub_category = df["Sub-category"].fillna("General Enquiry").astype(str).str.strip()
        channel_name = df["Channel name"].fillna("Inbound").astype(str).str.strip()
        agent_shift = df["Agent Shift"].fillna("Morning").astype(str).str.strip()
        tenure_bucket = df["Tenure Bucket"].fillna("31-60").astype(str).str.strip()

        item_price = pd.to_numeric(df["Item price"], errors="coerce")
        median_price = float(item_price.median()) if item_price.notna().any() else 2500.0
        item_price = item_price.fillna(median_price).clip(lower=50.0)

        handling_time = pd.to_numeric(df["Connected handling time"], errors="coerce").fillna(360.0).clip(lower=10.0)
        csat_score = pd.to_numeric(df["CSAT Score"], errors="coerce").fillna(3).clip(1, 5).round().astype(int)

        order_id = df["Order id"].fillna(df["Unique id"]).astype(str).str.strip()
        unique_id = df["Unique id"].astype(str).str.strip()
        customer_id = pd.Series(
            [_extract_customer_id(o, u) for o, u in zip(order_id, unique_id)],
            index=df.index,
        )

        # Behavioral flags aligned with Case Study 1 CSP domain
        cat_lower = category.str.lower()
        sub_lower = sub_category.str.lower()
        is_return = (cat_lower.str.contains("return") | sub_lower.str.contains("return|reverse pickup|damaged|wrong item")).astype(bool)
        is_cancellation = (cat_lower.str.contains("cancel") | sub_lower.str.contains("cancel")).astype(bool)
        is_complaint = (
            (csat_score <= 2)
            | cat_lower.str.contains("feedback|refund")
            | sub_lower.str.contains("unprofessional|damaged|delayed")
        ).astype(bool)

        # Discretized categorical tiers for OLAP & Apriori mining
        price_tier = pd.cut(
            item_price,
            bins=[-1.0, 2000.0, 8000.0, 20000.0, float("inf")],
            labels=["Low(<2k)", "Mid(2k-8k)", "High(8k-20k)", "Premium(>20k)"],
        ).astype(str)

        csat_band = np.where(csat_score <= 2, "Low(1-2)", np.where(csat_score == 3, "Medium(3)", "High(4-5)"))

        # Order history frequency per customer
        order_counts = customer_id.map(customer_id.value_counts()).astype(int)
        order_history_band = pd.cut(
            order_counts,
            bins=[0, 2, 5, 10, 100000],
            labels=["New(1-2)", "Repeat(3-5)", "Frequent(6-10)", "VIP(>10)"],
        ).astype(str)

        day_of_week = order_dt.dt.day_name()
        is_weekend = (order_dt.dt.day_of_week >= 5).astype(bool)

        # ------------------------------------------------------------------
        # 1. Build D_h (Product & Order Info Data Mart)
        # ------------------------------------------------------------------
        d_h_df = pd.DataFrame(
            {
                "unique_id": unique_id,
                "order_id": order_id,
                "customer_id": customer_id,
                "product_category": product_category,
                "region": region,
                "customer_city": customer_city,
                "order_date": order_dt.dt.date,
                "order_year": order_dt.dt.year.astype(int),
                "order_quarter": ("Q" + order_dt.dt.quarter.astype(str)),
                "order_month": order_dt.dt.strftime("%Y-%m"),
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "item_price": item_price.round(2),
                "price_tier": price_tier,
                "category": category,
                "sub_category": sub_category,
                "channel_name": channel_name,
                "is_return": is_return,
                "is_cancellation": is_cancellation,
                "is_complaint": is_complaint,
                "csat_score": csat_score,
                "csat_band": csat_band,
                "handling_time_sec": handling_time.round(1),
                "agent_shift": agent_shift,
                "tenure_bucket": tenure_bucket,
                "order_history_count": order_counts,
                "order_history_band": order_history_band,
            }
        )

        # ------------------------------------------------------------------
        # 2. Build D_k (Customer Demographics & Spending Mart)
        # ------------------------------------------------------------------
        if "customer_profiles" in raw_df.attrs and isinstance(raw_df.attrs["customer_profiles"], pd.DataFrame):
            profiles = raw_df.attrs["customer_profiles"][["customer_id", "age", "education_level"]].drop_duplicates("customer_id")
        else:
            profiles = _derive_deterministic_demographics(customer_id)

        cust_agg = (
            d_h_df.groupby("customer_id", as_index=False)
            .agg(
                region=("region", lambda s: s.mode().iloc[0]),
                customer_city=("customer_city", lambda s: s.mode().iloc[0]),
                total_orders=("order_id", "count"),
                cancelled_orders=("is_cancellation", "sum"),
                returned_orders=("is_return", "sum"),
                total_spending=("item_price", "sum"),
                avg_csat=("csat_score", "mean"),
                preferred_channel=("channel_name", lambda s: s.mode().iloc[0]),
            )
        )
        cust_agg["cancelled_orders"] = cust_agg["cancelled_orders"].astype(int)
        cust_agg["returned_orders"] = cust_agg["returned_orders"].astype(int)
        cust_agg["total_spending"] = cust_agg["total_spending"].round(2)
        cust_agg["avg_csat"] = cust_agg["avg_csat"].round(2)
        cust_agg["cancellation_rate"] = (
            cust_agg["cancelled_orders"] / cust_agg["total_orders"].clip(lower=1)
        ).round(4)

        d_k_df = cust_agg.merge(profiles, on="customer_id", how="left")
        # Ensure no missing demographics even for edge-case IDs
        if d_k_df["age"].isna().any():
            fallback_demo = _derive_deterministic_demographics(d_k_df.loc[d_k_df["age"].isna(), "customer_id"])
            demo_map_age = dict(zip(fallback_demo["customer_id"], fallback_demo["age"]))
            demo_map_edu = dict(zip(fallback_demo["customer_id"], fallback_demo["education_level"]))
            d_k_df["age"] = d_k_df["age"].fillna(d_k_df["customer_id"].map(demo_map_age))
            d_k_df["education_level"] = d_k_df["education_level"].fillna(
                d_k_df["customer_id"].map(demo_map_edu)
            )
        d_k_df["age"] = d_k_df["age"].astype(int)
        d_k_df["age_group"] = np.where(d_k_df["age"] > 40, "Age>40", "Age<=40")
        d_k_df["age_band"] = pd.cut(
            d_k_df["age"],
            bins=[0, 25, 35, 40, 50, 120],
            labels=["18-25", "26-35", "36-40", "41-50", "51+"],
        ).astype(str)

        # Quantile-resilient spending & cancellation bands for Lower Branch Apriori
        q33 = float(d_k_df["total_spending"].quantile(0.33))
        q67 = float(d_k_df["total_spending"].quantile(0.67))
        if q33 == q67:
            q33, q67 = 15000.0, 50000.0
        d_k_df["spending_tier"] = np.where(
            d_k_df["total_spending"] >= q67,
            "High_Spend",
            np.where(d_k_df["total_spending"] >= q33, "Mid_Spend", "Low_Spend"),
        )
        d_k_df["cancellation_band"] = np.where(
            d_k_df["cancellation_rate"] >= 0.30,
            "High_Cancel",
            np.where(d_k_df["cancellation_rate"] > 0.0, "Moderate_Cancel", "No_Cancel"),
        )

        # ------------------------------------------------------------------
        # 3. Build D_w (Delayed Orders Mart)
        # ------------------------------------------------------------------
        is_delayed = (
            (response_delay_min >= self.response_delay_threshold_min)
            | (delivery_delay_days >= self.delivery_delay_threshold_days)
            | sub_lower.str.contains("delay")
        )
        delay_severity = np.where(
            (response_delay_min >= 360) | (delivery_delay_days >= 6.0),
            "Critical",
            np.where(
                (response_delay_min >= 180) | (delivery_delay_days >= 4.0),
                "Severe",
                "Moderate",
            ),
        )
        delay_reason = np.where(
            sub_lower.str.contains("delay") & (response_delay_min >= self.response_delay_threshold_min),
            "Carrier+Support Delay",
            np.where(
                delivery_delay_days >= self.delivery_delay_threshold_days,
                "Delivery Transit Delay",
                "Support Response SLA Breach",
            ),
        )

        d_w_full = pd.DataFrame(
            {
                "order_id": order_id,
                "unique_id": unique_id,
                "customer_id": customer_id,
                "product_category": product_category,
                "region": region,
                "customer_city": customer_city,
                "order_date": order_dt.dt.date,
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "response_delay_min": response_delay_min.round(1),
                "delivery_delay_days": delivery_delay_days.round(2),
                "delay_severity": delay_severity,
                "delay_reason": delay_reason,
                "item_price": item_price.round(2),
                "price_tier": price_tier,
                "is_cancellation": is_cancellation,
                "csat_score": csat_score,
                "csat_band": csat_band,
            }
        )
        d_w_df = d_w_full.loc[is_delayed].reset_index(drop=True)

        # Persist all 3 subject-oriented marts into DuckDB
        self.conn.register("_tmp_dh", d_h_df)
        self.conn.register("_tmp_dk", d_k_df)
        self.conn.register("_tmp_dw", d_w_df)
        self.conn.execute("CREATE OR REPLACE TABLE D_h AS SELECT * FROM _tmp_dh")
        self.conn.execute("CREATE OR REPLACE TABLE D_k AS SELECT * FROM _tmp_dk")
        self.conn.execute("CREATE OR REPLACE TABLE D_w AS SELECT * FROM _tmp_dw")
        self.conn.unregister("_tmp_dh")
        self.conn.unregister("_tmp_dk")
        self.conn.unregister("_tmp_dw")
        self._built = True

        return self.get_summaries()

    def get_summaries(self) -> dict[str, MartSummary]:
        """Return row counts and column metadata for D_h, D_k, and D_w."""
        descriptions = {
            "D_h": "Product & Order Info Mart (categories, regions, order history, pricing, returns, cancellations, complaints, CSAT)",
            "D_k": "Customer Info Mart (total spending, cancellation rate, age groups, education levels)",
            "D_w": "Delayed Orders Mart (orders with delivery transit or support response delays)",
        }
        summaries: dict[str, MartSummary] = {}
        for mart, desc in descriptions.items():
            count = int(self.conn.execute(f"SELECT COUNT(*) FROM {mart}").fetchone()[0])
            cols = [row[0] for row in self.conn.execute(f"DESCRIBE {mart}").fetchall()]
            summaries[mart] = MartSummary(
                name=mart,
                description=desc,
                row_count=count,
                columns=cols,
            )
        return summaries

    def query(self, sql: str) -> pd.DataFrame:
        """Execute an arbitrary DuckDB SQL query against the data marts."""
        return self.conn.execute(sql).df()

    def close(self) -> None:
        """Close the DuckDB connection cleanly."""
        self.conn.close()
