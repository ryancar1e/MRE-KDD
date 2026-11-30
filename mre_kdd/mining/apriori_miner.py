"""Standardized Apriori association rule miner built on MLxtend.

Encodes multidimensional OLAP view records into transactional `attribute=value`
one-hot baskets, executes MLxtend `apriori` + `association_rules`, and returns
standardized rule DataFrames with support, confidence, lift, leverage, and conviction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

STANDARD_RULE_COLUMNS = [
    "antecedents",
    "consequents",
    "antecedent_str",
    "consequent_str",
    "antecedent_attrs",
    "consequent_attrs",
    "primary_antecedent_attr",
    "primary_consequent_attr",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "rule_length",
    "rule_text",
]


@dataclass
class MiningResult:
    """Standardized output returned by AprioriMiner."""

    algorithm_id: str
    input_rows: int
    frequent_itemsets: pd.DataFrame
    rules: pd.DataFrame
    min_support: float
    min_confidence: float
    features_used: list[str]


def _extract_attrs(itemset: frozenset[str]) -> list[str]:
    attrs = []
    for item in sorted(itemset):
        attr = item.split("=", 1)[0] if "=" in item else item
        if attr not in attrs:
            attrs.append(attr)
    return attrs


class AprioriMiner:
    """Standardized Apriori wrapper for MRE-KDD+ mining nodes (e.g., A_y, A_g, A_s)."""

    def __init__(
        self,
        min_support: float = 0.05,
        min_confidence: float = 0.30,
        min_lift: float = 1.0,
        max_len: int = 3,
    ) -> None:
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.max_len = max_len

    def _encode_transactions(
        self,
        df: pd.DataFrame,
        feature_columns: Sequence[str],
    ) -> pd.DataFrame:
        """One-hot encode selected categorical columns into boolean `col=val` columns."""
        valid_cols = [c for c in feature_columns if c in df.columns]
        if not valid_cols or df.empty:
            return pd.DataFrame()

        work = df[valid_cols].copy()
        for col in valid_cols:
            work[col] = work[col].fillna("Unknown").astype(str)

        ohe = pd.get_dummies(work, prefix=valid_cols, prefix_sep="=", dtype=bool)
        return ohe

    def mine(
        self,
        df: pd.DataFrame,
        feature_columns: Sequence[str],
        algorithm_id: str = "Apriori",
        min_support: Optional[float] = None,
        min_confidence: Optional[float] = None,
        min_lift: Optional[float] = None,
        max_len: Optional[int] = None,
        consequent_prefixes: Optional[Sequence[str]] = None,
        top_n: Optional[int] = 50,
    ) -> MiningResult:
        """Run Apriori and return standardized frequent itemsets and association rules."""
        sup = self.min_support if min_support is None else min_support
        conf = self.min_confidence if min_confidence is None else min_confidence
        lift_floor = self.min_lift if min_lift is None else min_lift
        mlen = self.max_len if max_len is None else max_len

        valid_cols = [c for c in feature_columns if c in df.columns]
        if df.empty or len(valid_cols) < 2:
            empty_rules = pd.DataFrame(columns=STANDARD_RULE_COLUMNS)
            return MiningResult(
                algorithm_id=algorithm_id,
                input_rows=len(df),
                frequent_itemsets=pd.DataFrame(columns=["support", "itemsets"]),
                rules=empty_rules,
                min_support=sup,
                min_confidence=conf,
                features_used=valid_cols,
            )

        ohe = self._encode_transactions(df, valid_cols)
        if ohe.empty:
            empty_rules = pd.DataFrame(columns=STANDARD_RULE_COLUMNS)
            return MiningResult(
                algorithm_id=algorithm_id,
                input_rows=len(df),
                frequent_itemsets=pd.DataFrame(columns=["support", "itemsets"]),
                rules=empty_rules,
                min_support=sup,
                min_confidence=conf,
                features_used=valid_cols,
            )

        itemsets = apriori(
            ohe,
            min_support=max(0.005, float(sup)),
            use_colnames=True,
            max_len=mlen,
        )
        if itemsets.empty or len(itemsets) < 2:
            empty_rules = pd.DataFrame(columns=STANDARD_RULE_COLUMNS)
            return MiningResult(
                algorithm_id=algorithm_id,
                input_rows=len(df),
                frequent_itemsets=itemsets,
                rules=empty_rules,
                min_support=sup,
                min_confidence=conf,
                features_used=valid_cols,
            )

        raw_rules = association_rules(
            itemsets,
            metric="confidence",
            min_threshold=max(0.01, float(conf)),
        )
        if raw_rules.empty:
            empty_rules = pd.DataFrame(columns=STANDARD_RULE_COLUMNS)
            return MiningResult(
                algorithm_id=algorithm_id,
                input_rows=len(df),
                frequent_itemsets=itemsets,
                rules=empty_rules,
                min_support=sup,
                min_confidence=conf,
                features_used=valid_cols,
            )

        # Filter by lift floor and optional target consequent attribute prefixes
        rules = raw_rules.loc[raw_rules["lift"] >= lift_floor].copy()

        if consequent_prefixes and not rules.empty:
            prefixes = tuple(consequent_prefixes)
            focused = rules.loc[
                rules["consequents"].apply(
                    lambda cs: any(item.startswith(prefixes) for item in cs)
                )
            ]
            # Keep focused rules when present; otherwise retain unfiltered rules so
            # extreme user thresholds don't produce unexpected empty output.
            if not focused.empty:
                rules = focused.copy()

        if rules.empty:
            empty_rules = pd.DataFrame(columns=STANDARD_RULE_COLUMNS)
            return MiningResult(
                algorithm_id=algorithm_id,
                input_rows=len(df),
                frequent_itemsets=itemsets,
                rules=empty_rules,
                min_support=sup,
                min_confidence=conf,
                features_used=valid_cols,
            )

        # Standardize output columns
        rules["antecedents"] = rules["antecedents"].apply(lambda s: tuple(sorted(s)))
        rules["consequents"] = rules["consequents"].apply(lambda s: tuple(sorted(s)))
        rules["antecedent_str"] = rules["antecedents"].apply(lambda s: " & ".join(s))
        rules["consequent_str"] = rules["consequents"].apply(lambda s: " & ".join(s))
        rules["antecedent_attrs"] = rules["antecedents"].apply(lambda s: ", ".join(_extract_attrs(frozenset(s))))
        rules["consequent_attrs"] = rules["consequents"].apply(lambda s: ", ".join(_extract_attrs(frozenset(s))))
        rules["primary_antecedent_attr"] = rules["antecedents"].apply(lambda s: _extract_attrs(frozenset(s))[0])
        rules["primary_consequent_attr"] = rules["consequents"].apply(lambda s: _extract_attrs(frozenset(s))[0])
        rules["rule_length"] = rules["antecedents"].apply(len) + rules["consequents"].apply(len)
        rules["rule_text"] = rules["antecedent_str"] + "  =>  " + rules["consequent_str"]

        # Replace inf conviction cleanly for JSON/DuckDB interoperability
        rules["conviction"] = rules["conviction"].replace([np.inf, -np.inf], np.nan).fillna(9.99)

        for col in ("support", "confidence", "lift", "leverage", "conviction"):
            rules[col] = rules[col].astype(float).round(4)

        rules = (
            rules[STANDARD_RULE_COLUMNS]
            .sort_values(by=["lift", "confidence", "support"], ascending=[False, False, False])
            .reset_index(drop=True)
        )
        if top_n is not None and len(rules) > top_n:
            rules = rules.head(top_n).reset_index(drop=True)

        return MiningResult(
            algorithm_id=algorithm_id,
            input_rows=len(df),
            frequent_itemsets=itemsets,
            rules=rules,
            min_support=sup,
            min_confidence=conf,
            features_used=valid_cols,
        )
