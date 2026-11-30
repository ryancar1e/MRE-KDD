"""Data ingestion and synthetic generation matching Kaggle eCommerce Customer Service Satisfaction schema."""

from mre_kdd.data.loader import (
    KAGGLE_SCHEMA_COLUMNS,
    CITY_TO_REGION,
    load_ecommerce_csp_dataset,
    generate_synthetic_csp_dataset,
)

__all__ = [
    "KAGGLE_SCHEMA_COLUMNS",
    "CITY_TO_REGION",
    "load_ecommerce_csp_dataset",
    "generate_synthetic_csp_dataset",
]
