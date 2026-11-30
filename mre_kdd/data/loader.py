"""Dataset loader for Kaggle 'eCommerce Customer Service Satisfaction' CSV
(~85,907 rows, 20 features) with a realistic synthetic fallback generator
preserving the exact 20-column schema and injecting domain-authentic
customer service, cancellation, delay, and demographic patterns.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

KAGGLE_SCHEMA_COLUMNS: list[str] = [
    "Unique id",
    "Channel name",
    "Category",
    "Sub-category",
    "Customer Remarks",
    "Order id",
    "Order date time",
    "Issue reported at",
    "Issue responded",
    "Survey response date",
    "Customer city",
    "Product category",
    "Item price",
    "Connected handling time",
    "Agent name",
    "Supervisor",
    "Manager",
    "Tenure Bucket",
    "Agent Shift",
    "CSAT Score",
]

CITY_TO_REGION: dict[str, str] = {
    "Mumbai": "West",
    "Pune": "West",
    "Ahmedabad": "West",
    "Surat": "West",
    "Delhi": "North",
    "Noida": "North",
    "Gurugram": "North",
    "Jaipur": "North",
    "Lucknow": "North",
    "Chandigarh": "North",
    "Bengaluru": "South",
    "Hyderabad": "South",
    "Chennai": "South",
    "Kochi": "South",
    "Coimbatore": "South",
    "Kolkata": "East",
    "Bhubaneswar": "East",
    "Patna": "East",
    "Guwahati": "East",
    "Indore": "Central",
    "Bhopal": "Central",
    "Nagpur": "Central",
}

PRODUCT_CATEGORIES = [
    "Electronics",
    "LifeStyle",
    "Mobile",
    "Home",
    "Home Appliences",
    "Furniture",
    "Books & General merchandise",
    "GiftCard",
    "Affiliates",
]

INTERACTION_CATEGORIES = [
    "Returns",
    "Order Related",
    "Refund Related",
    "Cancellation",
    "Product Queries",
    "Feedback",
    "Payments related",
    "Offers & Cashback",
    "Shopzilla Related",
]

SUBCATEGORIES_BY_CATEGORY: dict[str, list[str]] = {
    "Returns": ["Reverse Pickup Enquiry", "Return request", "Damaged Product", "Wrong item delivered"],
    "Order Related": ["Delayed", "Order status enquiry", "Installation/demo", "Seller Cancelled Order"],
    "Refund Related": ["Refund Enquiry", "Refund Related Issues", "COD Refund Details"],
    "Cancellation": ["Not Needed", "Delayed Delivery", "Price Mismatch", "Defective Expectation"],
    "Product Queries": ["Product Specific Information", "Warranty", "LifeStyle"],
    "Feedback": ["UnProfessional Behaviour", "Service Quality"],
    "Payments related": ["Online Payment Issues", "Wallet related", "Billing Issues"],
    "Offers & Cashback": ["Affiliate Commission", "Coupon Issues"],
    "Shopzilla Related": ["Account Issues", "App/Website Glitches"],
}

CHANNELS = ["Inbound", "Outcall", "Email"]
TENURE_BUCKETS = ["On Job Training", "0-30", "31-60", "61-90", ">90"]
AGENT_SHIFTS = ["Morning", "Afternoon", "Evening", "Split", "Night"]
EDUCATION_LEVELS = ["High School", "Bachelors", "Masters", "Doctorate"]

REMARKS_POOL = {
    "positive": [
        "Quick resolution and helpful support agent",
        "Issue resolved smoothly, satisfied with service",
        "Good response time and clear explanation",
        "Thank you for processing my request promptly",
    ],
    "neutral": [
        "Took a bit longer than expected but resolved",
        "Average support experience, follow-up needed",
        "Waiting for refund confirmation",
    ],
    "negative": [
        "Order delayed over the weekend with no tracking updates, had to cancel",
        "Item arrived damaged and reverse pickup keeps getting rescheduled",
        "Repeated delays and long wait times on inbound support",
        "Cancelled order due to delivery delay and poor communication",
        "High value electronics delayed and support could not expedite",
    ],
}


def map_city_to_region(city: str) -> str:
    """Deterministically map any customer city string to one of 5 macro regions."""
    if not isinstance(city, str) or not city.strip():
        return "Unknown"
    cleaned = city.strip()
    if cleaned in CITY_TO_REGION:
        return CITY_TO_REGION[cleaned]
    regions = ["North", "South", "East", "West", "Central"]
    digest = int(hashlib.md5(cleaned.lower().encode("utf-8")).hexdigest()[:8], 16)
    return regions[digest % len(regions)]


def generate_synthetic_csp_dataset(
    n_rows: int = 12000,
    seed: int = 42,
    n_customers: Optional[int] = None,
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset matching the exact 20 Kaggle columns.

    Embeds coherent, realistic e-commerce CSP patterns so OLAP cubing and Apriori
    association mining uncover clear, interpretable business insights across both
    KDT branches:
      - Upper branch (R_p = FALSE): weekday cancellations correlated with
        Electronics/Mobile high-price tiers, Inbound channel, and Not Needed /
        Price Mismatch / Delayed Delivery reasons.
      - Upper branch (R_p = TRUE): weekend cancellations heavily co-occurring
        with delivery/response delays in West & North regions for Electronics
        and Home Appliences, resulting in severe CSAT drops (CSAT 1-2).
      - Lower branch (Age > 40): high-spending customers show elevated
        cancellation sensitivity on delayed/high-ticket orders.
      - Lower branch (Age <= 40): younger customers with Bachelors/High School
        education show higher cancellation rates tied to rapid price/delivery
        switching and Email/Inbound escalations.
    """
    rng = np.random.default_rng(seed)
    n_customers = n_customers or max(600, n_rows // 6)

    # 1. Generate latent customer cohort (linked deterministically via Order id hash)
    cust_ids = np.array([f"CUST-{i:06d}" for i in range(1, n_customers + 1)])
    cities = list(CITY_TO_REGION.keys())
    city_weights = np.array([
        0.10, 0.06, 0.05, 0.04,  # West (25%)
        0.10, 0.05, 0.05, 0.04, 0.03, 0.02,  # North (29%)
        0.09, 0.07, 0.06, 0.03, 0.02,  # South (27%)
        0.05, 0.02, 0.02, 0.01,  # East (10%)
        0.04, 0.03, 0.02,  # Central (9%)
    ])
    city_weights = city_weights / city_weights.sum()

    cust_city = rng.choice(cities, size=n_customers, p=city_weights)
    cust_region = np.array([CITY_TO_REGION[c] for c in cust_city])
    cust_age = rng.integers(19, 68, size=n_customers)
    cust_edu = np.where(
        cust_age <= 26,
        rng.choice(EDUCATION_LEVELS, size=n_customers, p=[0.42, 0.48, 0.09, 0.01]),
        np.where(
            cust_age <= 40,
            rng.choice(EDUCATION_LEVELS, size=n_customers, p=[0.20, 0.50, 0.25, 0.05]),
            rng.choice(EDUCATION_LEVELS, size=n_customers, p=[0.12, 0.40, 0.36, 0.12]),
        ),
    )
    # Latent spending propensity correlates positively with age > 40
    cust_spend_factor = np.where(
        cust_age > 40,
        rng.lognormal(mean=0.45, sigma=0.45, size=n_customers),
        rng.lognormal(mean=-0.10, sigma=0.50, size=n_customers),
    )

    # 2. Sample ticket/order records referencing customers
    row_cust_idx = rng.integers(0, n_customers, size=n_rows)
    row_cities = cust_city[row_cust_idx]
    row_regions = cust_region[row_cust_idx]
    row_ages = cust_age[row_cust_idx]
    row_edus = cust_edu[row_cust_idx]
    row_spend_factors = cust_spend_factor[row_cust_idx]

    # Order timestamps spanning 12 months (2024-01-01 to 2024-12-31)
    start_ts = pd.Timestamp("2024-01-01 00:00:00")
    day_offsets = rng.integers(0, 365, size=n_rows)
    hour_offsets = rng.integers(0, 24, size=n_rows)
    minute_offsets = rng.integers(0, 60, size=n_rows)
    order_dt = (
        start_ts
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(hour_offsets, unit="h")
        + pd.to_timedelta(minute_offsets, unit="m")
    )
    is_weekend = order_dt.day_of_week >= 5

    # Product categories (weighted realistically)
    prod_probs = np.array([0.24, 0.18, 0.16, 0.14, 0.10, 0.07, 0.06, 0.03, 0.02])
    prod_cats = rng.choice(PRODUCT_CATEGORIES, size=n_rows, p=prod_probs)

    # Item price conditioned on product category and customer spending factor
    base_price_map = {
        "Electronics": 18500.0,
        "Mobile": 16000.0,
        "Home Appliences": 14000.0,
        "Furniture": 11500.0,
        "Home": 4200.0,
        "LifeStyle": 2600.0,
        "Books & General merchandise": 950.0,
        "GiftCard": 1500.0,
        "Affiliates": 2200.0,
    }
    base_prices = np.array([base_price_map[p] for p in prod_cats])
    item_prices = np.round(
        np.clip(base_prices * row_spend_factors * rng.uniform(0.55, 1.45, size=n_rows), 150.0, 95000.0),
        2,
    )

    # Regional + weekend + demographic cancellation & return probabilities
    region_cancel_boost = np.select(
        [row_regions == "West", row_regions == "North", row_regions == "South"],
        [0.10, 0.07, 0.02],
        default=0.01,
    )
    high_ticket_mask = item_prices >= 12000.0
    age_over_40 = row_ages > 40
    young_undergrad = (row_ages <= 40) & np.isin(row_edus, ["High School", "Bachelors"])

    # Structured signal for Lower Branch & Upper Branch
    cancel_prob = (
        0.09
        + region_cancel_boost
        + np.where(is_weekend, 0.11, 0.0)
        + np.where(age_over_40 & high_ticket_mask, 0.19, 0.0)
        + np.where(young_undergrad, 0.14, 0.0)
        + np.where(np.isin(prod_cats, ["Electronics", "Mobile", "Home Appliences"]), 0.05, 0.0)
    )
    cancel_prob = np.clip(cancel_prob, 0.04, 0.72)

    return_prob = np.clip(
        0.13
        + np.where(np.isin(prod_cats, ["LifeStyle", "Electronics", "Home"]), 0.08, 0.0)
        + np.where(row_regions == "West", 0.05, 0.0),
        0.05,
        0.45,
    )

    u_cat = rng.random(size=n_rows)
    categories = np.empty(n_rows, dtype=object)
    sub_categories = np.empty(n_rows, dtype=object)

    other_cats = [
        "Order Related",
        "Refund Related",
        "Product Queries",
        "Feedback",
        "Payments related",
        "Offers & Cashback",
        "Shopzilla Related",
    ]
    other_probs = np.array([0.36, 0.22, 0.16, 0.09, 0.09, 0.04, 0.04])

    for i in range(n_rows):
        if u_cat[i] < cancel_prob[i]:
            cat = "Cancellation"
            if is_weekend[i]:
                sub = rng.choice(
                    ["Delayed Delivery", "Not Needed", "Price Mismatch", "Defective Expectation"],
                    p=[0.62, 0.16, 0.12, 0.10],
                )
            else:
                sub = rng.choice(
                    ["Not Needed", "Price Mismatch", "Delayed Delivery", "Defective Expectation"],
                    p=[0.38, 0.30, 0.18, 0.14],
                )
        elif u_cat[i] < cancel_prob[i] + return_prob[i]:
            cat = "Returns"
            sub = rng.choice(
                SUBCATEGORIES_BY_CATEGORY["Returns"],
                p=[0.35, 0.30, 0.22, 0.13],
            )
        else:
            cat = rng.choice(other_cats, p=other_probs)
            subs = SUBCATEGORIES_BY_CATEGORY[cat]
            if cat == "Order Related" and is_weekend[i]:
                sub = rng.choice(subs, p=[0.60, 0.20, 0.10, 0.10])
            else:
                sub = rng.choice(subs)
        categories[i] = cat
        sub_categories[i] = sub

    # Issue reported timestamp (1 to 7 days after order; longer if delayed/weekend)
    is_delay_driven = (
        (sub_categories == "Delayed Delivery")
        | (sub_categories == "Delayed")
        | (is_weekend & np.isin(categories, ["Cancellation", "Order Related"]))
    )
    report_lag_hours = np.where(
        is_delay_driven,
        rng.integers(72, 216, size=n_rows),
        rng.integers(4, 96, size=n_rows),
    )
    issue_reported = order_dt + pd.to_timedelta(report_lag_hours, unit="h")

    # Issue responded timestamp (response delay in minutes; spiked on weekends/cancellations)
    response_delay_min = np.where(
        is_delay_driven,
        rng.integers(95, 720, size=n_rows),
        rng.integers(5, 110, size=n_rows),
    )
    issue_responded = issue_reported + pd.to_timedelta(response_delay_min, unit="m")
    survey_date = (issue_responded + pd.to_timedelta(rng.integers(1, 5, size=n_rows), unit="D")).strftime("%d-%b-%y")

    # Channel, handling time, agent metadata
    channels = np.where(
        (categories == "Cancellation") & is_weekend,
        rng.choice(CHANNELS, size=n_rows, p=[0.68, 0.17, 0.15]),
        rng.choice(CHANNELS, size=n_rows, p=[0.56, 0.28, 0.16]),
    )
    handling_time = np.where(
        is_delay_driven,
        rng.integers(420, 1450, size=n_rows),
        rng.integers(120, 720, size=n_rows),
    )

    agents = [f"Agent_{i:03d}" for i in range(1, 61)]
    supervisors = [f"Supervisor_{i:02d}" for i in range(1, 13)]
    managers = [f"Manager_{i:02d}" for i in range(1, 5)]

    agent_idx = rng.integers(0, len(agents), size=n_rows)
    agent_names = np.array([agents[i] for i in agent_idx])
    supervisor_names = np.array([supervisors[i // 5] for i in agent_idx])
    manager_names = np.array([managers[i // 15] for i in agent_idx])
    tenure_buckets = rng.choice(TENURE_BUCKETS, size=n_rows, p=[0.12, 0.18, 0.22, 0.20, 0.28])
    agent_shifts = np.where(
        is_weekend,
        rng.choice(AGENT_SHIFTS, size=n_rows, p=[0.22, 0.20, 0.28, 0.12, 0.18]),
        rng.choice(AGENT_SHIFTS, size=n_rows, p=[0.30, 0.28, 0.22, 0.12, 0.08]),
    )

    # CSAT Score (1 to 5): drops significantly on delayed/cancelled tickets
    csat_scores = np.empty(n_rows, dtype=int)
    for i in range(n_rows):
        if is_delay_driven[i] and categories[i] == "Cancellation":
            csat_scores[i] = int(rng.choice([1, 2, 3, 4, 5], p=[0.48, 0.28, 0.14, 0.06, 0.04]))
        elif categories[i] in ("Cancellation", "Returns"):
            csat_scores[i] = int(rng.choice([1, 2, 3, 4, 5], p=[0.20, 0.22, 0.25, 0.20, 0.13]))
        else:
            csat_scores[i] = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.08, 0.17, 0.30, 0.40]))

    remarks = np.where(
        csat_scores <= 2,
        rng.choice(REMARKS_POOL["negative"], size=n_rows),
        np.where(
            csat_scores == 3,
            rng.choice(REMARKS_POOL["neutral"], size=n_rows),
            rng.choice(REMARKS_POOL["positive"], size=n_rows),
        ),
    )

    # Encode customer index cleanly inside Order id so MMF can link D_k consistently
    # even if only the 20 standard Kaggle columns are persisted to CSV and reloaded.
    order_ids = [
        f"ORD-{cust_ids[row_cust_idx[i]][5:]}-{i:06d}"
        for i in range(n_rows)
    ]
    unique_ids = [f"UID-{i + 1:07d}" for i in range(n_rows)]

    df = pd.DataFrame(
        {
            "Unique id": unique_ids,
            "Channel name": channels,
            "Category": categories,
            "Sub-category": sub_categories,
            "Customer Remarks": remarks,
            "Order id": order_ids,
            "Order date time": order_dt.strftime("%d/%m/%Y %H:%M"),
            "Issue reported at": issue_reported.strftime("%d/%m/%Y %H:%M"),
            "Issue responded": issue_responded.strftime("%d/%m/%Y %H:%M"),
            "Survey response date": survey_date,
            "Customer city": row_cities,
            "Product category": prod_cats,
            "Item price": item_prices,
            "Connected handling time": handling_time,
            "Agent name": agent_names,
            "Supervisor": supervisor_names,
            "Manager": manager_names,
            "Tenure Bucket": tenure_buckets,
            "Agent Shift": agent_shifts,
            "CSAT Score": csat_scores,
        }
    )

    # Attach non-intrusive demographic profile mapping as DataFrame attrs for MMF
    # (when loading an external raw Kaggle CSV without attrs, MMF deterministically
    # derives demographics from customer_id/Order id).
    df.attrs["customer_profiles"] = pd.DataFrame(
        {
            "customer_id": cust_ids,
            "age": cust_age,
            "education_level": cust_edu,
            "customer_city": cust_city,
            "region": cust_region,
        }
    )
    return df


def load_ecommerce_csp_dataset(
    csv_path: Optional[Union[str, Path]] = None,
    n_synthetic_rows: int = 12000,
    seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Load the Kaggle eCommerce Customer Service Satisfaction CSV if supplied,
    otherwise generate a synthetic fallback dataset with the exact 20-feature schema.

    Returns:
        (dataframe, source_label)
    """
    if csv_path is not None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset CSV not found at: {path}")
        df = pd.read_csv(path)
        # Normalize column names if minor whitespace/casing differences exist
        col_lookup = {c.strip().lower(): c for c in df.columns}
        rename_map = {}
        for expected in KAGGLE_SCHEMA_COLUMNS:
            if expected not in df.columns and expected.lower() in col_lookup:
                rename_map[col_lookup[expected.lower()]] = expected
        if rename_map:
            df = df.rename(columns=rename_map)

        missing = [c for c in KAGGLE_SCHEMA_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"CSV is missing required Kaggle CSP schema columns: {missing}"
            )
        return df, f"CSV ({path.name}, {len(df):,} rows)"

    df = generate_synthetic_csp_dataset(n_rows=n_synthetic_rows, seed=seed)
    return df, f"Synthetic Kaggle-Schema Generator ({len(df):,} rows, seed={seed})"
