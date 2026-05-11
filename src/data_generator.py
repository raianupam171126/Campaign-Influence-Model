"""
Data Generator Module
=====================
Generates synthetic Marketo → Salesforce campaign data:
- Lead Master: 30K B2B leads with demographics, scores, and conversion flags
- Campaign Touches: ~140K touchpoint records across 12 campaign types
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


CAMPAIGN_TYPES = [
    "Email Nurture", "Webinar", "Content Syndication", "Paid Search",
    "Paid Social", "Organic Social", "Event/Tradeshow", "Direct Mail",
    "Partner Co-Marketing", "Product Demo", "Free Trial", "ABM Campaign",
]

CAMPAIGN_CHANNELS = {
    "Email Nurture": "Email", "Webinar": "Web", "Content Syndication": "Web",
    "Paid Search": "Search", "Paid Social": "Social", "Organic Social": "Social",
    "Event/Tradeshow": "Offline", "Direct Mail": "Offline",
    "Partner Co-Marketing": "Partner", "Product Demo": "Web",
    "Free Trial": "Web", "ABM Campaign": "Multi-Channel",
}

CAMPAIGN_WEIGHTS = [0.18, 0.10, 0.10, 0.12, 0.10, 0.06, 0.06, 0.04, 0.05, 0.08, 0.06, 0.05]

CONVERSION_BOOST = {
    "Product Demo": 1.8, "Free Trial": 1.6, "ABM Campaign": 1.5,
    "Webinar": 1.3, "Event/Tradeshow": 1.25, "Email Nurture": 1.1,
    "Content Syndication": 1.0, "Paid Search": 1.15,
    "Paid Social": 0.9, "Organic Social": 0.85,
    "Direct Mail": 0.8, "Partner Co-Marketing": 1.05,
}


def generate_leads(n_leads: int = 30000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic lead master data."""
    np.random.seed(seed)

    leads = pd.DataFrame({
        "lead_id": [f"L-{i:06d}" for i in range(n_leads)],
        "lead_source": np.random.choice(
            ["Organic", "Paid", "Referral", "Event", "Partner", "Direct"],
            n_leads, p=[0.25, 0.20, 0.15, 0.15, 0.12, 0.13],
        ),
        "industry": np.random.choice(
            ["Technology", "Finance", "Healthcare", "Manufacturing", "Retail", "Education"],
            n_leads, p=[0.25, 0.20, 0.18, 0.15, 0.12, 0.10],
        ),
        "company_size": np.random.choice(
            ["1-50", "51-200", "201-1000", "1001-5000", "5000+"],
            n_leads, p=[0.15, 0.25, 0.30, 0.20, 0.10],
        ),
        "job_role": np.random.choice(
            ["Manager", "Director", "VP", "C-Suite", "Individual Contributor"],
            n_leads, p=[0.30, 0.25, 0.20, 0.10, 0.15],
        ),
        "lead_region": np.random.choice(
            ["North America", "EMEA", "APAC", "LATAM"],
            n_leads, p=[0.40, 0.30, 0.20, 0.10],
        ),
        "lead_score_marketo": np.random.beta(2, 5, n_leads) * 100,
    })

    # Conversion probabilities (influenced by score and other factors)
    base_prob = leads["lead_score_marketo"] / 200
    leads["opportunity_created"] = (np.random.random(n_leads) < base_prob * 1.5).astype(int)
    leads["opportunity_won"] = (
        (leads["opportunity_created"] == 1)
        & (np.random.random(n_leads) < base_prob * 0.8)
    ).astype(int)

    return leads


def generate_touches(leads: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic campaign touchpoint data."""
    np.random.seed(seed)

    records = []
    base_date = datetime(2023, 1, 1)

    for _, lead in leads.iterrows():
        n_touches = max(1, int(np.random.exponential(scale=4.5)))
        boost = 1.0

        for t in range(n_touches):
            camp_type = np.random.choice(CAMPAIGN_TYPES, p=CAMPAIGN_WEIGHTS)
            boost *= CONVERSION_BOOST.get(camp_type, 1.0) ** 0.1

            if t == 0:
                position = "First Touch"
            elif t == n_touches - 1:
                position = "Last Touch"
            else:
                position = "Mid Touch"

            records.append({
                "touch_id": f"T-{len(records):07d}",
                "lead_id": lead["lead_id"],
                "campaign_type": camp_type,
                "campaign_channel": CAMPAIGN_CHANNELS[camp_type],
                "touch_position": position,
                "touch_date": base_date + timedelta(days=int(np.random.uniform(0, 700))),
                "engagement_score": np.random.beta(2, 3) * 100,
                "responded": int(np.random.random() < 0.35),
            })

    return pd.DataFrame(records)
