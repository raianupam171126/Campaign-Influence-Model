"""
Feature Engineering Module
==========================
Transforms raw lead + touchpoint data into a flat, model-ready feature matrix.

Feature groups:
1. Touch Metrics — count, velocity, engagement stats, days in funnel
2. Campaign Type Proportions — % of touches per campaign type
3. First/Last Touch Flags — one-hot indicators per campaign type
4. Time-Decay Engagement — recency-weighted engagement score
5. MQL Status — binary flag for marketing-qualified threshold
6. Categorical Encoding — one-hot for lead source, industry, size, role, region
"""

import numpy as np
import pandas as pd
from datetime import datetime


def aggregate_touch_metrics(touches: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate touchpoint data to lead level.

    Returns: total_touches, unique_campaign_types, unique_channels,
    avg/max/min engagement, total_responded, response_rate,
    days_in_funnel, touch_velocity.
    """
    agg = touches.groupby("lead_id").agg(
        total_touches=("touch_id", "count"),
        unique_campaign_types=("campaign_type", "nunique"),
        unique_channels=("campaign_channel", "nunique"),
        avg_engagement=("engagement_score", "mean"),
        max_engagement=("engagement_score", "max"),
        min_engagement=("engagement_score", "min"),
        total_responded=("responded", "sum"),
        first_touch_date=("touch_date", "min"),
        last_touch_date=("touch_date", "max"),
    ).reset_index()

    agg["response_rate"] = agg["total_responded"] / agg["total_touches"]
    agg["days_in_funnel"] = (agg["last_touch_date"] - agg["first_touch_date"]).dt.days
    agg["touch_velocity"] = np.where(
        agg["days_in_funnel"] > 0,
        agg["total_touches"] / agg["days_in_funnel"],
        agg["total_touches"],
    )
    agg.drop(columns=["first_touch_date", "last_touch_date"], inplace=True)

    return agg


def compute_campaign_proportions(touches: pd.DataFrame) -> pd.DataFrame:
    """Compute % of touches per campaign type for each lead."""
    counts = touches.groupby(["lead_id", "campaign_type"]).size().unstack(fill_value=0)
    props = counts.div(counts.sum(axis=1), axis=0)
    props.columns = [
        "pct_" + c.lower().replace(" ", "_").replace("/", "_")
        for c in props.columns
    ]
    return props.reset_index()


def compute_touch_flags(touches: pd.DataFrame) -> tuple:
    """Create first-touch and last-touch one-hot flags by campaign type."""
    first = touches[touches["touch_position"] == "First Touch"]
    last = touches[touches["touch_position"] == "Last Touch"]

    ft_dummies = pd.get_dummies(first[["lead_id", "campaign_type"]], columns=["campaign_type"], prefix="ft")
    ft_dummies = ft_dummies.groupby("lead_id").max().reset_index()

    lt_dummies = pd.get_dummies(last[["lead_id", "campaign_type"]], columns=["campaign_type"], prefix="lt")
    lt_dummies = lt_dummies.groupby("lead_id").max().reset_index()

    return ft_dummies, lt_dummies


def compute_time_decay_engagement(
    touches: pd.DataFrame,
    ref_date: datetime = datetime(2024, 12, 31),
    half_life_days: float = 90.0,
) -> pd.DataFrame:
    """
    Compute recency-weighted engagement: recent touches count more.
    Uses exponential decay with configurable half-life.
    """
    df = touches.copy()
    df["days_ago"] = (ref_date - pd.to_datetime(df["touch_date"])).dt.days
    df["decay_weight"] = np.exp(-0.693 * df["days_ago"] / half_life_days)
    df["decayed_engagement"] = df["engagement_score"] * df["decay_weight"]

    decay_scores = (
        df.groupby("lead_id")["decayed_engagement"]
        .sum()
        .reset_index()
        .rename(columns={"decayed_engagement": "time_decay_engagement"})
    )
    return decay_scores


def compute_mql_flag(leads: pd.DataFrame, threshold: float = 50.0) -> pd.DataFrame:
    """Binary flag for leads above MQL score threshold."""
    mql = leads[["lead_id"]].copy()
    mql["has_mql_status"] = (leads["lead_score_marketo"] >= threshold).astype(int)
    return mql


def build_model_features(
    leads: pd.DataFrame,
    touches: pd.DataFrame,
    target_cols: list = None,
) -> tuple:
    """
    Assemble the final model-ready feature matrix.

    Returns
    -------
    tuple
        (df_encoded, feature_cols, target_cols)
    """
    if target_cols is None:
        target_cols = ["opportunity_created", "opportunity_won"]

    touch_agg = aggregate_touch_metrics(touches)
    type_props = compute_campaign_proportions(touches)
    ft_dummies, lt_dummies = compute_touch_flags(touches)
    decay_scores = compute_time_decay_engagement(touches)
    mql_flag = compute_mql_flag(leads)

    # Merge all
    df_model = leads.copy()
    for feat_df in [touch_agg, type_props, ft_dummies, lt_dummies, decay_scores, mql_flag]:
        df_model = df_model.merge(feat_df, on="lead_id", how="left")

    # One-hot encode categoricals
    cat_cols = ["lead_source", "industry", "company_size", "job_role", "lead_region"]
    df_encoded = pd.get_dummies(df_model, columns=cat_cols, drop_first=True)

    # Fill NaN
    df_encoded = df_encoded.fillna(0)

    # Identify feature columns
    drop_cols = ["lead_id"] + target_cols
    feature_cols = [c for c in df_encoded.columns if c not in drop_cols]

    return df_encoded, feature_cols, target_cols
