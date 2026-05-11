"""
Attribution Module
==================
Campaign attribution using three methods:
1. Native Feature Importance (tree-based models)
2. SHAP Values (game-theoretic attribution)
3. Combined Campaign Type Ranking (merged importance + SHAP)
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────
# Native Feature Importance
# ──────────────────────────────────────────────

def get_feature_importance(
    results: dict, feature_names: list, top_n: int = 25
) -> pd.DataFrame:
    """
    Extract feature importance from the best model.

    Works with tree-based (feature_importances_) and linear (coef_) models.
    """
    best_name = max(results, key=lambda k: results[k]["auc_roc"])
    model = results[best_name]["model"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        raise ValueError(f"Model {best_name} has no feature importance attribute")

    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    return fi.head(top_n).reset_index(drop=True)


# ──────────────────────────────────────────────
# SHAP Analysis
# ──────────────────────────────────────────────

def compute_shap(results: dict, feature_names: list) -> tuple:
    """
    Compute SHAP values for the best model.

    Returns
    -------
    tuple
        (shap_values, X_test, explainer, model_name)
    """
    best_name = max(results, key=lambda k: results[k]["auc_roc"])
    model = results[best_name]["model"]
    X_test = results[best_name]["X_test"]

    if best_name == "Logistic Regression":
        explainer = shap.LinearExplainer(model, X_test)
    else:
        explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_test)

    return shap_values, X_test, explainer, best_name


def shap_feature_ranking(shap_values, feature_names: list, top_n: int = 25) -> pd.DataFrame:
    """Rank features by mean |SHAP value|."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)

    return ranking.head(top_n).reset_index(drop=True)


# ──────────────────────────────────────────────
# Campaign Type Ranking
# ──────────────────────────────────────────────

def _extract_campaign_type(feature_name: str) -> str:
    """Extract campaign type name from feature name."""
    for prefix in ["pct_", "ft_", "lt_"]:
        if feature_name.startswith(prefix):
            return feature_name[len(prefix):].replace("_", " ").title()
    return feature_name


def campaign_ranking(
    shap_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    target_name: str,
) -> pd.DataFrame:
    """
    Create a combined campaign ranking from SHAP and feature importance.

    Filters to campaign-type features (pct_, ft_, lt_ prefixes),
    aggregates by campaign type, then merges SHAP and native importance
    into a unified score.

    Parameters
    ----------
    shap_df : pd.DataFrame
        Output from shap_feature_ranking.
    fi_df : pd.DataFrame
        Output from get_feature_importance.
    target_name : str
        Target label for display.

    Returns
    -------
    pd.DataFrame
        Campaign ranking with SHAP, importance, and combined score.
    """
    # Map features to campaign types
    shap_camp = shap_df.copy()
    shap_camp["campaign_type"] = shap_camp["feature"].apply(_extract_campaign_type)
    shap_agg = (
        shap_camp.groupby("campaign_type")["mean_abs_shap"]
        .sum()
        .reset_index()
        .rename(columns={"mean_abs_shap": "shap_score"})
    )

    fi_camp = fi_df.copy()
    fi_camp["campaign_type"] = fi_camp["feature"].apply(_extract_campaign_type)
    fi_agg = (
        fi_camp.groupby("campaign_type")["importance"]
        .sum()
        .reset_index()
        .rename(columns={"importance": "fi_score"})
    )

    # Filter to actual campaign types (exclude non-campaign features)
    from .data_generator import CAMPAIGN_TYPES
    valid_types = [ct.replace(" ", " ").title() for ct in CAMPAIGN_TYPES]
    # Also handle slash variants
    valid_lower = [ct.lower().replace(" ", " ").replace("/", " ") for ct in CAMPAIGN_TYPES]

    # Merge
    combined = shap_agg.merge(fi_agg, on="campaign_type", how="outer").fillna(0)

    # Normalize to 0–1
    for col in ["shap_score", "fi_score"]:
        max_val = combined[col].max()
        if max_val > 0:
            combined[f"{col}_norm"] = combined[col] / max_val
        else:
            combined[f"{col}_norm"] = 0

    combined["combined_score"] = (
        0.6 * combined["shap_score_norm"] + 0.4 * combined["fi_score_norm"]
    )

    combined = combined.sort_values("combined_score", ascending=False).reset_index(drop=True)
    combined.index += 1
    combined["target"] = target_name

    return combined[["campaign_type", "shap_score", "fi_score", "combined_score", "target"]]
