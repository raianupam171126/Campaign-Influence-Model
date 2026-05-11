from .data_generator import generate_leads, generate_touches
from .feature_engineering import (
    aggregate_touch_metrics, compute_campaign_proportions,
    compute_touch_flags, compute_time_decay_engagement,
    compute_mql_flag, build_model_features,
)
from .modeling import train_evaluate_models, get_best_model, build_leaderboard
from .evaluation import plot_roc_curves, plot_pr_curves, show_best_model_report
from .attribution import (
    get_feature_importance, compute_shap,
    shap_feature_ranking, campaign_ranking,
)

__all__ = [
    "generate_leads", "generate_touches",
    "aggregate_touch_metrics", "compute_campaign_proportions",
    "compute_touch_flags", "compute_time_decay_engagement",
    "compute_mql_flag", "build_model_features",
    "train_evaluate_models", "get_best_model", "build_leaderboard",
    "plot_roc_curves", "plot_pr_curves", "show_best_model_report",
    "get_feature_importance", "compute_shap",
    "shap_feature_ranking", "campaign_ranking",
]
