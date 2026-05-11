"""
Modeling Module
===============
Trains 5 classification algorithms on dual targets (opp_created, opp_won)
with SMOTE resampling and StandardScaler normalization.

Models: Logistic Regression, Random Forest, XGBoost, LightGBM, Gradient Boosting
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, average_precision_score,
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb


RANDOM_STATE = 42

MODEL_CONFIGS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1,
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=500, max_depth=-1, num_leaves=64,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05, random_state=RANDOM_STATE,
    ),
}


def train_evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    target_name: str,
    test_size: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Train all 5 models on a single target with SMOTE + scaling.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary target.
    target_name : str
        Name for display purposes.

    Returns
    -------
    dict
        {model_name: {model, y_test, y_pred, y_prob, X_test, metrics...}}
    """
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    # SMOTE
    smote = SMOTE(random_state=random_state)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_sm), columns=X.columns,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns,
    )

    results = {}
    print(f"\n{'='*60}")
    print(f"  Training models for: {target_name}")
    print(f"  Train: {len(X_train_sm):,} (SMOTE)  |  Test: {len(X_test):,}")
    print(f"{'='*60}")

    for name, model in MODEL_CONFIGS.items():
        model.fit(X_train_scaled, y_train_sm)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        ap = average_precision_score(y_test, y_prob)

        results[name] = {
            "model": model,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "X_test": X_test_scaled,
            "auc_roc": round(auc, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(acc, 4),
            "avg_precision": round(ap, 4),
        }

        print(f"  {name:<25} AUC={auc:.4f}  F1={f1:.4f}  AP={ap:.4f}")

    return results


def get_best_model(results: dict) -> tuple:
    """Return (model_name, model_object) with highest AUC-ROC."""
    best_name = max(results, key=lambda k: results[k]["auc_roc"])
    return best_name, results[best_name]["model"]


def build_leaderboard(results: dict) -> pd.DataFrame:
    """Create a sorted leaderboard DataFrame."""
    rows = []
    for name, res in results.items():
        rows.append({
            "Model": name,
            "AUC-ROC": res["auc_roc"],
            "F1 Score": res["f1_score"],
            "Accuracy": res["accuracy"],
            "Avg Precision": res["avg_precision"],
        })
    lb = pd.DataFrame(rows).sort_values("AUC-ROC", ascending=False).reset_index(drop=True)
    lb.index += 1
    return lb
