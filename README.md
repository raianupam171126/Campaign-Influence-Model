# 🎯 Campaign Influence Model on Opportunities

**Multi-touch campaign attribution using 5 ML algorithms, SHAP-based campaign ranking, and Salesforce deployment architecture — measuring which of 12 campaign types drive opportunity creation and wins across 30,000 B2B leads.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Business Problem

A B2B company runs 12 different campaign types (Email Nurture, Webinars, ABM, Events, Paid Search, Product Demos, Free Trials, etc.) through Marketo, synced into Salesforce as Campaign Members. Marketing leadership needs answers to:

- Which **campaign types** have the strongest influence on opportunity creation?
- Which campaigns drive leads all the way to **Opportunity Won** (closed revenue)?
- Are **first-touch** campaigns different from **last-touch** campaigns in their impact?
- How should we **reallocate budget** across campaign types based on attribution?
- How do we **operationalize** this model inside Salesforce for real-time scoring?

This project builds a complete attribution framework — from raw Marketo touchpoints to SHAP-based campaign ranking to Salesforce deployment architecture.

---

## Pipeline Overview

```
Step 1:  Environment Setup & Synthetic Data Generation (30K leads, 140K touches)
Step 2:  Data Review & Validation (schema, missing values, distributions)
Step 3:  Exploratory Data Analysis
         ├── Conversion rate by campaign type
         ├── Campaign Type × Touch Position heatmap
         ├── Funnel analysis (touches vs conversion)
         ├── Lead score distribution by outcome
         └── Correlation matrix
Step 4:  Feature Engineering
         ├── Touch metrics (count, velocity, engagement, days in funnel)
         ├── Campaign type proportions (% of touches per type)
         ├── First/Last touch flags (one-hot per campaign type)
         ├── Time-decay engagement score
         ├── MQL status flag
         └── Categorical encoding (lead source, industry, company size, role, region)
Step 5:  Model Training (5 algorithms × 2 targets, SMOTE + StandardScaler)
Step 6:  Model Evaluation (ROC, PR curves, leaderboard, confusion matrix)
Step 7:  Campaign Attribution Analysis
         ├── Native feature importance
         ├── SHAP values (global + beeswarm)
         └── Combined campaign type ranking
Step 8:  Salesforce Deployment Recommendations (architecture, scoring API, Apex triggers)
```

---

## Data

| Detail | Value |
|:---|:---|
| Leads | 30,000 B2B leads (synthetic, modelled after real Marketo → Salesforce sync) |
| Touchpoints | ~140,000 campaign member records |
| Campaign Types | 12 (Email Nurture, Webinar, Content Syndication, Paid Search, Paid Social, Organic Social, Event/Tradeshow, Direct Mail, Partner Co-Marketing, Product Demo, Free Trial, ABM Campaign) |
| Dual Targets | `opportunity_created` (pipeline) and `opportunity_won` (revenue) |
| Touch Positions | First Touch, Mid Touch, Last Touch |

---

## Models Trained

| # | Algorithm | Purpose |
|:---|:---|:---|
| 1 | Logistic Regression | Baseline + coefficient interpretability |
| 2 | Random Forest | Feature importance benchmark |
| 3 | XGBoost | Best-in-class performance |
| 4 | LightGBM | Fast training, competitive accuracy |
| 5 | Gradient Boosting | sklearn-native ensemble |

All models use **SMOTE** for class imbalance and **StandardScaler** for normalization. Each model is trained on **both targets** independently.

---

## Key Techniques

### Feature Engineering
The raw touchpoint data is transformed into a lead-level feature matrix with 50+ features spanning touch metrics, campaign type proportions, first/last touch indicators, time-decay engagement, and categorical encodings.

### SMOTE (Synthetic Minority Oversampling)
Opportunity conversion is inherently imbalanced. SMOTE generates synthetic minority-class samples in the training set to prevent the model from defaulting to majority-class predictions.

### SHAP Attribution
TreeSHAP computes the marginal contribution of each feature to each prediction. By aggregating SHAP values for campaign-type features (proportions + first/last touch flags), we derive a game-theoretic campaign ranking.

### Dual-Target Modeling
Separate models for `opportunity_created` and `opportunity_won` reveal which campaigns drive pipeline vs revenue — these are often different, and the distinction is critical for budget allocation.

### Combined Campaign Ranking
Native feature importance and SHAP values are merged into a unified campaign ranking that accounts for both signal strength and consistency across methods.

---

## Results Summary

### Visualizations

The notebook produces 20+ charts including:
- Conversion rate by campaign type (dual target)
- Campaign Type × Touch Position heatmaps
- Touch count distribution (converted vs not)
- Lead score histograms by outcome
- Company size and job role conversion rates
- Correlation matrix
- ROC curves (5 models × 2 targets)
- Precision-Recall curves
- Model leaderboard tables
- Confusion matrices and classification reports
- Native feature importance (top 25)
- SHAP bar plots and beeswarm plots
- Final campaign type ranking

### Deliverables

| File | Description |
|:---|:---|
| `best_model_opp_created.pkl` | Trained model for opportunity creation |
| `best_model_opp_won.pkl` | Trained model for opportunity won |
| `feature_columns.pkl` | Feature list for scoring |
| `scoring_function.py` | Standalone scoring API for Salesforce integration |

---

## Project Structure

```
campaign-influence-model/
│
├── data/
│   ├── raw/                          # Lead master & campaign touches CSVs
│   └── processed/                    # Model-ready feature matrix
│
├── notebooks/
│   └── marketing_campaign_attribution_model.ipynb   # Full 8-step pipeline
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py             # Synthetic Marketo-Salesforce data (30K leads, 12 campaign types)
│   ├── feature_engineering.py        # Touch aggregation, campaign proportions, time-decay, encoding
│   ├── modeling.py                   # 5-algorithm training pipeline with SMOTE + scaling
│   ├── evaluation.py                 # ROC, PR curves, leaderboard, confusion matrix
│   └── attribution.py               # Feature importance, SHAP analysis, campaign ranking
│
├── outputs/                          # Charts, model pickles, scoring function
├── requirements.txt
├── README.md
└── LICENSE
```

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/raianupam171126/campaign-influence-model.git
cd campaign-influence-model

# Create virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook notebooks/marketing_campaign_attribution_model.ipynb
```

**Google Colab:**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raianupam171126/campaign-influence-model/blob/main/notebooks/marketing_campaign_attribution_model.ipynb)

---

## Tech Stack

- **Python 3.10** — pandas, NumPy
- **ML** — scikit-learn (LogisticRegression, RandomForest, GradientBoosting), XGBoost, LightGBM
- **Imbalance Handling** — imbalanced-learn (SMOTE)
- **Explainability** — SHAP (TreeExplainer, LinearExplainer)
- **Visualization** — Matplotlib, Seaborn
- **Deployment** — pickle (model serialization), Salesforce Apex architecture

---

## Limitations & Future Work

- **Synthetic data** — real implementation requires Marketo Activity Logs and Salesforce Campaign Member exports
- **No temporal validation** — uses random stratified split; production would use time-based holdout
- **Static attribution** — campaign effectiveness changes over time; a rolling-window or Bayesian approach would adapt
- **No spend data** — current model measures influence, not ROI; integrating campaign costs would enable ROAS ranking
- **Salesforce integration** — deployment architecture is documented but not implemented; next step is building the Apex trigger + Heroku/AWS endpoint

---

## References

- Shao, X., Li, L. (2011). *Data-Driven Multi-Touch Attribution Models*
- Lundberg, S. & Lee, S.I. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP)
- Chawla, N.V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*
- Salesforce Campaign Influence documentation

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Connect

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/YOUR-PROFILE)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/raianupam171126)
