# Reproducibility audit — 2026-12-27

Static review of training, feature engineering, cleaning, dashboard, SHAP scripts and dependency manifest. No experiment executed.

## Existing execution sequence
From repository root, use a disposable clone and clean virtual environment. Install `python -m pip install -r requirements.txt`. The deployment configuration specifies Python 3.12.5; dependencies are unpinned. Existing processed CSVs and model artifacts are included.

For existing processed features: `python models/train_model.py`, then `python explainability/shap_explainer.py`, then `python dashboard/app.py` (local development only). These commands overwrite model/plot artifacts. Load serialized joblib artifacts only from trusted sources.

To regenerate features from raw snapshots: `python preprocessing/clean_merge.py`, then `python preprocessing/feature_engineering.py`. Do not use fallback synthetic data as real-world evidence.

## Findings requiring correction before research claims
- LabelEncoder sorts string labels alphabetically (High=0, Low=1, Medium=2 when all three occur); dashboard assumes Low=0, Medium=1, High=2. Training report uses the same incorrect ordering assumption. Verify actual saved dataset mapping and retrain consistently before deployment.
- Dashboard feature importance uses random numbers, not SHAP. Do not interpret it as an explanation. Offline SHAP script explains class index 0 only; identify actual class using model.classes_ and the label mapping.
- Dashboard fixes year and day_of_year and uses season encoding inconsistent with training. Derive all calendar features from a single actual date using shared preprocessing.
- Random stratified 80/20 split and five-fold CV on training data are not prospective temporal validation. Preserve dates, split chronologically, learn risk quantile thresholds on training data only and evaluate on later dates.
- Cleaning computes quantile labels on all data; synthetic fallback does not create required risk_score/risk_level columns. Fail explicitly or use separately labeled synthetic fixtures.
- Training removes listed same-day outcome columns; this alone does not establish leakage-free forecasting.
- Render start command requires gunicorn, absent from requirements. Record a tested environment before pinning dependencies.
- Record source URLs, extraction dates, filters, dataset checksums, class mapping, per-class metrics and model versions. Existing accuracy claims are not independently reproduced.

Reference: https://scikit-learn.org/stable/common_pitfalls.html
