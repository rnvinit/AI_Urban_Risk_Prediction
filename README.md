# AI-Based Predictive Risk Analytics Dashboard

An explainable machine learning project for predicting urban risk categories (Low, Medium and High) using Random Forest and SHAP.

## Features
- Urban dataset processing pipeline
- Random Forest risk classification
- SHAP feature contributions
- Interactive dashboard and risk visualizations

## Technology
Python, Flask, Pandas, NumPy, scikit-learn, SHAP and Plotly.

The previous README specifies Flask 3.0.3, scikit-learn 1.5.2, SHAP 0.45.1 and Plotly 5.24.1. Python and package compatibility should be checked before installation; the previous Python 3.14+ requirement has not been validated.

## Getting started
```bash
git clone https://github.com/rnvinit/AI_Urban_Risk_Prediction.git
cd AI_Urban_Risk_Prediction
```

Inspect dependency files and application entry points before running. A complete tested installation procedure is pending.

## Reported performance
The original README reports accuracy above 85%. This figure is author-reported and has not been independently reproduced; dataset, split and evaluation details are necessary for comparison.

## Research publication
**Explainable AI-Based Risk Analytics and Decision Support for Smart Urban Safety** — ICTACT Journal on Data Science and Machine Learning, 2026. [DOI](https://doi.org/10.21917/ijdsml.2026.0211)

## Limitations
Research prototype; not a validated public-safety operational system. Evaluate data quality, bias and generalization before deployment.

## Maintainer
[Vinit Kumar Shukla](https://github.com/rnvinit)

## Reproducibility and validation status

**Important:** Dashboard feature importance is currently a random placeholder, not SHAP. Risk label mapping also requires correction before interpreting predictions.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for source-reviewed execution instructions, methodological findings and outstanding validation requirements.
