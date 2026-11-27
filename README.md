# 🫀 CardioPulse AI — Clinical Cardiovascular Risk Stratification & SHAP Simulator

**CardioPulse AI** is an end-to-end machine learning pipeline and interactive clinical decision-support dashboard built to estimate cardiovascular disease (CVD) risk, stratify patient cohorts, and simulate patient-specific risk interventions using calibrated gradient boosting and SHAP explainability.

* **Live Dashboard:** https://cardiopulse-aigit-epdtbwtrk2wmf6qhli35df.streamlit.app/
* **Training Notebook:** [cardio_risk_training.ipynb](https://github.com/pandeyajay01681-glitch/CardioPulse-AI/blob/main/cardio_risk_training.ipynb)
* **GitHub Repository:** [pandeyajay01681-glitch/CardioPulse-AI](https://github.com/pandeyajay01681-glitch/CardioPulse-AI)

---

## Key Features

* **Calibrated Risk Modeling:** Trains a `HistGradientBoostingClassifier` wrapped in `CalibratedClassifierCV` on the CDC BRFSS Cardiovascular Diseases Risk Prediction dataset so predicted probabilities reflect true clinical event rates.
* **Domain Feature Engineering:** Constructs clinical lifestyle indicators—including `Alcohol_Risk_Flag` and a composite `Diet_Quality_Score` (combining fruit, green vegetable, and fried potato intake)—alongside demographic and comorbidity features (`BMI`, `Age_Category`, `Smoking_History`, `Diabetes`, `Arthritis`, `Checkup`, and `General_Health`).
* **Executive Population Analytics (Tab 1):** Displays cohort-level KPIs, predicted risk tier distributions (**Low Risk `<10%`**, **Moderate Risk `10–25%`**, **High Risk `>25%`**), and interactive Plotly visualizations filtered by risk tier.
* **Interactive Patient "What-If" & SHAP Simulator (Tab 2):** Allows real-time adjustment of patient clinical and lifestyle parameters to observe live probability shifts and local SHAP feature attributions explaining which factors increase or reduce predicted risk.
* **Cross-Version Artifact Compatibility:** Includes a runtime compatibility layer for unpickling `scikit-learn` `ColumnTransformer` and `_loss` artifacts cleanly across deployment environments.

---

## Project Architecture

```text
CardioPulse-AI/
├── .gitignore                   # Excludes local venv/, __pycache__/, and OS artifacts
├── README.md                    # Project documentation and setup guide
├── requirements.txt             # Python dependencies for local and Streamlit Cloud runs
├── app.py                       # Multi-tab Streamlit dashboard & SHAP simulator
├── cardio_risk_training.ipynb   # End-to-end EDA, feature engineering, training & calibration
└── artifacts/
    ├── cardio_model.joblib      # Serialized preprocessing pipeline, calibrated model & SHAP explainer
    ├── model_metadata.json      # Validation metrics, thresholds & feature schema
    └── dashboard_sample.parquet # Scored validation cohort sample for fast dashboard rendering

## AUTHOR NAME

AJAY PNADEY
