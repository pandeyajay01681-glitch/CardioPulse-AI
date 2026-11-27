import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="CardioPulse AI | Clinical Risk & ML Intelligence",
    page_icon="🫀",
    layout="wide",
)

# Custom CSS for clean executive KPI cards
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 14px 18px;
    }
    div[data-testid="stMetricLabel"] { color: #9CA3AF; font-size: 0.85rem; }
    div[data-testid="stMetricValue"] { color: #14B8A6; font-size: 1.8rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

PALETTE = ["#14B8A6", "#0F172A", "#F97316", "#38BDF8", "#64748B"]

import sys
import sklearn.compose._column_transformer as _ct
import sklearn._loss.loss as _sk_loss

if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

sys.modules.setdefault("_loss", _sk_loss)

@st.cache_resource
def load_artifacts():
    bundle = joblib.load("artifacts/cardio_model.joblib")
    with open("artifacts/model_metadata.json") as f:
        meta = json.load(f)
    df = pd.read_parquet("artifacts/dashboard_sample.parquet")
    return bundle, meta, df

bundle, meta, df = load_artifacts()
pipeline = bundle["pipeline"]
preprocessor = bundle["preprocessor"]
explainer = bundle["explainer"]
feature_order = bundle["feature_order"]

st.title("🫀 CardioPulse AI — Population Risk & Predictive Diagnostics")
st.caption(
    f"Calibrated HistGradientBoostingClassifier trained on {meta['dataset_rows']:,} CDC BRFSS records | "
    f"ROC-AUC: {meta['roc_auc']} | PR-AUC: {meta['pr_auc']} | Clinical Alert Threshold: {meta['optimal_threshold_pct']}%"
)

tab_dash, tab_sim = st.tabs(["📊 Population Health & Model Analytics", "🩺 Live Patient Risk & SHAP Simulator"])

# ==============================================================================
# TAB 1: EXECUTIVE BI + ML DASHBOARD (Slicers + KPIs + 6 Visuals)
# ==============================================================================
with tab_dash:
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        age_filter = st.multiselect("Age Category", sorted(df["Age_Category"].unique()), default=[])
    with s2:
        sex_filter = st.multiselect("Biological Sex", sorted(df["Sex"].unique()), default=[])
    with s3:
        smoke_filter = st.multiselect("Smoking History", sorted(df["Smoking_History"].unique()), default=[])
    with s4:
        health_filter = st.multiselect("General Health", sorted(df["General_Health"].unique()), default=[])

    filtered = df.copy()
    if age_filter:
        filtered = filtered[filtered["Age_Category"].isin(age_filter)]
    if sex_filter:
        filtered = filtered[filtered["Sex"].isin(sex_filter)]
    if smoke_filter:
        filtered = filtered[filtered["Smoking_History"].isin(smoke_filter)]
    if health_filter:
        filtered = filtered[filtered["General_Health"].isin(health_filter)]

    # Top KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cohort Sample Size", f"{len(filtered):,}")
    k2.metric("Observed CVD Prevalence", f"{filtered['Actual_CVD'].mean() * 100:.2f}%")
    k3.metric("Mean Predicted Risk", f"{filtered['Predicted_Risk_Pct'].mean():.2f}%")
    high_risk_share = (filtered["Risk_Tier"] == "High Risk (>25%)").mean() * 100
    k4.metric("High-Risk Cohort Share", f"{high_risk_share:.1f}%")

    st.markdown("---")

    # Row 1: Grouped Bar + Donut + Horizontal SHAP Importance
    c1, c2, c3 = st.columns([1.3, 1.0, 1.3])

    with c1:
        age_grp = (
            filtered.groupby("Age_Category", as_index=False)
            .agg(Observed=("Actual_CVD", lambda s: s.mean() * 100), Predicted=("Predicted_Risk_Pct", "mean"))
            .sort_values("Age_Category")
        )
        fig_bar = go.Figure(data=[
            go.Bar(name="Observed CVD %", x=age_grp["Age_Category"], y=age_grp["Observed"], marker_color="#14B8A6"),
            go.Bar(name="Model Predicted %", x=age_grp["Age_Category"], y=age_grp["Predicted"], marker_color="#F97316"),
        ])
        fig_bar.update_layout(
            title="Observed vs. Calibrated Risk by Age Group",
            barmode="group", height=340, margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        tier_counts = filtered["Risk_Tier"].value_counts().reset_index()
        tier_counts.columns = ["Risk_Tier", "Count"]
        fig_donut = px.pie(
            tier_counts, names="Risk_Tier", values="Count", hole=0.58,
            title="Cohort Risk Stratification",
            color="Risk_Tier",
            color_discrete_map={
                "Low Risk (<10%)": "#14B8A6",
                "Moderate Risk (10-25%)": "#38BDF8",
                "High Risk (>25%)": "#F97316",
            },
        )
        fig_donut.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig_donut, use_container_width=True)

    with c3:
        shap_df = pd.DataFrame(meta["global_shap"]).sort_values("mean_abs_shap", ascending=True)
        fig_shap = px.bar(
            shap_df, x="mean_abs_shap", y="feature", orientation="h",
            title="Top Global Risk Drivers (Mean |SHAP|)",
            color_discrete_sequence=["#14B8A6"],
        )
        fig_shap.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="", xaxis_title="SHAP Impact")
        st.plotly_chart(fig_shap, use_container_width=True)

    # Row 2: Multi-Line Trend + Comorbidity Donut + Treemap
    c4, c5, c6 = st.columns([1.3, 1.0, 1.3])

    with c4:
        filtered["BMI_Band"] = pd.cut(
            filtered["BMI"], bins=[0, 18.5, 25, 30, 35, 100],
            labels=["Underweight", "Normal", "Overweight", "Obese I", "Obese II+"]
        )
        bmi_trend = (
            filtered.groupby(["BMI_Band", "Exercise"], observed=False, as_index=False)["Predicted_Risk_Pct"].mean()
        )
        fig_line = px.line(
            bmi_trend, x="BMI_Band", y="Predicted_Risk_Pct", color="Exercise", markers=True,
            title="Predicted Risk Trajectory Across BMI & Exercise",
            color_discrete_sequence=["#F97316", "#14B8A6"],
        )
        fig_line.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Risk %")
        st.plotly_chart(fig_line, use_container_width=True)

    with c5:
        diab_counts = filtered.groupby("Diabetes", as_index=False)["Predicted_Risk_Pct"].mean()
        fig_diab = px.pie(
            diab_counts, names="Diabetes", values="Predicted_Risk_Pct", hole=0.58,
            title="Relative Risk Share by Glycemic Status",
            color_discrete_sequence=["#14B8A6", "#F97316", "#38BDF8", "#64748B"],
        )
        fig_diab.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_diab, use_container_width=True)

    with c6:
        tree_df = (
            filtered.groupby(["General_Health", "Checkup"], as_index=False)
            .agg(Patients=("Actual_CVD", "count"), Avg_Risk=("Predicted_Risk_Pct", "mean"))
        )
        fig_tree = px.treemap(
            tree_df, path=["General_Health", "Checkup"], values="Patients",
            color="Avg_Risk", color_continuous_scale=["#0F766E", "#14B8A6", "#F97316"],
            title="Population Segment Map (Size = Cohort, Color = Risk %)",
        )
        fig_tree.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_tree, use_container_width=True)

# ==============================================================================
# TAB 2: LIVE PATIENT CLINICAL RISK & LOCAL SHAP EXPLAINER
# ==============================================================================
with tab_sim:
    st.subheader("Interactive Patient Risk Scoring & Local SHAP Attribution")
    col_in, col_out = st.columns([1.1, 1.2])

    with col_in:
        r1, r2 = st.columns(2)
        with r1:
            age_cat = st.selectbox("Age Category", meta["categories"]["Age_Category"], index=8)
            sex = st.selectbox("Sex", meta["categories"]["Sex"])
            gen_health = st.selectbox("General Health", meta["categories"]["General_Health"], index=2)
            checkup = st.selectbox("Last Routine Checkup", meta["categories"]["Checkup"])
            exercise = st.selectbox("Regular Exercise", meta["categories"]["Exercise"])
            smoking = st.selectbox("Smoking History", meta["categories"]["Smoking_History"])
            diabetes = st.selectbox("Diabetes Status", meta["categories"]["Diabetes"])
        with r2:
            skin_cancer = st.selectbox("Skin Cancer History", meta["categories"]["Skin_Cancer"])
            other_cancer = st.selectbox("Other Cancer History", meta["categories"]["Other_Cancer"])
            depression = st.selectbox("Depression History", meta["categories"]["Depression"])
            arthritis = st.selectbox("Arthritis History", meta["categories"]["Arthritis"])
            height_cm = st.slider("Height (cm)", 140.0, 210.0, 172.0)
            weight_kg = st.slider("Weight (kg)", 40.0, 160.0, 82.0)
            alcohol = st.slider("Alcohol Drinks / Month", 0.0, 30.0, 4.0)

        f1, f2, f3 = st.columns(3)
        fruit = f1.slider("Fruit Servings / Mo", 0.0, 120.0, 30.0)
        veg = f2.slider("Green Veg / Mo", 0.0, 120.0, 25.0)
        fried = f3.slider("Fried Potato / Mo", 0.0, 60.0, 6.0)

    bmi_val = round(weight_kg / ((height_cm / 100) ** 2), 2)
    patient_row = pd.DataFrame([{
        "General_Health": gen_health,
        "Checkup": checkup,
        "Exercise": exercise,
        "Skin_Cancer": skin_cancer,
        "Other_Cancer": other_cancer,
        "Depression": depression,
        "Diabetes": diabetes,
        "Arthritis": arthritis,
        "Sex": sex,
        "Age_Category": age_cat,
        "Height_(cm)": height_cm,
        "Weight_(kg)": weight_kg,
        "BMI": bmi_val,
        "Smoking_History": smoking,
        "Alcohol_Consumption": alcohol,
        "Fruit_Consumption": fruit,
        "Green_Vegetables_Consumption": veg,
        "FriedPotato_Consumption": fried,
        "Alcohol_Risk_Flag": int(alcohol > 14),
        "Diet_Quality_Score": fruit + veg - fried,
    }])

    prob_pct = float(pipeline.predict_proba(patient_row)[0, 1] * 100)
    threshold_pct = meta["optimal_threshold_pct"]

    with col_out:
        m1, m2, m3 = st.columns(3)
        m1.metric("Calibrated CVD Risk", f"{prob_pct:.1f}%")
        m2.metric("Computed BMI", f"{bmi_val:.1f}")
        status = "ELEVATED (Refer)" if prob_pct >= threshold_pct else "BELOW THRESHOLD"
        m3.metric("Clinical Decision", status)

        # Compute local SHAP values for this patient
        patient_trans = preprocessor.transform(patient_row)
        local_shap = explainer.shap_values(patient_trans)
        if isinstance(local_shap, list):
            local_shap = local_shap[1]
        local_shap = local_shap[0]

        contrib_df = pd.DataFrame({
            "Feature": feature_order,
            "SHAP_Contribution": local_shap,
        }).reindex(np.argsort(np.abs(local_shap))[-10:])

        contrib_df["Direction"] = np.where(
            contrib_df["SHAP_Contribution"] >= 0, "Increases Risk", "Reduces Risk"
        )

        fig_local = px.bar(
            contrib_df, x="SHAP_Contribution", y="Feature", color="Direction", orientation="h",
            title="Patient-Specific SHAP Risk Drivers (Top 10 Factors)",
            color_discrete_map={"Increases Risk": "#F97316", "Reduces Risk": "#14B8A6"},
        )
        fig_local.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_local, use_container_width=True)