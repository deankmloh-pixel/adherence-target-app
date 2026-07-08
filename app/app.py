"""
AEGIS Project 2 -- Medication Adherence Risk Explorer
A Streamlit wrapper around the retrained models, built to test model
behaviour on real inputs (not to optimize accuracy -- see the About tab).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent.parent
MODEL_DIR = BASE / "models"

st.set_page_config(page_title="AEGIS | Medication Adherence Risk Explorer", page_icon="\U0001F48A", layout="wide")

MODEL_FILES = {
    "Gradient Boosting (production model)": "gradient_boosting.joblib",
    "Random Forest": "random_forest.joblib",
    "Extra Trees": "extra_trees.joblib",
}

FEATURE_COLUMNS = [
    "AGE", "ANNUALCONTRIBUTION", "ANNUALCLAIMAMOUNT", "UNITSTOTAL",
    "GENDER_M", "SCHEMETYPE_MEDIUM", "SCHEMETYPE_PREMIUM",
    "DIAGNOSIS_HYPERTENSION", "COVERTYPE_STANDARD",
    "COMORBIDITY_NO_COMORBIDITY", "COMPLICATIONDEVELOPMENT_NO_COMPLICATION",
]


@st.cache_resource
def load_model(filename):
    return joblib.load(MODEL_DIR / filename)


@st.cache_data
def load_results():
    with open(MODEL_DIR / "results.json") as f:
        return pd.DataFrame(json.load(f))


@st.cache_data
def load_importance():
    return pd.read_csv(MODEL_DIR / "feature_importance_rebuilt.csv", index_col=0)


def build_feature_row(age, gender, scheme_type, diagnosis, cover_type, comorbidity, complication, annual_contribution, annual_claim_amount, units_total):
    row = {
        "AGE": age,
        "ANNUALCONTRIBUTION": annual_contribution,
        "ANNUALCLAIMAMOUNT": annual_claim_amount,
        "UNITSTOTAL": units_total,
        "GENDER_M": 1 if gender == "Male" else 0,
        "SCHEMETYPE_MEDIUM": 1 if scheme_type == "Medium" else 0,
        "SCHEMETYPE_PREMIUM": 1 if scheme_type == "Premium" else 0,
        "DIAGNOSIS_HYPERTENSION": 1 if diagnosis == "Hypertension" else 0,
        "COVERTYPE_STANDARD": 1 if cover_type == "Standard" else 0,
        "COMORBIDITY_NO_COMORBIDITY": 1 if comorbidity == "No comorbidity" else 0,
        "COMPLICATIONDEVELOPMENT_NO_COMPLICATION": 1 if complication == "No complication" else 0,
    }
    return pd.DataFrame([row])[FEATURE_COLUMNS]


st.title("AEGIS — Medication Adherence Risk Explorer")
st.caption(
    "Project 2 of the AEGIS decision-support portfolio. Predicts medication "
    "non-adherence risk for diabetes / hypertension patients from insurance "
    "claims data. Built to test model behaviour on real inputs -- **accuracy "
    "is not the goal of this app**; see the About tab for why."
)

tab_single, tab_batch, tab_compare, tab_about = st.tabs(
    ["Single patient", "Batch (CSV)", "Model comparison", "About this app"]
)

with st.sidebar:
    st.header("Model")
    model_choice = st.selectbox("Choose a model", list(MODEL_FILES.keys()), index=0)
    model = load_model(MODEL_FILES[model_choice])
    st.caption(
        "Decision Tree and Logistic Regression were evaluated during "
        "development (see the Model comparison tab) but aren't offered here "
        "for live prediction -- Logistic Regression collapses to a single "
        "class and Decision Tree's single-path confidence can look "
        "misleadingly certain on individual patients."
    )

with tab_single:
    st.subheader("Enter patient details")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", min_value=0, max_value=110, value=55)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        diagnosis = st.radio("Primary diagnosis", ["Diabetes", "Hypertension"], horizontal=True)
    with c2:
        scheme_type = st.selectbox("Insurance scheme type", ["Basic", "Medium", "Premium"], index=1)
        cover_type = st.radio("Cover type", ["Standard", "Comprehensive"], horizontal=True)
        comorbidity = st.radio("Comorbidity", ["No comorbidity", "Has comorbidity"], horizontal=True)
        complication = st.radio("Complication development", ["No complication", "Has complication"], horizontal=True)
    with c3:
        annual_contribution = st.number_input("Annual contribution (claims currency)", min_value=0.0, value=800000.0, step=10000.0, format="%.2f")
        annual_claim_amount = st.number_input("Annual claim amount", min_value=0.0, value=100000.0, step=1000.0, format="%.2f")
        units_total = st.number_input("Total medication units (annual)", min_value=0.0, value=600.0, step=10.0)

    if st.button("Predict adherence risk", type="primary"):
        X = build_feature_row(age, gender, scheme_type, diagnosis, cover_type, comorbidity, complication, annual_contribution, annual_claim_amount, units_total)
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0][1] if hasattr(model, "predict_proba") else None

        st.divider()
        col_a, col_b = st.columns([1, 2])
        with col_a:
            if pred == 1:
                st.error("Prediction: **NON-ADHERENT** (at risk)")
            else:
                st.success("Prediction: **ADHERENT**")
            if proba is not None:
                st.metric("Predicted probability of non-adherence", f"{proba:.1%}")
        with col_b:
            st.dataframe(X.T.rename(columns={0: "value"}), use_container_width=True)

with tab_batch:
    st.subheader("Score a CSV of patients")
    st.caption(
        "Upload a CSV with columns: AGE, ANNUALCONTRIBUTION, ANNUALCLAIMAMOUNT, "
        "UNITSTOTAL, GENDER_M, SCHEMETYPE_MEDIUM, SCHEMETYPE_PREMIUM, "
        "DIAGNOSIS_HYPERTENSION, COVERTYPE_STANDARD, COMORBIDITY_NO_COMORBIDITY, "
        "COMPLICATIONDEVELOPMENT_NO_COMPLICATION (the same one-hot schema the "
        "model was trained on). The *_M / *_STANDARD / *_HYPERTENSION / "
        "*_NO_COMORBIDITY / *_NO_COMPLICATION columns should be 0/1."
    )
    uploaded = st.file_uploader("Upload patient CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            X_batch = batch_df[FEATURE_COLUMNS]
            preds = model.predict(X_batch)
            probs = model.predict_proba(X_batch)[:, 1] if hasattr(model, "predict_proba") else np.full(len(X_batch), np.nan)
            out = batch_df.copy()
            out["predicted_nonadherent"] = preds
            out["nonadherence_probability"] = probs
            st.write(f"Scored {len(out)} patients. Flagged as at-risk: {int(preds.sum())} ({preds.mean():.1%})")
            st.dataframe(out, use_container_width=True)
            st.download_button("Download scored CSV", out.to_csv(index=False).encode("utf-8"), "scored_patients.csv", "text/csv")

with tab_compare:
    st.subheader("How the 5 candidate models compared during development")
    st.caption(
        "All 5 models trained in `train.py` are shown here for transparency, "
        "even though only Gradient Boosting, Random Forest, and Extra Trees "
        "are offered for live prediction above."
    )
    results = load_results()
    display = results[["model", "accuracy", "precision_nonadherent", "recall_nonadherent", "f1_nonadherent"]].copy()
    display.columns = ["Model", "Accuracy", "Precision (non-adherent)", "Recall (non-adherent)", "F1 (non-adherent)"]
    for col in display.columns[1:]:
        display[col] = display[col].map(lambda v: f"{v:.1%}")
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.info(
        "Gradient Boosting is the production model, matching the original "
        "project's choice. Logistic Regression's accuracy looks respectable "
        "at a glance but its precision/recall for the adherent class are 0% "
        "-- it never predicts that class at all, which is why it isn't "
        "offered for live prediction. Decision Tree's aggregate metrics "
        "(76.3% accuracy, 0.80 F1) are actually close to Extra Trees -- it "
        "was left out of the live tool because single trees can return "
        "100% confidence on individual patients that lands on a pure leaf, "
        "which reads as overconfident even when the model's overall "
        "performance is reasonable."
    )

    st.subheader("What drives the prediction (Random Forest feature importance)")
    importance = load_importance()
    st.bar_chart(importance)
    st.caption(
        "Total medication units and annual claim amount dominate the "
        "prediction, with age a distant third. Demographic and coverage "
        "variables each contribute only a small share individually -- the "
        "same pattern reported in the original case study."
    )

with tab_about:
    st.markdown(
        """
### What this app is (and isn't)

This is a **testing wrapper**, not a validated clinical or underwriting tool.
The point of this phase of the AEGIS portfolio is to see how the chosen
model behaves on real inputs in something simple and interactive -- the
same spirit as the Project 3 model-comparison demo and the Project 4
desktop app.

**No trained model or cleaning script survived from the original project
run.** This app's models were retrained from scratch on the recovered
"Final Prepared Dataset" (24,084 patients, 11 features), which is itself
the cleaned/merged output of the original data-preparation notebook. The
retrained Random Forest's feature importances match the original project's
feature_importance.csv to several decimal places, and Logistic Regression
reproduces the exact same collapse-to-majority-class behaviour reported in
the original case study -- both are strong signals that this rebuild is
faithful to the original analysis, even though the exact trained model
objects are gone.

**Data source:** Kanyongo, Moyo, Ezugwu & Fonou Dombeu, "Dataset for
analysing medication adherence among diabetes and hypertension patients,"
Mendeley Data, DOI 10.17632/zkp7sbbx64.2 (CC0).

**Target framing:** the model predicts the probability a patient is
**non-adherent** (the higher-risk class for care management purposes), not
the probability of adherence.
        """
    )
