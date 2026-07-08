# AEGIS Project 2 — Medication Adherence Risk Explorer

A Streamlit app that wraps a retrained model predicting medication
non-adherence risk for diabetes / hypertension patients, built from
healthcare insurance claims data. Part of the AEGIS decision-support
portfolio (see `app/app.py`'s "About this app" tab for the full framing).

**This phase is about testing model behaviour on real inputs, not chasing
accuracy** — matching the spirit of Project 3's model-comparison demo and
Project 4's desktop app.

## What's here

```
project2_adherence/
├── app/
│   └── app.py                  # the Streamlit app
├── models/
│   ├── gradient_boosting.joblib      # production model, selectable in app
│   ├── random_forest.joblib          # comparison model (max_depth=10), selectable in app
│   ├── extra_trees.joblib            # comparison model (max_depth=12), selectable in app
│   ├── feature_importance_rebuilt.csv
│   ├── feature_schema.json
│   └── results.json             # accuracy/precision/recall/F1 for all 5 trained models
├── data/
│   └── final_prepared_dataset.xlsx   # the 24,084-row training set used
├── train.py                     # retraining script (rerun anytime)
└── requirements.txt
```

## Why this needed retraining from scratch

No trained model or data-cleaning script survived from the original project
run. The `data/final_prepared_dataset.xlsx` file is the already-cleaned,
merged, one-hot-encoded output recovered from
`Documentation/Final Prepared Dataset - Diabetes and Hypertension Data.xlsx`
in the source project folder (itself the output of the original
data-preparation notebook — see that folder's `History.docx` for
provenance). `train.py` trains directly from this file; it does not
re-derive the merge from the raw `HTN Adherence Data.csv` /
`Diabetes Adherence Data.csv` files.

Two things confirm the rebuild is faithful to the original analysis even
though the original trained models are gone:

1. The rebuilt Random Forest's feature importances match the original
   project's `feature_importance.csv` almost exactly (same random seed,
   same split).
2. Logistic Regression reproduces the exact collapse reported in the
   original case study: it predicts "non-adherent" for every single patient
   in the test set (0% precision/recall for the adherent class), while
   still showing ~60% accuracy because ~60% of patients really are
   non-adherent.

Gradient Boosting (the production model) scored 81.86% accuracy on this
rebuild, versus 81.98% in the original project — close enough to call it
a faithful reproduction, not an exact bit-for-bit match.

## Which models are live in the app

`train.py` still trains and scores all 5 models (Logistic Regression,
Decision Tree, Extra Trees, Random Forest, Gradient Boosting) and their
metrics are all shown on the "Model comparison" tab for transparency. Only
**Gradient Boosting, Random Forest, and Extra Trees** are offered in the
model dropdown for live single-patient / batch prediction:

- **Logistic Regression** collapses to predicting "non-adherent" for every
  patient (0% recall for the adherent class) — kept in the comparison
  table as an honest record, but not useful as a live predictor.
- **Decision Tree** actually scores reasonably (76.3% accuracy, 0.80 F1,
  close to Extra Trees) — it was left out of live prediction because a
  single tree can return 100% confidence on an individual patient simply by
  landing on a pure leaf, which reads as overconfident even though its
  aggregate performance is fine.

## Running locally

```bash
cd project2_adherence
pip install -r requirements.txt
streamlit run app/app.py
```

Then open the local URL Streamlit prints (defaults to
http://localhost:8501).

### Troubleshooting: `ModuleNotFoundError: No module named '_loss'`

If the Gradient Boosting model fails to load with this error, it's a
scikit-learn version mismatch, not a corrupted file — `gradient_boosting.joblib`
was verified to load cleanly under **scikit-learn 1.8.0** (now pinned exactly
in `requirements.txt`). If your virtual environment has a different version
installed (or a partial/broken install missing the compiled `_loss`
extension), reinstall cleanly:

```bash
pip uninstall -y scikit-learn
pip install --no-cache-dir -r requirements.txt
```

## Retraining

```bash
python3 train.py
```

Rewrites everything in `models/`. `random_forest` and `extra_trees` are
depth-capped (`max_depth=10` / `12`) purely to keep the serialized model
files small enough to ship (uncapped, they were 100–300MB with no accuracy
benefit — capped depth scored marginally *better* on held-out data).

## Data source

Kanyongo, W., Moyo, T., Ezugwu, A. E., & Fonou Dombeu, J. V. (2024).
"Dataset for analysing medication adherence among diabetes and hypertension
patients: Patient-level and medication refill data." Mendeley Data, V2.
DOI: 10.17632/zkp7sbbx64.2 (CC0 license).
