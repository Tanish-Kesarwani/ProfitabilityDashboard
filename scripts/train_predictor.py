# scripts/train_predictor.py
"""
Train a calibrated XGBoost classifier that predicts P(loss) for orders.
Saves an artifact at models/profit_predictor_xgb.pkl and a report JSON.
Run: python scripts/train_predictor.py
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier

# CONFIG
DATA_DIR = Path("data")
OUT_DIR = Path("models")
OUT_DIR.mkdir(parents=True, exist_ok=True)
IN_FILE_CANDIDATES = [
    DATA_DIR / "cleaned_profit_data_normalized.csv",
    DATA_DIR / "cleaned_profit_data.csv",
    DATA_DIR / "merged_final.csv",
]
IN_FILE = None
for c in IN_FILE_CANDIDATES:
    if c.exists():
        IN_FILE = c
        break
if IN_FILE is None:
    raise FileNotFoundError("No input CSV found in data/. Put merged_final.csv or cleaned_profit_data_normalized.csv")

print("Using dataset:", IN_FILE)

# 1) Load
df = pd.read_csv(IN_FILE, parse_dates=["order_date"], low_memory=False)

# 2) Label
if "profit" not in df.columns:
    raise ValueError("profit column not found in dataset. Ensure phase-1 merged dataset has profit.")
df["loss_flag"] = (df["profit"] <= 0).astype(int)

# 3) Basic feature engineering (tweak as needed)
df["route"] = df.get("origin", "").astype(str) + "->" + df.get("destination", "").astype(str)
if "order_date" in df.columns:
    df["day_of_week"] = pd.to_datetime(df["order_date"], errors="coerce").dt.dayofweek.fillna(0).astype(int)
else:
    df["day_of_week"] = 0

# Candidate features (based on your merged columns). We'll only use features that exist.
candidate_features = [
    "revenue", "order_value_inr", "priority_level", "product_category", "special_handling",
    "distance_km", "cost_per_km", "fuel_cost", "labor_cost", "vehicle_maintenance",
    "packaging_cost", "toll_charges_inr", "traffic_delay_minutes", "weather_impact",
    "carrier", "route", "customer_segment", "day_of_week", "order_date"
]
features = [f for f in candidate_features if f in df.columns and f != "order_date"]
print("Using feature candidates:", features)

X = df[features].copy()
y = df["loss_flag"]

# 4) Split numeric and categorical
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

# Decide low/high cardinality
low_card = [c for c in cat_cols if X[c].nunique() <= 20]
high_card = [c for c in cat_cols if c not in low_card]

print("Numeric cols:", num_cols)
print("Low-card categorical:", low_card)
print("High-card categorical:", high_card)

# 5) Frequency encode high-card columns (save maps)
freq_maps = {}
for c in high_card:
    # treat NaN as 'Unknown'
    s = X[c].fillna("Unknown").astype(str)
    fmap = s.value_counts(normalize=True).to_dict()
    freq_maps[c] = fmap
    X[c + "_freq"] = s.map(fmap).fillna(0.0)
# drop original high-cardicals
X.drop(columns=high_card, inplace=True, errors="ignore")

# final numeric columns for pipeline
num_cols_final = [c for c in num_cols if c in X.columns] + [c + "_freq" for c in high_card if c + "_freq" in X.columns]
cat_low_final = [c for c in low_card if c in X.columns]

print("Final numeric cols:", num_cols_final)
print("Final low-card cats:", cat_low_final)

# 6) Preprocess pipeline
num_transformer = Pipeline([("imputer", SimpleImputer(strategy="median"))])
cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False))
])
preprocessor = ColumnTransformer(transformers=[
    ("num", num_transformer, num_cols_final),
    ("cat", cat_transformer, cat_low_final)
], remainder="drop")

# 7) XGBoost classifier
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)

pipe = Pipeline([
    ("pre", preprocessor),
    ("clf", xgb)
])

# 8) Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# 9) Fit pipeline (base)
print("Fitting pipeline (this may take a bit)...")
pipe.fit(X_train, y_train)
print("Base pipeline trained.")

# 10) Calibrate probabilities using sigmoid (Platt)
print("Calibrating classifier (CalibratedClassifierCV, cv=5, method='sigmoid') ...")
cal = CalibratedClassifierCV(pipe, method="sigmoid", cv=5)
cal.fit(X_train, y_train)
print("Calibration complete.")

# 11) Evaluate
y_prob = cal.predict_proba(X_test)[:, 1]
roc = roc_auc_score(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)
brier = brier_score_loss(y_test, y_prob)

print(f"ROC AUC: {roc:.4f}")
print(f"Avg Precision (PR AUC): {ap:.4f}")
print(f"Brier score: {brier:.4f}")

# Top-k capture (business)
test_df = X_test.copy()
test_df["_y"] = y_test.values
# map loss amounts (use absolute negative profits)
profit_test = df.loc[y_test.index, "profit"] if "profit" in df.columns else pd.Series(0.0, index=y_test.index)
loss_amounts = profit_test.clip(upper=0).abs().fillna(0.0)
test_df["_loss_amt"] = loss_amounts.values
test_df["_prob"] = y_prob
s = test_df.sort_values("_prob", ascending=False)
total_loss = test_df["_loss_amt"].sum()
print("Total historical loss in test set:", total_loss)
for k in [0.01, 0.05, 0.10, 0.20]:
    top_n = max(1, int(len(s) * k))
    captured_loss = s["_loss_amt"].iloc[:top_n].sum()
    pct = (captured_loss / total_loss) * 100 if total_loss > 0 else 0.0
    print(f"Top {k*100:.0f}% captures {pct:.1f}% of total loss (top {top_n} rows)")

# 12) Save artifact (model + freq maps + meta)
artifact = {
    "model": cal,
    "freq_maps": freq_maps,
    "features": X.columns.tolist(),
    "num_cols_final": num_cols_final,
    "low_card": cat_low_final,
    "high_card": high_card
}
joblib.dump(artifact, OUT_DIR / "profit_predictor_xgb.pkl")
print("Saved model artifact to models/profit_predictor_xgb.pkl")

# 13) Save report
report = {
    "dataset": str(IN_FILE),
    "trained_at": pd.Timestamp.now().isoformat(),
    "roc_auc": float(roc),
    "average_precision": float(ap),
    "brier_score": float(brier),
    "total_test_loss": float(total_loss)
}
with open(OUT_DIR / "profit_model_report.json", "w") as f:
    json.dump(report, f, indent=2)
print("Saved training report to models/profit_model_report.json")

print("Training script finished.")
