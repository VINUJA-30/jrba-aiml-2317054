\
# AI-assisted (ChatGPT), checked by me.
import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from prep import load_raw, clean_customers

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps", "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = OneHotEncoder(handle_unknown="ignore")
    prep = ColumnTransformer([("num", numeric_pipe, numeric),
                              ("cat", categorical_pipe, categorical)])
    return Pipeline([("preprocessor", prep), ("model", model)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {"accuracy": round(accuracy_score(y_test, pred), 3),
            "precision": round(precision_score(y_test, pred, zero_division=0), 3),
            "recall": round(recall_score(y_test, pred, zero_division=0), 3),
            "f1": round(f1_score(y_test, pred, zero_division=0), 3),
            "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist()}


def group_report(y_true, y_pred, groups):
    frame = pd.DataFrame({"actual": list(y_true), "predicted": list(y_pred), "group": list(groups)})
    rows = []
    for group, part in frame.groupby("group", sort=True, dropna=False):
        positives = int((part["actual"] == 1).sum())
        found = int(((part["actual"] == 1) & (part["predicted"] == 1)).sum())
        rows.append({"group": group, "customers": len(part),
                     "actual_churn_pct": round(part["actual"].mean() * 100, 1),
                     "predicted_churn_pct": round(part["predicted"].mean() * 100, 1),
                     "recall": round(found / positives, 3) if positives else 0.0})
    if not rows:
        return pd.DataFrame(columns=["customers", "actual_churn_pct", "predicted_churn_pct", "recall"])
    return pd.DataFrame(rows).set_index("group")[["customers", "actual_churn_pct", "predicted_churn_pct", "recall"]]


def _write_model_card(results, cv_text, fairness):
    lines = ["# Model Card", "", "## 1. What the model does",
      "This project trains classification models to estimate whether a broadband customer will churn in the next month. It is an offline assessment prototype, not an automated decision system. A retention team could use a risk score to prioritize a voluntary service check-in.",
      "", "## 2. Data", "The model uses 600 cleaned customer records from the supplied fictional Malligai Fibernet dataset. It uses six numeric features and two service-related categorical features. Customer identifiers and location fields are excluded. The target is the recorded churn outcome. Missing speed values are imputed inside the training pipeline.",
      "", "## 3. Results", "| Model | Accuracy | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    lines += ["", f"Balanced logistic regression training-only 5-fold F1: {cv_text}.",
      "Recall is important because a missed churner represents an estimated ₹8,388 annual loss, while a retention call costs ₹50. The balanced logistic model should therefore be considered when the business wants to find more likely leavers, while also checking the extra false-positive calls and available retention capacity.",
      "", "## 4. Fairness check", "The test-set group report compares recall and churn rates for Urban and Rural customers. Similar actual churn percentages do not guarantee similar model recall. Differences can arise from feature distributions, sample sizes, and model errors even when location is not a model feature. MFN should investigate the causes, monitor group-level outcomes, and avoid using predictions to deny service or offers.",
      "", "## 5. Limitations and safe use", "The dataset is small, fictional, and limited to a single snapshot. Predictions are associations, not explanations of why a customer may leave. The leakage experiment uses final_bill_raised, which is generated as part of account closure and would not be available as a valid advance-warning feature; its unusually strong score is not a deployable result. Do not use this prototype for pricing, eligibility, service restriction, or decisions without human review. Validate on newer real-world data before any operational use.", ""]
    Path("MODEL_CARD.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    clean = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(clean)
    models = {
      "baseline": DummyClassifier(strategy="most_frequent"),
      "logistic": LogisticRegression(max_iter=1000),
      "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
      "tree": DecisionTreeClassifier(max_depth=4, random_state=42)}
    results, fitted = {}, {}
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe; results[name] = evaluate(pipe, X_test, y_test)
        print(f"{name}: {results[name]}")
    cv = cross_val_score(build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
                         X_train, y_train, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                         scoring="f1")
    cv_text = f"{cv.mean():.3f} ± {cv.std():.3f}"
    print(f"logistic_balanced 5-fold CV F1: {cv_text}")
    leak_features = FEATURES + ["final_bill_raised"]
    leak_train, leak_test, leak_y_train, leak_y_test = train_test_split(
        clean[leak_features], clean[TARGET], test_size=0.25, stratify=clean[TARGET], random_state=42)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000), categorical=CATEGORICAL + ["final_bill_raised"]).fit(leak_train, leak_y_train)
    results["leakage"] = evaluate(leak_pipe, leak_test, leak_y_test)
    print(f"leakage: {results['leakage']}")
    pred = fitted["logistic_balanced"].predict(X_test)
    fairness = group_report(y_test, pred, clean.loc[X_test.index, "area_type"])
    print("Group report (logistic_balanced):")
    print(fairness.to_string())
    out = Path("out"); out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_model_card(results, cv_text, fairness)
    return results


if __name__ == "__main__":
    main()
