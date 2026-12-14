import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .config import FEATURES, DATA_PROCESSED, MODELS, REPORTS
from .data import load_feature_csv
from .adaptation import CORAL, rbf_mmd

def metrics(y_true, pred, prob):
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix": confusion_matrix(y_true, pred).tolist()
    }

def run_experiments(csv_path=None):
    path = csv_path or DATA_PROCESSED / "demo_features.csv"
    df = load_feature_csv(path)
    if "domain" not in df:
        raise ValueError("CSV must contain a domain column with source and target values.")
    source = df[df.domain == "source"].copy()
    target = df[df.domain == "target"].copy()
    if source.empty or target.empty:
        raise ValueError("Need rows with domain='source' and domain='target'.")
    sx_train, sx_test, sy_train, sy_test = train_test_split(
        source[FEATURES], source.label, test_size=.25, random_state=42, stratify=source.label
    )
    tx_train, tx_test, ty_train, ty_test = train_test_split(
        target[FEATURES], target.label, test_size=.25, random_state=42, stratify=target.label
    )
    scaler = StandardScaler()
    sx_train_s = scaler.fit_transform(sx_train)
    sx_test_s = scaler.transform(sx_test)
    tx_train_s = scaler.transform(tx_train)
    tx_test_s = scaler.transform(tx_test)

    model = GradientBoostingClassifier(random_state=42)
    model.fit(sx_train_s, sy_train)
    source_result = metrics(sy_test, model.predict(sx_test_s), model.predict_proba(sx_test_s)[:, 1])
    target_before = metrics(ty_test, model.predict(tx_test_s), model.predict_proba(tx_test_s)[:, 1])

    coral = CORAL().fit(sx_train_s, tx_train_s)
    sx_coral = coral.transform_source(sx_train_s)
    adapted = GradientBoostingClassifier(random_state=42)
    adapted.fit(sx_coral, sy_train)
    target_after = metrics(ty_test, adapted.predict(tx_test_s), adapted.predict_proba(tx_test_s)[:, 1])

    rf = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")
    rf.fit(sx_train_s, sy_train)
    rf_target = metrics(ty_test, rf.predict(tx_test_s), rf.predict_proba(tx_test_s)[:, 1])

    result = {
        "source_same_domain": source_result,
        "target_without_adaptation": target_before,
        "target_with_coral": target_after,
        "target_random_forest_baseline": rf_target,
        "mmd_before": rbf_mmd(sx_train_s, tx_train_s),
        "mmd_after_coral": rbf_mmd(coral.transform_source(sx_train_s), tx_train_s),
        "features": FEATURES,
        "note": "Demonstration data are synthetic unless replaced with real, consistently labelled bearing features."
    }
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "features": FEATURES}, MODELS / "baseline.joblib")
    joblib.dump({"model": adapted, "scaler": scaler, "coral": coral, "features": FEATURES}, MODELS / "coral_model.joblib")
    (REPORTS / "experiment_results.json").write_text(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()
    print(json.dumps(run_experiments(args.csv), indent=2))
