import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from .config import MODELS, REPORTS, FEATURES, DATA_PROCESSED
from .data import load_feature_csv

def generate_shap(csv_path=None, max_samples=300):
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError("Install SHAP with: pip install shap") from exc
    bundle = joblib.load(MODELS / "baseline.joblib")
    model, scaler = bundle["model"], bundle["scaler"]
    path = csv_path or DATA_PROCESSED / "demo_features.csv"
    df = load_feature_csv(path)
    target = df[df.domain == "target"].sample(min(max_samples, len(df)), random_state=42)
    x = scaler.transform(target[FEATURES])
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x)
    if isinstance(values, list):
        values = values[1]
    elif getattr(values, "ndim", 0) == 3:
        values = values[:, :, 1]
    REPORTS.mkdir(exist_ok=True)
    shap.summary_plot(values, target[FEATURES], show=False)
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()
    local = shap.Explanation(
        values=values[0],
        base_values=float(np.ravel(explainer.expected_value)[-1]),
        data=target[FEATURES].iloc[0].values,
        feature_names=FEATURES
    )
    shap.plots.waterfall(local, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_local.png", dpi=180, bbox_inches="tight")
    plt.close()
    return [REPORTS / "shap_summary.png", REPORTS / "shap_local.png"]

if __name__ == "__main__":
    print(generate_shap())
