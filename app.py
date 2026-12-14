import json
import pandas as pd
import streamlit as st
import plotly.express as px
from src.review3.config import DATA_PROCESSED, REPORTS, FEATURES
from src.review3.data import prepare_demo_data
from src.review3.train import run_experiments
from src.review3.config import MODELS

st.set_page_config(page_title="Digital Twin Predictive Maintenance", layout="wide")
st.title("Digital Twin-Based Predictive Maintenance")
st.caption("Review 3 demonstration: cross-domain adaptation, explainability and edge benchmarking")

data_path = DATA_PROCESSED / "demo_features.csv"
if not data_path.exists():
    prepare_demo_data()

df = pd.read_csv(data_path)
c1, c2, c3 = st.columns(3)
c1.metric("Available records", f"{len(df):,}")
c2.metric("Domains", df["domain"].nunique())
c3.metric("Machines", df["machine_id"].nunique())

st.subheader("Machine telemetry")
machine = st.selectbox("Select machine", sorted(df.machine_id.unique()))
machine_df = df[df.machine_id == machine].copy()
feature = st.selectbox("Sensor feature", FEATURES, index=2)
st.plotly_chart(px.line(machine_df, x="timestamp", y=feature, title=f"{feature} over time"), use_container_width=True)

st.subheader("Cross-domain experiment")
if st.button("Run training and evaluation", type="primary"):
    with st.spinner("Training baseline and CORAL-adapted models..."):
        result = run_experiments(data_path)
    st.success("Experiment completed.")
    st.json(result)

result_path = REPORTS / "experiment_results.json"
if result_path.exists():
    result = json.loads(result_path.read_text())
    rows = []
    for key, label in [
        ("source_same_domain", "Source: same domain"),
        ("target_without_adaptation", "Target: no adaptation"),
        ("target_with_coral", "Target: CORAL"),
        ("target_random_forest_baseline", "Target: Random Forest")
    ]:
        rows.append({"Experiment": label, **{k: result[key][k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]}})
    st.dataframe(pd.DataFrame(rows).set_index("Experiment"), use_container_width=True)
    st.metric("MMD before adaptation", f"{result['mmd_before']:.4f}")
    st.metric("MMD after CORAL", f"{result['mmd_after_coral']:.4f}")

st.subheader("Explainability")
for name in ["shap_summary.png", "shap_local.png"]:
    path = REPORTS / name
    if path.exists():
        st.image(str(path), caption=name.replace("_", " ").replace(".png", "").title())

st.subheader("Edge benchmark")
bench_path = REPORTS / "benchmark_results.json"
if bench_path.exists():
    st.json(json.loads(bench_path.read_text()))
else:
    st.info("Run the benchmark command to populate edge performance metrics.")

st.info("Synthetic data are supplied for a reproducible software demonstration. Replace them with consistently prepared real bearing data before reporting research results.")
