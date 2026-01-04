import streamlit as st
import pandas as pd
import json
import plotly.express as px

st.set_page_config(page_title="Résultats", layout="wide")
st.title("Comparaison des modèles")

import os




project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_path = os.path.join(project_root, "notebooks")


with open(os.path.join(data_path, "rf_metrics.json"), "r", encoding="utf-8") as f:
    rf_metrics = json.load(f)

with open(os.path.join(data_path, "mlp_metrics.json"), "r", encoding="utf-8") as f:
    mlp_metrics = json.load(f)



comparison_df = pd.DataFrame([
    {
        "Model": rf_metrics["model"],
        "Accuracy": rf_metrics["accuracy"],
        "F1 (weighted)": rf_metrics["f1_weighted"],
        "F1 (macro)": rf_metrics["f1_macro"]
    },
    {
        "Model": mlp_metrics["model"],
        "Accuracy": mlp_metrics["accuracy"],
        "F1 (weighted)": mlp_metrics["f1_weighted"],
        "F1 (macro)": mlp_metrics["f1_macro"]
    }
])

st.subheader("Scores globaux")
st.dataframe(comparison_df)


metrics_long = comparison_df.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)

fig1 = px.bar(
    metrics_long,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    text="Score",
    title="Model Performance Comparison"
    
)
fig1.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)
fig1.update_layout(
    yaxis=dict(range=[0, 1], title="Score"),
    xaxis_title="Metric",
    width=700,
    height=400
)
st.plotly_chart(fig1, use_container_width=True)


per_class_df = pd.DataFrame({
    "Class": ["A", "B", "C"],
    "RandomForest": rf_metrics["f1_per_class"],
    "MLP": mlp_metrics["f1_per_class"]
}).melt(
    id_vars="Class",
    var_name="Model",
    value_name="F1-score"
)

fig2 = px.bar(
    per_class_df,
    x="Class",
    y="F1-score",
    color="Model",
    barmode="group",
    text="F1-score",
    title="Per-Class F1 Comparison"
)
fig2.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)
fig2.update_layout(
    yaxis=dict(range=[0, 1], title="F1-score"),
    xaxis_title="Class",
    width=600,
    height=400
)
st.plotly_chart(fig2, use_container_width=True)
