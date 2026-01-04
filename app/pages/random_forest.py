import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import os


st.set_page_config(page_title="RandomForest", layout="wide")
st.title("RandomForest – Résultats")

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_path = os.path.join(project_root, "notebooks")



with open(os.path.join(data_path, "rf_metrics.json"), "r", encoding="utf-8") as f:
    rf_results = json.load(f)


st.subheader("Scores globaux")
df_global = pd.DataFrame({
    "Metric": ["Accuracy", "F1 (weighted)", "F1 (macro)"],
    "Score": [rf_results["accuracy"], rf_results["f1_weighted"], rf_results["f1_macro"]]
})
st.dataframe(df_global)


y_true = np.array(rf_results["y_true"])
y_pred = np.array(rf_results["y_pred"])



st.subheader("F1-score par classe")
per_class_f1 = rf_results["f1_per_class"]
classes = [f"Class {i}" for i in range(len(per_class_f1))]

df_f1 = pd.DataFrame({
    "Class": classes,
    "F1-score": per_class_f1
})
st.dataframe(df_f1)

fig_f1 = px.bar(
    df_f1,
    x="Class",
    y="F1-score",
    text="F1-score",
    title="Per-Class F1 Score",
    color_discrete_sequence=["#0D47A1"]  
)
fig_f1.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)
fig_f1.update_layout(
    yaxis=dict(range=[0, 1], title="F1-score"),
    xaxis_title="Class",
    width=600,
    height=400
)
st.plotly_chart(fig_f1, use_container_width=True)



st.subheader("Matrice de confusion")
y_true = rf_results["y_true"]
y_pred = rf_results["y_pred"]


precision, recall, _, _ = precision_recall_fscore_support(y_true, y_pred)

classes = np.unique(y_true)  
pr_df = pd.DataFrame({
    "Class": classes,
    "Precision": precision,
    "Recall": recall
}).melt(
    id_vars="Class",
    var_name="Metric",
    value_name="Score"
)

cm = confusion_matrix(y_true, y_pred)

fig_cm = px.imshow(
    cm,
    text_auto=True,
    color_continuous_scale="Blues",
    labels=dict(
        x="Predicted label",
        y="True label",
        color="Count"
    ),
    title="Confusion Matrix"
)
fig_cm.update_layout(width=600, height=500)
st.plotly_chart(fig_cm, use_container_width=True)


st.subheader("Precision vs Recall par classe")
precision, recall, _, _ = precision_recall_fscore_support(
    y_true, y_pred
)

pr_df = pd.DataFrame({
    "Class": classes,
    "Precision": precision,
    "Recall": recall
}).melt(
    id_vars="Class",
    var_name="Metric",
    value_name="Score"
)

fig_pr = px.bar(
    pr_df,
    x="Class",
    y="Score",
    color="Metric",
    barmode="group",
    text="Score",
    title="Precision vs Recall per Class"
)
fig_pr.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)
fig_pr.update_layout(
    yaxis=dict(range=[0, 1], title="Score"),
    xaxis_title="Class",
    width=700,
    height=400
)
st.plotly_chart(fig_pr, use_container_width=True)
