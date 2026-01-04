import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
import os


st.set_page_config(page_title="Clustering", layout="wide")
st.title("Clustering – Résultats")


project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_path = os.path.join(project_root, "notebooks")

with open(os.path.join(data_path, "clustering_metrics.json"), "r", encoding="utf-8") as f:
    metrics = json.load(f)


st.subheader("Distribution des Clusters")
cluster_dist = metrics.get("Cluster Distribution", {})


cluster_dist_int = {int(k): v for k, v in cluster_dist.items()}
total = sum(cluster_dist_int.values())

df_clusters = pd.DataFrame({
    "Cluster": [f"Cluster {k}" for k in sorted(cluster_dist_int.keys())],
    "Count": [cluster_dist_int[k] for k in sorted(cluster_dist_int.keys())]
})
df_clusters["Percentage"] = df_clusters["Count"] / total * 100
st.dataframe(df_clusters)


fig_dist = px.bar(
    df_clusters,
    x="Cluster",
    y="Count",
    text="Percentage",
    title="Répartition des échantillons par cluster",
    color_discrete_sequence=px.colors.qualitative.Set2
)
fig_dist.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside"
)
fig_dist.update_layout(yaxis_title="Nombre d'échantillons")
st.plotly_chart(fig_dist, use_container_width=True)


st.subheader("Métriques de qualité du clustering")
metrics_values = {
    "Silhouette Score": metrics.get("Silhouette Score", 0),
    "Davies-Bouldin": metrics.get("Davies-Bouldin Index", 0),
    "Calinski-Harabasz": metrics.get("Calinski-Harabasz Score", 0)
}

df_metrics = pd.DataFrame({
    "Metric": list(metrics_values.keys()),
    "Value": list(metrics_values.values())
})
st.dataframe(df_metrics)



normalized = {
    "Silhouette Score": (metrics_values["Silhouette Score"] + 1) / 2,
    "Davies-Bouldin": max(0, 1 - metrics_values["Davies-Bouldin"]/3),
    "Calinski-Harabasz": min(metrics_values["Calinski-Harabasz"]/10000, 1)
}

colors = {"Silhouette Score": '#FFC107', "Davies-Bouldin": '#FF9800', "Calinski-Harabasz": '#4CAF50'}

fig_metrics = go.Figure()
for metric_name, val in metrics_values.items():
    norm_val = normalized[metric_name]
    fig_metrics.add_trace(go.Bar(
        y=[metric_name],
        x=[1.0],
        orientation='h',
        marker=dict(color='lightgray', opacity=0.3),
        showlegend=False
    ))
    
    fig_metrics.add_trace(go.Bar(
        y=[metric_name],
        x=[norm_val],
        orientation='h',
        marker=dict(color=colors[metric_name], opacity=0.8),
        text=f'{val:.4f}' if val < 100 else f'{val:.0f}',
        textposition='outside',
        showlegend=False
    ))

fig_metrics.update_layout(
    title="Qualité du Clustering - Métriques",
    xaxis_title="Score Normalisé",
    barmode='overlay',
    xaxis=dict(range=[0, 1.3]),
    height=400,
    width=800
)
st.plotly_chart(fig_metrics, use_container_width=True)
