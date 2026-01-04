

# eda.py
import os
import streamlit as st
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, when, percentile_approx, hour, dayofweek, month, expr
from pyspark.sql.window import Window
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import builtins as bt

st.set_page_config(page_title="EDA - Energy Consumption", layout="wide")
st.title("Exploratory Data Analysis (EDA) - Spark Version")


@st.cache_resource
def init_spark():
    return SparkSession.builder.appName("EDA_App").getOrCreate()

spark = init_spark()


@st.cache_resource
def load_data_spark_parquet():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(project_root, "data/processed/data_sample")
    if not os.path.exists(data_path):
        return None
    df = spark.read.parquet(data_path)
    return df

df_raw = load_data_spark_parquet()
if df_raw is None or df_raw.rdd.isEmpty():
    st.warning("Aucune donnée disponible pour l'analyse.")
    st.stop()

st.session_state.df_classified = df_raw
st.success(f"Dataset Spark chargé : {df_raw.count():,} lignes, {len(df_raw.columns)} colonnes")


sample_fraction = min(19735, df_raw.count()) / df_raw.count()
pdf_before = df_raw.sample(fraction=sample_fraction, seed=42).toPandas()


st.subheader("Consommation avant nettoyage / traitement")

fig_box_before = px.box(
    pdf_before,
    y='Appliances',
    points='outliers',
    title='Boxplot Consommation avant nettoyage',
    color_discrete_sequence=['#2ecc71']
)
st.plotly_chart(fig_box_before, use_container_width=True)

fig_hist_before = px.histogram(
    pdf_before,
    x='Appliances',
    nbins=50,
    title='Histogramme Consommation avant nettoyage',
    color_discrete_sequence=["#3c6de7"]
)
st.plotly_chart(fig_hist_before, use_container_width=True)

st.subheader("Distribution par classe énergétique avant traitement")

all_classes = ['A','B','C']
colors_map = {'A':'#2ecc71','B':'#f1c40f','C':'#e67e22'}

if 'Energy_Class' not in pdf_before.columns:
    p33, p67 = pdf_before['Appliances'].quantile([0.33,0.67])
    pdf_before['Energy_Class'] = pd.cut(
        pdf_before['Appliances'],
        bins=[-float('inf'), p33, p67, float('inf')],
        labels=all_classes
    )

class_counts_before = pdf_before['Energy_Class'].value_counts().reindex(all_classes, fill_value=0)
class_percentages_before = (class_counts_before / len(pdf_before) * 100).round(1)

fig_class_before = go.Figure(data=[go.Bar(
    x=all_classes,
    y=class_counts_before.values,
    marker_color=[colors_map[c] for c in all_classes],
    text=[f"{v} ({p}%)" for v,p in zip(class_counts_before.values,class_percentages_before.values)],
    textposition='auto'
)])
fig_class_before.update_layout(title="Classes énergétiques avant nettoyage", template="plotly_white", showlegend=False)
st.plotly_chart(fig_class_before, use_container_width=True)

st.subheader("Top 10 corrélations avec Appliances (avant nettoyage)")
numeric_cols = pdf_before.select_dtypes(include=['float64','int64']).columns
correlations = pdf_before[numeric_cols].corrwith(pdf_before['Appliances']).sort_values(ascending=False)
top_corr_before = correlations.drop('Appliances').head(10)

fig_corr_before = go.Figure(data=[go.Bar(
    x=top_corr_before.values,
    y=top_corr_before.index,
    orientation='h',
    marker_color=['#e74c3c' if x<0 else '#27ae60' for x in top_corr_before.values],
    text=top_corr_before.values.round(3),
    textposition='auto'
)])
fig_corr_before.update_layout(title="Top 10 corrélations avant nettoyage", template="plotly_white")
st.plotly_chart(fig_corr_before, use_container_width=True)

st.subheader("Humidité / Température vs Consommation (avant nettoyage)")
if 'T1' in pdf_before.columns and 'RH_1' in pdf_before.columns:
    sample_viz = pdf_before.sample(n=bt.min(3000,len(pdf_before)), random_state=42)
    fig7 = make_subplots(rows=1, cols=2, subplot_titles=('Température vs Consommation', 'Humidité vs Consommation'))
    
    fig7.add_trace(go.Scatter(
        x=sample_viz['T1'], y=sample_viz['Appliances'],
        mode='markers',
        marker=dict(size=5, color=sample_viz['Appliances'], colorscale='Viridis', showscale=True, opacity=0.6),
        name='Température'
    ), row=1, col=1)

    fig7.add_trace(go.Scatter(
        x=sample_viz['RH_1'], y=sample_viz['Appliances'],
        mode='markers',
        marker=dict(size=5, color=sample_viz['Appliances'], colorscale='Plasma', showscale=False, opacity=0.6),
        name='Humidité'
    ), row=1, col=2)

    fig7.update_xaxes(title_text="Température (°C)", row=1, col=1)
    fig7.update_xaxes(title_text="Humidité Relative (%)", row=1, col=2)
    fig7.update_yaxes(title_text="Consommation (Wh)", row=1, col=1)
    fig7.update_yaxes(title_text="Consommation (Wh)", row=1, col=2)
    fig7.update_layout(title_text="Relations bivariées avant nettoyage", template='plotly_white', height=500)
    st.plotly_chart(fig7, use_container_width=True)


def add_energy_domain_features(df):
    if 'date' in df.columns:
        df = df.withColumn("hour", hour("date")) \
               .withColumn("day_of_week", dayofweek("date")) \
               .withColumn("month", month("date"))
        df = df.drop("date")
    else:
        st.warning("Colonne 'date' absente : features temporelles non créées.")
    df = df.withColumn("T_indoor_mean", expr("(T1+T2+T3+T4+T5+T6+T7+T8+T9)/9")) \
           .withColumn("RH_indoor_mean", expr("(RH_1+RH_2+RH_3+RH_4+RH_5+RH_6+RH_7+RH_8+RH_9)/9")) \
           .withColumn("Delta_T", col("T_indoor_mean")-col("T_out")) \
           .withColumn("Delta_RH", col("RH_indoor_mean")-col("RH_out")) \
           .withColumn("Temp_Humidity_Index", col("T_indoor_mean")*col("RH_indoor_mean")) \
           .withColumn("Wind_Temp_Interaction", col("Windspeed")*col("T_out")) \
           .withColumn("Pressure_Temp_Ratio", col("Press_mm_hg")/(col("T_out")+273.15))
    return df

def create_energy_class_percentile(df):
    percentiles = df.select(percentile_approx('Appliances',[0.33,0.67]).alias('p')).collect()[0]['p']
    p33,p67 = percentiles
    df = df.drop('Energy_Class') if 'Energy_Class' in df.columns else df
    df = df.withColumn('Energy_Class',
                       when(col('Appliances')<=p33,'A')
                       .when(col('Appliances')<=p67,'B')
                       .otherwise('C'))
    return df

def outliers_clip(df,k=3.0):
    numeric_cols = [f.name for f in df.schema.fields if str(f.dataType) in ['DoubleType()','IntegerType()'] and f.name != 'Energy_Class']
    for c in numeric_cols:
        q1,q3 = df.approxQuantile(c,[0.25,0.75],0.01)
        iqr = q3-q1
        lower,upper = q1-k*iqr, q3+k*iqr
        df = df.withColumn(c, when(col(c)<lower,lower).when(col(c)>upper,upper).otherwise(col(c)))
    return df

cols_to_drop = ["lights","rv2","Visibility"]
existing_cols = [c for c in cols_to_drop if c in df_raw.columns]
df_cleaned = df_raw.drop(*existing_cols) if existing_cols else df_raw
df_cleaned = create_energy_class_percentile(df_cleaned)
df_cleaned = add_energy_domain_features(df_cleaned)
df_cleaned = outliers_clip(df_cleaned,k=3.0)

pdf_after = df_cleaned.sample(fraction=sample_fraction, seed=42).toPandas()

st.subheader("✅ Consommation après nettoyage / traitement")

fig_box_after = px.box(pdf_after, y='Appliances', points='outliers',
                       title='Boxplot Consommation après nettoyage', color_discrete_sequence=['#2ecc71'])
st.plotly_chart(fig_box_after, use_container_width=True)

fig_hist_after = px.histogram(pdf_after, x='Appliances', nbins=50,
                              title='Histogramme Consommation après nettoyage', color_discrete_sequence=['#3c6de7'])
st.plotly_chart(fig_hist_after, use_container_width=True)

st.subheader("Distribution par classe énergétique après traitement")
class_counts = pdf_after['Energy_Class'].value_counts().sort_index()
class_percentages = (class_counts/len(pdf_after)*100).round(1)
colors_map = {'A':'#2ecc71','B':'#f1c40f','C':'#e67e22'}
fig_class = go.Figure(data=[go.Bar(
    x=class_counts.index,
    y=class_counts.values,
    marker_color=[colors_map.get(c,'#95a5a6') for c in class_counts.index],
    text=[f"{v} ({p}%)" for v,p in zip(class_counts.values,class_percentages.values)],
    textposition='auto'
)])
fig_class.update_layout(title="Classes énergétiques après nettoyage", template="plotly_white", showlegend=False)
st.plotly_chart(fig_class, use_container_width=True)

st.subheader("Top 10 corrélations avec Appliances après nettoyage")
numeric_cols = pdf_after.select_dtypes(include=['float64','int64']).columns
correlations = pdf_after[numeric_cols].corrwith(pdf_after['Appliances']).sort_values(ascending=False)
top_corr = correlations.drop('Appliances').head(10)
fig_corr = go.Figure(data=[go.Bar(
    x=top_corr.values,
    y=top_corr.index,
    orientation='h',
    marker_color=['#e74c3c' if x<0 else '#27ae60' for x in top_corr.values],
    text=top_corr.values.round(3),
    textposition='auto'
)])
fig_corr.update_layout(title="Top 10 corrélations après nettoyage", template="plotly_white")
st.plotly_chart(fig_corr, use_container_width=True)

st.subheader("Humidité / Température vs Consommation après nettoyage")
if 'T1' in pdf_after.columns and 'RH_1' in pdf_after.columns:
    sample_viz = pdf_after.sample(n=bt.min(3000,len(pdf_after)), random_state=42)
    fig7 = make_subplots(rows=1, cols=2, subplot_titles=('Température vs Consommation', 'Humidité vs Consommation'))
    
    fig7.add_trace(go.Scatter(
        x=sample_viz['T1'], y=sample_viz['Appliances'],
        mode='markers',
        marker=dict(size=5, color=sample_viz['Appliances'], colorscale='Viridis', showscale=True, opacity=0.6),
        name='Température'
    ), row=1, col=1)

    fig7.add_trace(go.Scatter(
        x=sample_viz['RH_1'], y=sample_viz['Appliances'],
        mode='markers',
        marker=dict(size=5, color=sample_viz['Appliances'], colorscale='Plasma', showscale=False, opacity=0.6),
        name='Humidité'
    ), row=1, col=2)

    fig7.update_xaxes(title_text="Température (°C)", row=1, col=1)
    fig7.update_xaxes(title_text="Humidité Relative (%)", row=1, col=2)
    fig7.update_yaxes(title_text="Consommation (Wh)", row=1, col=1)
    fig7.update_yaxes(title_text="Consommation (Wh)", row=1, col=2)
    fig7.update_layout(title_text="Relations bivariées après nettoyage", template='plotly_white', height=500)
    st.plotly_chart(fig7, use_container_width=True)


st.session_state.df_classified = df_cleaned
st.success("DataFrame nettoyé et enrichi stocké pour les modules suivants (Clustering / Prediction).")
