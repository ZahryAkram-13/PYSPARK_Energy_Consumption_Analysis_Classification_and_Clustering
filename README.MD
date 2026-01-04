# Energy Consumption Analysis, Classification and Clustering

## Project Overview

This project implements a comprehensive machine learning pipeline for smart housing energy consumption classification using Apache Spark (PySpark). The goal is to classify residential energy consumption into three categories (A, B, C) based on appliance usage patterns and environmental sensor data.

The project leverages distributed computing with PySpark to handle large-scale energy consumption data and implements three complementary approaches: supervised classification using Random Forest and Multi-Layer Perceptron (MLP) models, and unsupervised clustering using K-Means to discover natural groupings in consumption patterns. An interactive Streamlit dashboard enables real-time exploration of data distributions, model performance metrics, and clustering quality assessments.

The modular architecture separates exploratory data analysis (EDA), model evaluation, and clustering visualization, making it suitable for both research and production deployment in smart home energy management systems.

## Table of Contents

- [Dependencies](#dependencies)
- [How to Run](#how-to-run)
- [Modules](#modules)
- [Metrics and Visualizations](#metrics-and-visualizations)

## Dependencies

The project relies on Python and several scientific computing and visualization libraries. The main dependencies are:

- java 17
- Python 3.10
- Apache Spark (PySpark)
- Streamlit
- pandas
- numpy
- plotly
- scikit-learn

### Optional for environment setup

- conda (recommended for managing dependencies)
- pip (for non-conda users)

### Conda Environment
```bash
conda env create -n pyspark -f environment.yml
conda activate pyspark
```

### Pip Environment
```bash
python -m venv pyspark
source pyspark/bin/activate 

pip install pyspark pandas numpy scikit-learn plotly streamlit
```



## Data

The project uses an energy consumption dataset stored in Parquet format. Key characteristics:

- Includes hourly appliance energy consumption (Appliances) and sensor readings (temperature, humidity, windspeed, pressure, lights).
- Raw dataset is processed and cleaned using Spark transformations.
- Feature engineering includes temporal features (hour, day of week, month), indoor/outdoor averages, deltas, and interaction terms.
- Energy classes (A, B, C) are derived from percentiles of consumption for classification and clustering analysis.

## How to Run

1. **Clone the repository:**
```bash
git clone git@github.com:ZahryAkram-13/PYSPARK_Energy_Consumption_Analysis_Classification_and_Clustering.git
cd project_root
```

2. **Activate your environment (Conda or pip virtual environment):**
```bash
conda activate pyspark
streamlit run app/app.py
# or
source pyspark/bin/activate
streamlit run app/app.py
```

## Modules

### EDA (eda.py)

- Loads Spark Parquet dataset.
- Visualizes distributions before and after data cleaning: boxplots, histograms, and bivariate scatter plots.
- Generates energy class labels based on percentiles.
- Computes top correlations with appliance energy consumption.
- Performs outlier clipping and feature engineering for temporal and interaction features.

### Machine Learning Evaluation

**MLP (mlp_results.py) and Random Forest (rf_results.py) dashboards:**

- Displays global metrics: Accuracy, F1-score (weighted and macro).
- Displays per-class F1-score, Precision, and Recall.
- Shows confusion matrices.
- Uses interactive Plotly charts.

### Clustering (clustering.py)

- Reads clustering metrics JSON (clustering_metrics.json).
- Displays cluster distribution as a bar chart with percentages.
- Shows clustering quality metrics: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score.
- Normalizes metrics for comparative visualization.

## Metrics and Visualizations

### EDA Metrics
- Distributions, correlations, energy classes.

### ML/DL Metrics
- Accuracy, F1 (macro/weighted), Precision, Recall, confusion matrices.

### Clustering Metrics

- **Silhouette Score:** [-1, 1], higher = better separation.
- **Davies-Bouldin Index:** [0, ∞], lower = better separation.
- **Calinski-Harabasz Score:** higher = better separation.

### Visualizations

- Interactive bar charts, histograms, and boxplots.
- Bivariate scatter plots.
- Overlayed bar plots for normalized metrics.