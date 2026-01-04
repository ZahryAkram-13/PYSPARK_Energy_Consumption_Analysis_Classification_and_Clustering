import streamlit as st

# Config page
st.set_page_config(
    page_title="Energy Consumption App",
    layout="wide"
)


# Accueil
st.title(" Energy Consumption App")
st.header("Bienvenue sur l'application d'analyse énergétique")

st.write("""
Cette application vous permet d'explorer et d'analyser les données de consommation énergétique des bâtiments.  
Vous pouvez accéder aux différentes sections via la barre latérale.  

Sur cette page d'accueil, vous trouverez :
- Une introduction à l'application
- Quelques images explicatives
- Des informations sur les données et les objectifs de l'analyse
""")


# Images explicatives
st.subheader("Visualisation des données")
#st.image("images/energy_consumption_overview.png", caption="Consommation énergétique par type de bâtiment", use_column_width=True)

st.subheader("Objectifs de l'analyse")
#st.image("images/data_analysis_process.png", caption="Processus d'analyse des données", use_column_width=True)

st.write("""
### À propos des données
Les données contiennent :
- La consommation des appareils électriques (`Appliances`)  
- Des mesures environnementales internes et externes (température, humidité, pression, etc.)  
- Une classification énergétique pour chaque bâtiment  

### Objectif de l'application
- Explorer les patterns et tendances de consommation (EDA)
- Identifier des clusters de bâtiments similaires (KMeans)
- Prédire la consommation future avec des modèles de régression
""")
