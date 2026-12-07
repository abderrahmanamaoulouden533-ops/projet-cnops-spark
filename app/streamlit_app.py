"""Application Streamlit avec backend Spark pour le projet CNOPS.

Cette application charge les donnees traitees par Spark (Parquet et CSV)
et fournit un tableau de bord interactif pour l'analyse princeps/generique.
"""
import os
import sys
import glob
import pandas as pd
import streamlit as st
from pathlib import Path

# Configuration du chemin pour importer config.py
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import (DATA_STREAM_OUT, DATA_PROCESSED, DATA_STREAM_IN,
                    DATA_CHECKPOINT, configure_windows_hadoop)
configure_windows_hadoop()

# --- Initialisation de Spark (mise en cache pour eviter de le relancer a chaque clic) ---
@st.cache_resource
def get_spark():
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder
             .appName("CNOPS_Streamlit")
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.hadoop.io.native.lib.available", "false")
             .config("spark.hadoop.io.nativeio.disable", "true")
             .config("spark.local.dir", "C:/tmp/spark")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR") # On cache les warnings dans l'app
    return spark

# --- Chargement des donnees (mise en cache) ---
@st.cache_resource
def load_data():
    spark = get_spark()
    
    # 1. Chargement du Parquet principal (donnees brutes)
    df_raw = spark.read.parquet(DATA_STREAM_OUT.as_uri())
    
    # 2. Chargement des CSV d'agregation (en utilisant glob pour trouver le part-00000...)
    def read_spark_csv(folder_name):
        files = glob.glob(str(DATA_PROCESSED / folder_name / "*.csv"))
        if files:
            return spark.read.option("header", "true").option("inferSchema", "true").csv(files[0].replace("\\", "/"))
        return None

    df_q1 = read_spark_csv("q1_part_generiques")
    df_q2 = read_spark_csv("q2_ecarts_prix")
    df_q3 = read_spark_csv("q3_top20_opportunites")
    df_q4 = read_spark_csv("q4_molecules_sans_generique")
    
    return df_raw, df_q1, df_q2, df_q3, df_q4

# --- Configuration de la page ---
st.set_page_config(page_title="Dashboard CNOPS", layout="wide", page_icon="💊")
st.title("💊 Optimisation des dépenses de remboursement CNOPS")
st.markdown("**Analyse Princeps vs Générique avec Apache Spark** - *Données 2014*")

# --- Barre laterale (Navigation) ---
st.sidebar.header("Navigation")
page = st.sidebar.radio("Aller vers :", 
    ["Vue d'ensemble", "Comparateur Princeps/Générique", "Top Opportunités", "Modèle Machine Learning", "État du Flux"])

# --- Chargement avec spinner ---
with st.spinner("Démarrage du backend Spark et chargement des données..."):
    df_raw, df_q1, df_q2, df_q3, df_q4 = load_data()
    
    # KPIs globaux
    total_meds = df_raw.count()
    total_generiques = df_raw.filter(df_raw.PRINCEPS_GENERIQUE == "G").count()
    pct_generiques = (total_generiques / total_meds) * 100
    
    total_appariables = df_q2.count() if df_q2 else 0
    molecules_sans_gen = df_q4.count() if df_q4 else 0

# ==============================================================================
# PAGE 1 : VUE D'ENSEMBLE
# ==============================================================================
if page == "Vue d'ensemble":
    st.header("Indicateurs Clés")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Médicaments", f"{total_meds:,}")
    col2.metric("Génériques", f"{total_generiques:,}", f"{pct_generiques:.1f} %")
    col3.metric("Couples Appariables", f"{total_appariables:,}", help="Princeps et génériques ayant exactement la même DCI, dosage, forme et présentation.")
    col4.metric("Molécules sans Générique", f"{molecules_sans_gen:,}")
    
    st.markdown("---")
    st.subheader("Part des génériques par molécule (Top 15)")
    if df_q1:
        # On filtre les DCI qui ont au moins 5 médicaments pour eviter le bruit
        df_q1_pd = df_q1.filter(df_q1.total_medicaments >= 5).orderBy(df_q1.total_medicaments.desc()).limit(15).toPandas()
        st.bar_chart(df_q1_pd.set_index("DCI1")["part_generique_pct"])
    else:
        st.warning("Données Q1 introuvables.")

# ==============================================================================
# PAGE 2 : COMPARATEUR
# ==============================================================================
elif page == "Comparateur Princeps/Générique":
    st.header("Comparateur de Prix par Molécule (DCI)")
    st.markdown("Sélectionnez une molécule pour voir les écarts de prix unitaires.")
    
    if df_q2:
        # On recupere la liste des DCI appariables, triee par ecart max
        dci_list = df_q2.select("DCI1").distinct().orderBy("DCI1").toPandas()["DCI1"].tolist()
        
        selected_dci = st.selectbox("Choisir une DCI :", dci_list)
        
        if selected_dci:
            # Filtrage avec Spark
            df_filtered = df_q2.filter(df_q2.DCI1 == selected_dci).select(
                "DOSAGE1", "UNITE_DOSAGE1", "FORME", "PRESENTATION",
                "ppv_princeps", "ppv_generique", "ecart_ppv", "ecart_br"
            )
            st.dataframe(df_filtered.toPandas(), use_container_width=True)
            
            # Graphique comparatif
            st.subheader("Comparaison visuelle")
            df_plot = df_filtered.toPandas()
            if not df_plot.empty:
                st.bar_chart(df_plot.set_index("PRESENTATION")[["ppv_princeps", "ppv_generique"]])
    else:
        st.warning("Données Q2 introuvables.")

# ==============================================================================
# PAGE 3 : TOP OPPORTUNITES
# ==============================================================================
elif page == "Top Opportunités":
    st.header("Top 20 des Opportunités d'Économie Unitaire")
    st.markdown("Classement des plus grands écarts de prix absolus (en MAD par unité de présentation).")
    
    if df_q3:
        df_q3_pd = df_q3.toPandas()
        # Affichage du tableau
        st.dataframe(df_q3_pd[["DCI1", "DOSAGE1", "UNITE_DOSAGE1", "FORME", "ecart_ppv"]], use_container_width=True)
        
        # Graphique
        st.subheader("Visualisation des écarts (MAD)")
        # On combine DCI et Dosage pour le label
        df_q3_pd["Label"] = df_q3_pd["DCI1"] + " " + df_q3_pd["DOSAGE1"].astype(str) + df_q3_pd["UNITE_DOSAGE1"]
        st.bar_chart(df_q3_pd.set_index("Label")["ecart_ppv"])
    else:
        st.warning("Données Q3 introuvables.")

# ==============================================================================
# PAGE 4 : MODELE MACHINE LEARNING
# ==============================================================================
elif page == "Modèle Machine Learning":
    st.header("Résultats du Modèle Prédictif (Spark MLlib)")
    st.markdown("Prédiction de la nature (Princeps/Générique) d'un médicament à partir de ses caractéristiques.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Meilleur Modèle", "GBT (Gradient-Boosted Trees)")
    col2.metric("Accuracy (Test)", "63.4 %")
    col3.metric("AUC-ROC", "0.676")
    
    st.markdown("""
    *Note : La précision est limitée à ~63% car les données sont déséquilibrées et les frontières sont complexes. Une AUC de 0.676 montre que le modèle apprend des signaux réels, mais ne peut pas prédire parfaitement la stratégie industrielle.*
    """)
    
    st.subheader("Importance des Variables (Modèle GBT)")
    importances = {
        "FORME (Comprimé, Gélule, etc.)": 0.4334,
        "Prix Base de Remboursement (PRIX_BR)": 0.1623,
        "Unité de Dosage (MG, G, UI, etc.)": 0.1346,
        "Prix Hôpital (PH)": 0.1261,
        "Prix Public de Vente (PPV)": 0.1099,
        "Taux de Remboursement": 0.0337
    }
    st.bar_chart(importances)

# ==============================================================================
# PAGE 5 : ETAT DU FLUX
# ==============================================================================
elif page == "État du Flux":
    st.header("État du Pipeline Spark Structured Streaming")
    
    st.markdown("Ce projet utilise un flux simulé : le fichier CSV initial a été découpé en 20 lots déposés progressivement dans un répertoire.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("**Dossier d'Entrée (Simulation)**")
        st.code(str(DATA_STREAM_IN))
        lots = len(list(DATA_STREAM_IN.glob("*.csv")))
        st.write(f"Lots déposés : **{lots} / 20**")
        
    with col2:
        st.success("**Dossier de Sortie (Parquet)**")
        st.code(str(DATA_STREAM_OUT))
        st.write(f"Lignes traitées : **{total_meds:,}**")
        
    st.markdown("---")
    st.subheader("Dernière ligne du flux traité (Aperçu)")
    st.dataframe(df_raw.limit(5).toPandas(), use_container_width=True)

