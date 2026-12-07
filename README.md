# Projet CNOPS : Optimisation des dépenses de remboursement
**Analyse Princeps vs Générique avec Apache Spark**

## 📌 Contexte et Problématique
Ce projet vise à identifier les plus grands potentiels d'économie unitaire réalisables en substituant un médicament générique à son équivalent princeps (même DCI, dosage, forme et présentation). L'objectif décisionnel pour la CNOPS est de cibler les molécules prioritaires pour ses politiques de remboursement.

## 🏗️ Architecture du Pipeline
1. **Collecte** : Téléchargement du fichier XLSX de data.gov.ma et conversion en CSV (`src/collect.py`).
2. **Streaming** : Ingestion du fichier par lots simulés via Spark Structured Streaming vers Parquet (`src/streaming.py`).
3. **Spark SQL** : Nettoyage, jointures strictes et agrégations (Top 20, molécules sans génériques) (`src/sql_analysis.py`).
4. **Machine Learning** : Classification Princeps/Générique via Spark MLlib (Régression Logistique et GBT) avec découpage par DCI (`src/ml_pipeline.py`).
5. **Application** : Dashboard interactif Streamlit avec backend Spark (`app/streamlit_app.py`).

## 🚀 Instructions de lancement
**Prérequis** : Python 3.10+, JDK 17, Windows (avec `winutils.exe` configuré dans `hadoop/bin`).

```bash
# 1. Activer l'environnement virtuel
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances (si pas déjà fait)
pip install -r requirements.txt

# 3. Exécuter le pipeline (dans l'ordre)
python src\collect.py
python src\streaming.py
python src\sql_analysis.py
python src\ml_pipeline.py

# 4. Lancer l'application
streamlit run app\streamlit_app.py