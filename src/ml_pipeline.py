"""Etape 4 : Machine Learning avec Spark MLlib.

Objectif : classifier Princeps (P) vs Generique (G).
Contraintes :
  - Decoupage Train/Test par DCI (Group split) pour eviter les fuites de donnees.
  - Pas de variables identifiantes (CODE, NOM) dans les features.
  - Comparaison Baseline vs Regression Logistique vs GBT.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_STREAM_OUT, DATA_PROCESSED, configure_windows_hadoop
configure_windows_hadoop()

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, regexp_replace, when, round as _round
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression, GBTClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml import Pipeline

FILE_PREFIX = DATA_STREAM_OUT.as_uri()

def evaluate_model(predictions, model_name):
    """Calcule et affiche les metriques pour un modele donne."""
    mc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    f1 = mc_eval.evaluate(predictions, {mc_eval.metricName: "f1"})
    precision = mc_eval.evaluate(predictions, {mc_eval.metricName: "weightedPrecision"})
    recall = mc_eval.evaluate(predictions, {mc_eval.metricName: "weightedRecall"})
    accuracy = mc_eval.evaluate(predictions, {mc_eval.metricName: "accuracy"})
    
    bin_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    try:
        auc = bin_eval.evaluate(predictions)
    except Exception:
        auc = 0.0

    print(f"\n=== Metriques {model_name} ===")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"AUC       : {auc:.4f}")
    
    print(f"--- Matrice de confusion {model_name} ---")
    predictions.groupBy("label", "prediction").count().show()

def main():
    spark = (SparkSession.builder
             .appName("CNOPS_MLlib")
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.hadoop.io.native.lib.available", "false")
             .config("spark.hadoop.io.nativeio.disable", "true")
             .config("spark.local.dir", "C:/tmp/spark")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    print("\n--- 1. Chargement et preparation des donnees ---")
    df = spark.read.parquet(FILE_PREFIX)
    
    df_ml = (df
        .withColumn("PPV_n", col("PPV").cast("double"))
        .withColumn("PH_n", col("PH").cast("double"))
        .withColumn("PRIX_BR_n", col("PRIX_BR").cast("double"))
        .withColumn("TAUX_n", regexp_replace(col("TAUX_REMBOURSEMENT"), "%", "").cast("double"))
        .withColumn("label", when(col("PRINCEPS_GENERIQUE") == "G", 1.0).otherwise(0.0))
        .filter((col("DOSAGE1") != "") & (col("UNITE_DOSAGE1") != "NA"))
        .fillna(0.0, subset=["PPV_n", "PH_n", "PRIX_BR_n", "TAUX_n"])
    )

    # --- Separation Train / Test par DCI ---
    train_dci = df_ml.select("DCI1").distinct().sample(fraction=0.8, seed=42)
    train_df = df_ml.join(train_dci, on="DCI1", how="inner")
    test_df = df_ml.join(train_dci, on="DCI1", how="left_anti")

    print(f"Taille Train : {train_df.count()} lignes")
    print(f"Taille Test  : {test_df.count()} lignes")

    # --- Construction du Pipeline ML ---
    indexer_forme = StringIndexer(inputCol="FORME", outputCol="FORME_idx", handleInvalid="keep")
    indexer_unite = StringIndexer(inputCol="UNITE_DOSAGE1", outputCol="UNITE_idx", handleInvalid="keep")
    
    assembler = VectorAssembler(
        inputCols=["PPV_n", "PH_n", "PRIX_BR_n", "TAUX_n", "FORME_idx", "UNITE_idx"],
        outputCol="features"
    )

    # --- 2. Baseline (Prediction majoritaire) ---
    print("\n--- 2. Baseline (Majoritaire) ---")
    baseline_preds = test_df.withColumn("prediction", col("label") * 0 + 0.0) 
    evaluate_model(baseline_preds, "Baseline (P=0.0)")

    # --- 3. Regression Logistique ---
    print("\n--- 3. Entrainement Regression Logistique ---")
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)
    pipeline_lr = Pipeline(stages=[indexer_forme, indexer_unite, assembler, lr])
    
    model_lr = pipeline_lr.fit(train_df)
    preds_lr = model_lr.transform(test_df)
    evaluate_model(preds_lr, "Regression Logistique")

    # --- 4. Gradient-Boosted Trees (GBT) ---
    print("\n--- 4. Entrainement GBT ---")
    # maxBins=200 permet de gerer les 156 valeurs de UNITE_DOSAGE1
    gbt = GBTClassifier(featuresCol="features", labelCol="label", maxIter=20, maxBins=200, maxDepth=5)
    pipeline_gbt = Pipeline(stages=[indexer_forme, indexer_unite, assembler, gbt])
    
    model_gbt = pipeline_gbt.fit(train_df)
    preds_gbt = model_gbt.transform(test_df)
    evaluate_model(preds_gbt, "GBT (Gradient-Boosted Trees)")

    # --- 5. Importance des variables (GBT) ---
    print("\n--- 5. Importance des variables (GBT) ---")
    gbt_model = model_gbt.stages[-1]
    feature_names = ["PPV_n", "PH_n", "PRIX_BR_n", "TAUX_n", "FORME_idx", "UNITE_idx"]
    importances = gbt_model.featureImportances.toArray()
    for name, imp in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
        print(f"{name:15s} : {imp:.4f}")

    spark.stop()
    print("\n[MLlib] Termine.")

if __name__ == "__main__":
    main()
