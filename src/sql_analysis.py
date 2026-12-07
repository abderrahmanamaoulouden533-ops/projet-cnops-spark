"""Etape 3 : Pretraitement Spark SQL et requetes d'agregation.

Ce script lit le Parquet produit par le streaming, effectue le nettoyage,
et produit les 4 analyses cles demandees dans l'enonce.
Les resultats sont exportes en CSV dans data/processed/.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_STREAM_OUT, DATA_PROCESSED, configure_windows_hadoop
configure_windows_hadoop()

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, count, sum as _sum, avg, round as _round, 
    regexp_replace, desc, lit
)

# Prefixe pour les chemins (contourne le bug NativeIO sous Windows)
FILE_PREFIX = DATA_STREAM_OUT.as_uri()
PROCESSED_PREFIX = DATA_PROCESSED.as_uri()

def save_csv(df, name):
    """Sauvegarde un DataFrame en CSV (un seul fichier pour lisibilite)."""
    out_path = DATA_PROCESSED / name
    # coalesce(1) force l'ecriture dans un seul fichier
    df.coalesce(1).write.mode("overwrite").option("header", "true").csv(out_path.as_uri())
    print(f"-> Exporte : {out_path}.csv")

def main():
    spark = (SparkSession.builder
             .appName("CNOPS_SQL_Analysis")
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.hadoop.io.native.lib.available", "false")
             .config("spark.hadoop.io.nativeio.disable", "true")
             .config("spark.local.dir", "C:/tmp/spark")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    print("\n--- 1. Chargement et Nettoyage ---")
    df = spark.read.parquet(FILE_PREFIX)
    
    # Casting des colonnes numeriques
    df_clean = (df
        .withColumn("PPV_n", col("PPV").cast("double"))
        .withColumn("PH_n", col("PH").cast("double"))
        .withColumn("PRIX_BR_n", col("PRIX_BR").cast("double"))
        # Le taux est du type "70%", on enleve le % et on caste
        .withColumn("TAUX_n", regexp_replace(col("TAUX_REMBOURSEMENT"), "%", "").cast("double"))
        # Filtrage : on exclut les lignes sans dosage ou avec unite "NA" (vaccins, homeo...)
        .filter((col("DOSAGE1") != "") & (col("UNITE_DOSAGE1") != "NA"))
    )
    
    # Mise en cache pour accelerer les requetes suivantes
    df_clean.cache()
    print(f"Lignes apres nettoyage (dosages valides) : {df_clean.count()}")

    print("\n--- 2. Requete 1 : Part des generiques par molecule et forme ---")
    q1 = (df_clean
          .groupBy("DCI1", "FORME")
          .agg(
              count("*").alias("total_medicaments"),
              _sum(when(col("PRINCEPS_GENERIQUE") == "G", 1).otherwise(0)).alias("nb_generiques")
          )
          .withColumn("part_generique_pct", _round(col("nb_generiques") / col("total_medicaments") * 100, 2))
          .orderBy(desc("total_medicaments"))
    )
    q1.show(10, truncate=False)
    save_csv(q1, "q1_part_generiques")

    print("\n--- 3. Requete 2 & 3 : Appariement et Ecarts de prix ---")
    # Cle metier stricte pour apparier un princeps et son generique equivalent
    key_cols = ["DCI1", "DOSAGE1", "UNITE_DOSAGE1", "FORME", "PRESENTATION"]
    
    # On calcule le prix moyen pour chaque produit (au cas ou il y ait des doublons)
    df_prices = (df_clean
                 .groupBy(*key_cols, "PRINCEPS_GENERIQUE")
                 .agg(
                     avg("PPV_n").alias("ppv_moyen"),
                     avg("PRIX_BR_n").alias("prix_br_moyen")
                 ))
    
    # Separation en deux DataFrames : Princeps (P) et Generiques (G)
    df_p = (df_prices.filter(col("PRINCEPS_GENERIQUE") == "P")
            .select(*key_cols, 
                    col("ppv_moyen").alias("ppv_princeps"), 
                    col("prix_br_moyen").alias("br_princeps")))
            
    df_g = (df_prices.filter(col("PRINCEPS_GENERIQUE") == "G")
            .select(*key_cols, 
                    col("ppv_moyen").alias("ppv_generique"), 
                    col("prix_br_moyen").alias("br_generique")))
    
    # Jointure interne (INNER JOIN) sur la cle metier
    q2 = (df_p.join(df_g, on=key_cols, how="inner")
          .withColumn("ecart_ppv", _round(col("ppv_princeps") - col("ppv_generique"), 2))
          .withColumn("ecart_br", _round(col("br_princeps") - col("br_generique"), 2))
          .filter(col("ecart_ppv") > 0) # On ne garde que si le generique est moins cher
         )
    
    print(f"Nombre de couples (Princeps/Generique) appariables : {q2.count()}")
    q2.orderBy(desc("ecart_ppv")).show(10, truncate=False)
    save_csv(q2, "q2_ecarts_prix")

    print("\n--- 4. Requete 3 : Top 20 des opportunites de substitution ---")
    q3 = q2.select("DCI1", "DOSAGE1", "UNITE_DOSAGE1", "FORME", "PRESENTATION", 
                   "ppv_princeps", "ppv_generique", "ecart_ppv") \
           .orderBy(desc("ecart_ppv")).limit(20)
    q3.show(20, truncate=False)
    save_csv(q3, "q3_top20_opportunites")

    print("\n--- 5. Requete 4 : Molecules sans generique ---")
    # On cherche les DCI pour lesquelles il n'y a AUCUN produit avec le type 'G'
    q4 = (df_clean
          .groupBy("DCI1")
          .agg(_sum(when(col("PRINCEPS_GENERIQUE") == "G", 1).otherwise(0)).alias("nb_generiques"))
          .filter(col("nb_generiques") == 0)
          .select("DCI1")
          .orderBy("DCI1")
    )
    print(f"Nombre de molecules (DCI) sans aucun generique : {q4.count()}")
    q4.show(10, truncate=False)
    save_csv(q4, "q4_molecules_sans_generique")

    df_clean.unpersist()
    spark.stop()
    print("\n[SQL] Termine. Resultats dans data/processed/")

if __name__ == "__main__":
    main()
