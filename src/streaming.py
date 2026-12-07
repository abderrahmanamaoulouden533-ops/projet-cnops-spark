"""Etape 2 : simulation de flux + Structured Streaming vers Parquet.

Principe :
  - On lit le CSV complet produit a l'etape 1.
  - On le decoupe en N_BATCHES lots.
  - Un thread secondaire depose les lots progressivement dans data/stream_input/.
  - Spark Structured Streaming surveille ce dossier et ecrit en Parquet
    dans data/stream_output/ (append), avec checkpoint sur disque.
"""
import os
import sys
import time
import shutil
import threading
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    CSV_PATH, DATA_STREAM_IN, DATA_STREAM_OUT, DATA_CHECKPOINT,
    SPARK_SCHEMA_FIELDS, N_BATCHES, DELAY_SECONDS,
    configure_windows_hadoop,
)
configure_windows_hadoop()

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType


def _deposer_lots_en_arriere_plan():
    df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    lots = [df.iloc[i::N_BATCHES] for i in range(N_BATCHES)]
    for i, lot in enumerate(lots):
        chemin = DATA_STREAM_IN / f"lot_{i:02d}.csv"
        lot.to_csv(chemin, index=False, header=False, encoding="utf-8")
        print(f"[flux] Lot {i+1:02d}/{N_BATCHES} depose ({len(lot)} lignes) -> {chemin.name}")
        time.sleep(DELAY_SECONDS)
    print("[flux] Tous les lots ont ete deposes.")


def _build_schema() -> StructType:
    return StructType([StructField(name, StringType(), True)
                       for name, _ in SPARK_SCHEMA_FIELDS])


def main():
    os.makedirs("C:/tmp/spark", exist_ok=True)
    os.makedirs("C:/tmp/hive", exist_ok=True)

    for p in (DATA_STREAM_OUT, DATA_CHECKPOINT):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)
    for f in DATA_STREAM_IN.glob("*.csv"):
        f.unlink()

    spark = (SparkSession.builder
             .appName("CNOPS_Streaming")
             .master("local[*]")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.hadoop.io.native.lib.available", "false")
             .config("spark.hadoop.io.nativeio.disable", "true")
             .config("spark.local.dir", "C:/tmp/spark")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    schema = _build_schema()

    df_stream = (spark.readStream
                 .schema(schema)
                 .option("header", "false")
                 .option("maxFilesPerTrigger", 1)
                 .csv(str(DATA_STREAM_IN)))

    query = (df_stream.writeStream
             .format("parquet")
             .option("path", str(DATA_STREAM_OUT))
             .option("checkpointLocation", str(DATA_CHECKPOINT))
             .outputMode("append")
             .trigger(processingTime="3 seconds")
             .start())

    th = threading.Thread(target=_deposer_lots_en_arriere_plan, daemon=True)
    th.start()
    th.join()
    print("[stream] Tous les lots sont deposes. Attente de la fin du traitement...")

    n_source = pd.read_csv(CSV_PATH, dtype=str).shape[0]
    n_final = 0
    timeout = 120  # secondes max
    start_wait = time.time()

    while time.time() - start_wait < timeout:
        try:
            n_final = spark.read.parquet(str(DATA_STREAM_OUT)).count()
        except Exception:
            n_final = 0
        print(f"[stream] Lignes traitees : {n_final} / {n_source}")
        if n_final == n_source:
            break
        time.sleep(5)

    assert n_final == n_source, f"Perte de lignes ! {n_final} != {n_source}"
    print("OK - Toutes les lignes ont ete traitees (aucune perte).")

    df_final = spark.read.parquet(str(DATA_STREAM_OUT))
    df_final.printSchema()
    df_final.show(5, truncate=False)

    query.stop()
    spark.stop()
    print("[stream] Termine.")


if __name__ == "__main__":
    main()
