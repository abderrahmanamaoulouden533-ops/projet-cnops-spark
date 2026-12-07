"""Configuration centralisee du projet CNOPS.

Toutes les chemins sont relatifs a la racine du projet.
Sous Windows, on force HADOOP_HOME uniquement si winutils est present.
"""
import os
from pathlib import Path

# --- Racine du projet (dossier qui contient src/, data/, etc.) -------------
ROOT = Path(__file__).resolve().parent.parent

# --- Dossiers de donnees --------------------------------------------------
DATA_RAW        = ROOT / "data" / "raw"
DATA_CSV        = ROOT / "data" / "csv"
DATA_STREAM_IN  = ROOT / "data" / "stream_input"
DATA_STREAM_OUT = ROOT / "data" / "stream_output"
DATA_CHECKPOINT = ROOT / "data" / "checkpoints"
DATA_PROCESSED  = ROOT / "data" / "processed"
REPORTS         = ROOT / "reports"

for d in (DATA_RAW, DATA_CSV, DATA_STREAM_IN, DATA_STREAM_OUT,
          DATA_CHECKPOINT, DATA_PROCESSED, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

# --- Fichiers --------------------------------------------------------------
XLSX_FILENAME = "ref-des-medicaments-cnops-2014.xlsx"
XLSX_PATH     = DATA_RAW / XLSX_FILENAME
CSV_PATH      = DATA_CSV / "medicaments.csv"
SHEET_NAME    = "Réf. des médicaments"   # a ajuster si besoin (voir section 3)

# URL de secours si le XLSX n'est pas present localement.
DATASET_URL = (
    "https://data.gov.ma/data/fr/dataset/referentiel-des-medicaments/"
    "resource/REMPLACER_PAR_ID_RESOURCE/download/ref-des-medicaments-cnops-2014.xlsx"
)

# --- Schema explicite du CSV (utilise par Spark Structured Streaming) -----
# Tous les champs restent en StringType : les conversions numeriques se font
# en aval via Spark SQL (cast("double")), ce qui preserve 0 / vide / NA.
SPARK_SCHEMA_FIELDS = [
    ("CODE",               "string"),
    ("NOM",                "string"),
    ("DCI1",               "string"),
    ("DOSAGE1",            "string"),
    ("UNITE_DOSAGE1",      "string"),
    ("FORME",              "string"),
    ("PRESENTATION",       "string"),
    ("PPV",                "string"),
    ("PH",                 "string"),
    ("PRIX_BR",            "string"),
    ("PRINCEPS_GENERIQUE", "string"),
    ("TAUX_REMBOURSEMENT", "string"),
]

# --- Nombre de lots pour la simulation de flux ----------------------------
N_BATCHES     = 20
DELAY_SECONDS = 2


def configure_windows_hadoop():
    """Configure HADOOP_HOME sur Windows si winutils.exe est present."""
    if os.name != "nt":
        return
    winutils = ROOT / "hadoop" / "bin" / "winutils.exe"
    if winutils.exists():
        os.environ["HADOOP_HOME"] = str(ROOT / "hadoop")
        os.environ["PATH"] = str(ROOT / "hadoop" / "bin") + os.pathsep + os.environ.get("PATH", "")
