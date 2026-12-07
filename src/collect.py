"""Etape 1 : collecte du referentiel CNOPS et conversion XLSX -> CSV propre.

- Si le XLSX n'est pas present dans data/raw/, on tente de le telecharger.
- On lit la feuille CNOPS en forcant dtype=str (CODE, prix, etc.).
- On ecrit un CSV UTF-8 sans index, pret pour Spark Structured Streaming.
"""
import sys
from pathlib import Path

import pandas as pd
import urllib.request

# Permet d'executer `python src/collect.py` depuis n'importe quel dossier
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (XLSX_PATH, CSV_PATH, SHEET_NAME, DATASET_URL)

COLS_ATTENDUES = [
    "CODE", "NOM", "DCI1", "DOSAGE1", "UNITE_DOSAGE1", "FORME",
    "PRESENTATION", "PPV", "PH", "PRIX_BR",
    "PRINCEPS_GENERIQUE", "TAUX_REMBOURSEMENT",
]


def _strip_safe(serie):
    """Applique .str.strip() si la colonne est textuelle, sinon renvoie tel quel.

    Compatible pandas 2.x (dtype object) et pandas 3.x (StringDtype).
    """
    try:
        return serie.str.strip()
    except (AttributeError, TypeError):
        return serie


def telecharger_si_absent() -> None:
    if XLSX_PATH.exists():
        print(f"[collect] XLSX deja present : {XLSX_PATH}")
        return
    print(f"[collect] Telechargement depuis {DATASET_URL} ...")
    XLSX_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATASET_URL, XLSX_PATH)
    print(f"[collect] Telecharge : {XLSX_PATH}")


def charger_xlsx() -> pd.DataFrame:
    print(f"[collect] Lecture de {XLSX_PATH.name} (feuille '{SHEET_NAME}')")

    # Si SHEET_NAME ne correspond pas, on bascule sur l'index 1
    try:
        df = pd.read_excel(
            XLSX_PATH, sheet_name=SHEET_NAME, engine="openpyxl", dtype=str,
        )
    except ValueError:
        print(f"[collect] Feuille '{SHEET_NAME}' introuvable, essai index=1")
        df = pd.read_excel(
            XLSX_PATH, sheet_name=1, engine="openpyxl", dtype=str,
        )

    manquantes = [c for c in COLS_ATTENDUES if c not in df.columns]
    if manquantes:
        raise ValueError(
            f"Colonnes manquantes dans le XLSX : {manquantes}\n"
            f"Colonnes reellement presentes : {list(df.columns)}"
        )

    df = df[COLS_ATTENDUES].copy()
    df = df.apply(_strip_safe)
    df = df.fillna("")
    return df


def exporter_csv(df: pd.DataFrame) -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8", quoting=1)
    print(f"[collect] CSV ecrit : {CSV_PATH}  ({len(df)} lignes)")


def main() -> None:
    telecharger_si_absent()
    df = charger_xlsx()
    print(f"[collect] Shape : {df.shape}")
    print("[collect] Distribution P/G :")
    print(df["PRINCEPS_GENERIQUE"].value_counts(dropna=False))
    exporter_csv(df)


if __name__ == "__main__":
    main()
