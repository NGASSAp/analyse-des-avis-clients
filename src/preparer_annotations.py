import json
from pathlib import Path

import pandas as pd

if __package__:
    from .analyse_commune import charger_echantillon, exporter_csv
else:
    from analyse_commune import charger_echantillon, exporter_csv

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTATS = BASE_DIR / "results"
DOSSIER = RESULTATS / "evaluation_absa"


def preparer_lot(avis, dossier):
    selection = avis[["avis_id", "avis"]]
    fichier_selection = dossier / "avis_a_annoter.csv"
    fichier_annotations = dossier / "annotations_manuelles.csv"
    if fichier_selection.exists():
        existant = pd.read_csv(fichier_selection, keep_default_na=False)
        if not selection.reset_index(drop=True).equals(existant):
            raise ValueError(f"Le lot de {dossier} existe déjà et diffère du nouveau tirage.")
    else:
        if fichier_annotations.exists():
            raise ValueError(f"Annotations existantes sans sélection dans {dossier}.")
        exporter_csv(selection, fichier_selection)

    if not fichier_annotations.exists():
        annotations = selection.assign(aspect="", sentiment="", statut="a_verifier")
        exporter_csv(annotations, fichier_annotations)
    print(f"{len(selection)} avis à vérifier dans {dossier}")


def main():
    source = RESULTATS / "resultats_test.csv"
    origine = charger_echantillon(source)
    developpement = origine.sample(n=min(30, len(origine)), random_state=42)
    textes_exclus = set(origine["avis"])
    fichiers_anciens = [
        DOSSIER / "avis_a_annoter.csv",
        DOSSIER / "annotations_manuelles.csv",
        RESULTATS / "aspects_detail.csv",
        *(RESULTATS / "historique").glob("aspects_detail_*.csv"),
    ]
    for fichier in fichiers_anciens:
        if fichier.is_file():
            textes_exclus.update(pd.read_csv(fichier, usecols=["avis"])["avis"].dropna())

    pilote = BASE_DIR / "evaluation" / "aspects_annotes.json"
    ids_exclus = set(json.loads(pilote.read_text(encoding="utf-8-sig"))) if pilote.is_file() else set()
    final = charger_echantillon(source, taille=30, textes_exclus=textes_exclus, ids_exclus=ids_exclus)
    preparer_lot(developpement, DOSSIER / "developpement")
    preparer_lot(final, DOSSIER / "final")


if __name__ == "__main__":
    main()
