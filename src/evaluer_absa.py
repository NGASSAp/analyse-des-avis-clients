import sys
from pathlib import Path

import pandas as pd
import requests

if __package__:
    from .analyse_commune import exporter_csv
    from .aspect_analysis import CATEGORIES, SENTIMENTS, analyse_aspect
else:
    from analyse_commune import exporter_csv
    from aspect_analysis import CATEGORIES, SENTIMENTS, analyse_aspect

DOSSIER = Path(__file__).resolve().parent.parent / "results" / "evaluation_absa" / "final"


def charger_references(dossier):
    selection = pd.read_csv(dossier / "avis_a_annoter.csv", keep_default_na=False)
    fichier_annotations = dossier / "annotations_manuelles.csv"
    with fichier_annotations.open(encoding="utf-8-sig") as fichier:
        entete = fichier.readline()
    separateur = ";" if ";" in entete else ","
    references = pd.read_csv(fichier_annotations, sep=separateur, keep_default_na=False)
    colonnes = {"avis_id", "avis", "aspect", "sentiment", "statut"}
    if not colonnes.issubset(references.columns):
        raise ValueError(f"Colonnes manquantes dans {fichier_annotations}.")
    if not selection["avis_id"].is_unique or selection.empty:
        raise ValueError("La sélection doit contenir des identifiants uniques.")
    textes = selection.set_index("avis_id")["avis"]
    if set(references["avis_id"]) != set(textes.index):
        raise ValueError("Les annotations doivent couvrir exactement les avis sélectionnés.")
    if not references["avis"].eq(references["avis_id"].map(textes)).all():
        raise ValueError("Le texte d'une annotation diffère de l'avis sélectionné.")
    for colonne in ("aspect", "sentiment", "statut"):
        references[colonne] = references[colonne].str.strip().str.lower()

    en_attente = references.loc[references["statut"].isin(["", "a_verifier"]), "avis_id"].nunique()
    if en_attente:
        raise ValueError(
            f"{en_attente}/{len(selection)} avis restent à vérifier dans "
            f"{dossier / 'annotations_manuelles.csv'}. "
            "Pour chaque avis relu, renseignez les aspects et le sentiment avec le statut "
            "'verifie', ou laissez ces deux champs vides avec le statut 'sans_aspect'."
        )

    attendus = set()
    for avis_id, groupe in references.groupby("avis_id"):
        statuts = set(groupe["statut"])
        if statuts == {"sans_aspect"} and len(groupe) == 1:
            if groupe.iloc[0]["aspect"] == "" and groupe.iloc[0]["sentiment"] == "":
                continue
        if statuts != {"verifie"}:
            raise ValueError(f"Annotation à vérifier ou statut incohérent pour {avis_id}.")
        if not groupe["aspect"].isin(CATEGORIES).all() or not groupe["sentiment"].isin(SENTIMENTS).all():
            raise ValueError(f"Catégorie ou sentiment invalide pour {avis_id}.")
        if not groupe["aspect"].is_unique:
            raise ValueError(f"Plusieurs annotations pour une même catégorie dans {avis_id}.")
        attendus.update((avis_id, ligne.aspect, ligne.sentiment) for ligne in groupe.itertuples())
    return selection, attendus


def calculer_scores(vrais, predits):
    vp = len(vrais & predits)
    fp = len(predits - vrais)
    fn = len(vrais - predits)
    return {
        "precision": round(vp / (vp + fp), 3) if vp + fp else 0,
        "recall": round(vp / (vp + fn), 3) if vp + fn else 0,
        "f1_score": round(2 * vp / (2 * vp + fp + fn), 3) if vp + fp + fn else 0,
        "VP": vp,
        "FP": fp,
        "FN": fn,
    }


def main():
    try:
        selection, attendus = charger_references(DOSSIER)
    except ValueError as erreur:
        print(f"Évaluation impossible. {erreur}", file=sys.stderr)
        return
    predits = set()
    echecs = 0
    for ligne in selection.itertuples(index=False):
        try:
            reponse = analyse_aspect(ligne.avis)
        except (requests.exceptions.RequestException, ValueError) as erreur:
            echecs += 1
            print(f"Échec Ollama pour {ligne.avis_id} : {erreur}")
            continue
        predits.update((ligne.avis_id, a["aspect"], a["sentiment"]) for a in reponse["aspects"])

    if echecs == len(selection):
        raise RuntimeError("Évaluation interrompue : aucune réponse valide d’Ollama.")
    mesures = [
        ("detection", {e[:2] for e in attendus}, {e[:2] for e in predits}),
        ("aspect_sentiment", attendus, predits),
    ]
    rapport = pd.DataFrame([
        {"evaluation": nom, **calculer_scores(vrais, predictions),
         "avis_evalues": len(selection), "echecs_ollama": echecs}
        for nom, vrais, predictions in mesures
    ])
    print(rapport.to_string(index=False))
    exporter_csv(rapport, DOSSIER / "rapport_evaluation.csv")


if __name__ == "__main__":
    main()
