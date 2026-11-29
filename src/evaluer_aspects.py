import json
from pathlib import Path

import requests

if __package__:
    from .analyse_commune import charger_echantillon
    from .aspect_analysis import analyse_aspect
else:
    from analyse_commune import charger_echantillon
    from aspect_analysis import analyse_aspect


def afficher_scores(nom, attendus, predits):
    vrais_positifs = len(attendus & predits)
    precision = f"{vrais_positifs / len(predits):.1%}" if predits else "indéfinie"
    rappel = f"{vrais_positifs / len(attendus):.1%}" if attendus else "indéfini"
    print(f"{nom} — précision {precision}, rappel {rappel}")
    print(f"  {vrais_positifs} corrects, {len(predits - attendus)} faux positifs, "
          f"{len(attendus - predits)} faux négatifs")


def main():
    base = Path(__file__).resolve().parent.parent
    reference = json.loads((base / "evaluation" / "aspects_annotes.json").read_text(encoding="utf-8-sig"))
    avis = charger_echantillon(base / "results" / "resultats_test.csv").set_index("avis_id")["avis"]
    manquants = reference.keys() - set(avis.index)
    if manquants:
        raise ValueError(f"{len(manquants)} avis annotés sont absents de l'échantillon actuel.")

    attendus = set()
    predits = set()
    echecs = 0
    for numero, (avis_id, annotations) in enumerate(reference.items(), start=1):
        attendus.update((avis_id, aspect, sentiment) for aspect, sentiment in annotations.items())
        try:
            resultat = analyse_aspect(avis[avis_id])
        except (requests.exceptions.RequestException, ValueError) as erreur:
            echecs += 1
            print(f"Avis {numero} en échec : {erreur}")
            continue
        observe = {entree["aspect"]: entree["sentiment"] for entree in resultat["aspects"]}
        predits.update((avis_id, aspect, sentiment) for aspect, sentiment in observe.items())
        if observe != annotations:
            print(f"Avis {numero} — attendu {annotations}, obtenu {observe}")

    print(f"Réponses valides : {len(reference) - echecs}/{len(reference)}")
    afficher_scores("Catégories", {e[:2] for e in attendus}, {e[:2] for e in predits})
    afficher_scores("Catégories et sentiments", attendus, predits)


if __name__ == "__main__":
    main()
