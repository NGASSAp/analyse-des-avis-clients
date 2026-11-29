import json
from pathlib import Path

import pandas as pd
import requests

if __package__:
    from .analyse_commune import charger_echantillon, exporter_csv
else:
    from analyse_commune import charger_echantillon, exporter_csv


OLLAMA_URL = "http://localhost:11434/api/generate"
MODELE = "qwen3:1.7b"
CATEGORIES = ("design", "sizing", "fabric", "comfort", "quality", "price", "delivery", "other")
SENTIMENTS = ("positif", "negatif", "neutre")
SCHEMA_ASPECTS = {
    "type": "object",
    "required": ["aspects"],
    "additionalProperties": False,
    "properties": {
        "aspects": {
            "type": "array",
            "maxItems": len(CATEGORIES),
            "items": {
                "type": "object",
                "required": ["aspect", "sentiment"],
                "additionalProperties": False,
                "properties": {
                    "aspect": {"type": "string", "enum": list(CATEGORIES)},
                    "sentiment": {"type": "string", "enum": list(SENTIMENTS)},
                },
            },
        },
    },
}


def analyse_aspect(texte):
    prompt = f"""
Classify the sentiment about each explicitly mentioned aspect of this clothing review.
Assess each category independently based only on the opinion expressed about it.

Use only these categories:
- design: style, appearance, color or pattern
- sizing: size, fit, fitment or how true to size the item is
- fabric: material, texture, thickness or transparency
- comfort: how comfortable the item is to wear
- quality: workmanship, defects or durability
- price: cost or value for money
- delivery: shipping or receipt of the order
- other: a specific aspect outside the categories above

Include each mentioned category at most once, even when several synonyms appear.
For each category use positif for praise, negatif for criticism, or neutre for a
description without clear sentiment or a balanced opinion about that category.
The categories are choices, not a checklist. Omit a category if the review contains
no information about it. Never use neutre for an absent category.
Example review: "I love the color, but it runs small."
Example output: {{"aspects": [{{"aspect": "design", "sentiment": "positif"}}, {{"aspect": "sizing", "sentiment": "negatif"}}]}}
For "I bought this dress.", return {{"aspects": []}}.
Return a JSON object with an aspects array of objects containing aspect and sentiment.

Review:
{texte}
"""
    payload = {
        "model": MODELE,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": SCHEMA_ASPECTS,
        "options": {"temperature": 0, "num_predict": 512},
    }
    reponse = requests.post(OLLAMA_URL, json=payload, timeout=180)
    reponse.raise_for_status()
    try:
        resultat = json.loads(reponse.json()["response"])
    except (ValueError, KeyError, TypeError) as erreur:
        raise ValueError("Ollama a renvoyé un JSON illisible.") from erreur

    if (
        not isinstance(resultat, dict)
        or resultat.keys() != {"aspects"}
        or not isinstance(resultat["aspects"], list)
    ):
        raise ValueError("La réponse doit contenir uniquement la liste « aspects ».")

    vus = set()
    for entree in resultat["aspects"]:
        if (
            not isinstance(entree, dict)
            or entree.keys() != {"aspect", "sentiment"}
            or entree["aspect"] not in CATEGORIES
            or entree["sentiment"] not in SENTIMENTS
        ):
            raise ValueError(f"Aspect ou sentiment invalide : {entree!r}")
        if entree["aspect"] in vus:
            raise ValueError(f"Catégorie répétée : {entree['aspect']}")
        vus.add(entree["aspect"])
    return resultat


def exporter_aspects(fichier_sortie: Path):
    avis = charger_echantillon(fichier_sortie.parent / "resultats_test.csv")
    lignes = []
    echecs = 0
    for numero, ligne in enumerate(avis.itertuples(index=False), start=1):
        try:
            resultat = analyse_aspect(ligne.avis)
        except (requests.exceptions.RequestException, ValueError) as erreur:
            echecs += 1
            print(f"Avis {numero}/{len(avis)} ({ligne.avis_id}) ignoré : {erreur}")
            continue
        for entree in resultat["aspects"]:
            lignes.append({
                "avis_id": ligne.avis_id,
                "avis": ligne.avis,
                "aspect": entree["aspect"],
                "sentiment_aspect": entree["sentiment"],
            })

    if echecs == len(avis):
        raise RuntimeError("Aucune réponse valide d’Ollama. Consultez les erreurs ci-dessus.")
    print(f"Réponses valides : {len(avis) - echecs}/{len(avis)}")
    tableau = pd.DataFrame(lignes, columns=["avis_id", "avis", "aspect", "sentiment_aspect"])
    exporter_csv(tableau, fichier_sortie)
    return tableau


if __name__ == "__main__":
    sortie = Path(__file__).resolve().parent.parent / "results" / "aspects_detail.csv"
    tableau = exporter_aspects(sortie)
    print(f"{len(tableau)} aspects exportés dans {sortie}")
