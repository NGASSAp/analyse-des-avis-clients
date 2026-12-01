import re
from pathlib import Path

import pandas as pd
import requests

if __package__:
    from .analyse_commune import charger_echantillon, decoder_reponse_ollama, exporter_csv
else:
    from analyse_commune import charger_echantillon, decoder_reponse_ollama, exporter_csv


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
                "required": ["aspect", "sentiment", "justification"],
                "additionalProperties": False,
                "properties": {
                    "aspect": {"type": "string", "enum": list(CATEGORIES)},
                    "sentiment": {"type": "string", "enum": list(SENTIMENTS)},
                    "justification": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}


INDICES_EXPLICITES = {
    "price": re.compile(r"[$€£]\s*\d|\b(?:price|cost|expensive|affordable|overpriced|pricey|discount|on sale|worth (?:it|the money)|paid|money|bargain|full price)\b", re.I),
    "delivery": re.compile(r"\b(?:deliver(?:y|ed)|ship(?:ped|ping|ment)|arriv(?:ed|al)|courier|tracking|parcel|package|postal)\b", re.I),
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
For each aspect, copy a short verbatim quote from the review into justification.
The quote must directly support the category and the sentiment. Ordering or
returning alone is not delivery. Cheap-looking material is not price.
Example review: "I love the color, but it runs small."
Example output: {{"aspects": [{{"aspect": "design", "sentiment": "positif", "justification": "I love the color"}}, {{"aspect": "sizing", "sentiment": "negatif", "justification": "it runs small"}}]}}
For "I bought this dress.", return {{"aspects": []}}.
Return a JSON object with an aspects array of objects containing aspect, sentiment and justification.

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
    resultat = decoder_reponse_ollama(reponse)

    if (
        not isinstance(resultat, dict)
        or resultat.keys() != {"aspects"}
        or not isinstance(resultat["aspects"], list)
    ):
        raise ValueError("La réponse doit contenir uniquement la liste « aspects ».")

    par_categorie = {}
    texte_normalise = ' '.join(texte.casefold().split())
    for entree in resultat["aspects"]:
        if (
            not isinstance(entree, dict)
            or entree.keys() != {"aspect", "sentiment", "justification"}
            or entree["aspect"] not in CATEGORIES
            or entree["sentiment"] not in SENTIMENTS
        ):
            raise ValueError(f"Aspect ou sentiment invalide : {entree!r}")
        citation = entree["justification"]
        if not isinstance(citation, str) or not citation.strip():
            raise ValueError("La justification doit être une citation non vide.")
        categorie = entree["aspect"]
        indice = INDICES_EXPLICITES.get(categorie)
        citation_normalisee = " ".join(citation.casefold().split())
        if citation_normalisee not in texte_normalise or (indice and not indice.search(citation)):
            print(f"Aspect {categorie} écarté : citation absente ou sans indice explicite.")
            continue
        par_categorie.setdefault(categorie, {}).setdefault(entree["sentiment"], entree)

    aspects_valides = []
    for categorie, sentiments in par_categorie.items():
        if len(sentiments) > 1:
            print(f"Aspect {categorie} écarté : sentiments contradictoires.")
            continue
        aspects_valides.append(next(iter(sentiments.values())))
    return {"aspects": aspects_valides}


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
                "justification": entree["justification"],
            })

    if echecs == len(avis):
        raise RuntimeError("Aucune réponse valide d’Ollama. Consultez les erreurs ci-dessus.")
    print(f"Réponses valides : {len(avis) - echecs}/{len(avis)}")
    tableau = pd.DataFrame(lignes, columns=["avis_id", "avis", "aspect", "sentiment_aspect", "justification"])
    exporter_csv(tableau, fichier_sortie)
    return tableau


if __name__ == "__main__":
    sortie = Path(__file__).resolve().parent.parent / "results" / "aspects_detail.csv"
    tableau = exporter_aspects(sortie)
    print(f"{len(tableau)} aspects exportés dans {sortie}")
