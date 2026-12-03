from pathlib import Path

import pandas as pd
import requests
import json


OLLAMA_URL = "http://localhost:11434/api/generate"
MODELE = "qwen3:1.7b"

def analyse_aspect(texte):
    
    prompt = f"""
    You are an expert in aspect-based sentiment analysis
    of clothing customer reviews.

    Your task is to extract ONLY aspects explicitly
    mentioned or clearly evaluated in the review.

    ALLOWED ASPECTS:
    - design: appearance, style, colors, patterns
    - sizing: size, fit, length, cut
    - fabric: fabric, material, texture
    - comfort: comfort when wearing the item
    - quality: durability, defects, construction
    - price: price, discounts, value for money
    - delivery: shipping, delivery experience
    - other: explicit aspect not covered above

    
ASPECT DEFINITIONS:

design:
- Appearance, style, color, patterns, visual details.
- Do not infer product quality from appearance.

sizing:
- Size, fit, length, tightness, looseness.
- Includes recommendations to size up or down.
- Do not automatically infer comfort.

fabric:
- Material, textile composition, texture,
  thickness, softness, breathability.
- Descriptive statements may be neutral.

comfort:
- Explicit comfort or discomfort when wearing.
- Includes irritation, overheating or ease
  of movement when clearly described.
- Do not infer comfort from a flattering fit.

quality:
- Durability, stitching, defects, construction,
  manufacturing quality, broken components.
- Do not infer quality from overall satisfaction.

price:
- Price, discounts, value for money.
- "Great buy" alone is not sufficient
  unless price or value is clearly discussed.

delivery:
- Shipping, delivery delays, packaging issues.
- Do not infer delivery from product returns.

other:
- An explicitly evaluated aspect not covered
  by the categories above.

IMPORTANT:
- Each extracted aspect must have direct
  evidence in the review.
- Do not assign the overall review sentiment
  to every aspect.
- An absent aspect must not be returned.


    CRITICAL RULES:

    1. DO NOT output an aspect unless the review
    contains clear evidence about it.

    2. If price is not mentioned, DO NOT output price.

    3. If delivery is not mentioned, DO NOT output delivery.

    4. Do not confuse NEUTRAL with NOT MENTIONED.

    5. NEUTRAL means the aspect is explicitly discussed
    without a clear positive or negative opinion.

    6. Do not infer comfort from appearance alone,
    or quality from a positive overall opinion.

    7. For each aspect, provide a short EXACT quote
    from the review as evidence.

    8. If no aspect is identified, return an empty list.

    9. Do not invent information.

    OUTPUT FORMAT:
    Return ONLY valid JSON:

    {{
    "aspects": [
        {{
        "aspect": "design",
        "sentiment": "positif",
        "justification": "beautiful dress"
        }}
    ]
    }}

    EXAMPLE:

    Review:
    "Beautiful dress, but the material feels cheap."

    Output:
    {{
    "aspects": [
        {{
        "aspect": "design",
        "sentiment": "positif",
        "justification": "Beautiful dress"
        }},
        {{
        "aspect": "fabric",
        "sentiment": "negatif",
        "justification": "material feels cheap"
        }}
    ]
    }}

    NOW ANALYZE THIS REVIEW:

    {texte}
    """

    # construction du payload pour la requête POST
    payload = {
        "model": MODELE,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "num_predict": 512
        }
    }

    reponse = requests.post(OLLAMA_URL, json=payload, timeout=180)
    reponse.raise_for_status()
    return json.loads(reponse.json()["response"])

def exporter_aspects(fichier_sortie: Path):
    fichier_avis = fichier_sortie.parent / "resultats_test.csv"
    avis = pd.read_csv(fichier_avis, usecols=["avis"])["avis"].dropna().head(30)
    lignes = []

    for texte in avis:
        for aspect in analyse_aspect(texte)["aspects"]:
            lignes.append({
                "avis": texte,
                "aspect": aspect["aspect"],
                "sentiment_aspect": aspect["sentiment"],
            })

    tableau = pd.DataFrame(lignes, columns=["avis", "aspect", "sentiment_aspect"])
    tableau.to_csv(fichier_sortie, index=False, encoding="utf-8-sig")
    return tableau

if __name__ == "__main__":
    sortie = Path(__file__).resolve().parent.parent / "results" / "aspects_detail.csv"
    tableau = exporter_aspects(sortie)
    print(f"{len(tableau)} aspects exportés dans {sortie}")
