
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DOSSIER = BASE_DIR / "results" / "evaluation_absa"

CATEGORIES = {
    "design", "sizing", "fabric", "comfort",
    "quality", "price", "delivery", "other"
}
SENTIMENTS = {"positif", "negatif", "neutre"}

# Charger les données
references = pd.read_csv(
    DOSSIER / "annotations_manuelles.csv"
).fillna("")

predictions = pd.read_csv(
    BASE_DIR / "results" / "aspects_detail.csv"
).fillna("")

selection = pd.read_csv(
    DOSSIER / "avis_a_annoter.csv"
)

# Identifiants des avis à évaluer
ids = set(selection["avis_id"].astype(str))

for tableau in (references, predictions):
    tableau["avis_id"] = tableau["avis_id"].astype(str)
    tableau["aspect"] = tableau["aspect"].astype(str).str.strip().str.lower()

# Vérifier les annotations
if not ids.issubset(set(references["avis_id"])):
    raise ValueError("Certains avis n'ont aucune ligne d'annotation.")

if (references["aspect"] == "").all():
    raise ValueError("Le fichier d'annotations est encore vide.")

if not set(references["aspect"]).issubset(CATEGORIES | {""}):
    raise ValueError("Catégorie d'aspect inconnue.")

references["sentiment"] = (
    references["sentiment"].astype(str).str.strip().str.lower()
)

if not set(references["sentiment"]).issubset(SENTIMENTS | {""}):
    raise ValueError("Sentiment inconnu.")

if ((references["aspect"] != "") &
    (~references["sentiment"].isin(SENTIMENTS))).any():
    raise ValueError("Aspect annoté sans sentiment valide.")

# Adapter le nom de colonne des prédictions
predictions["sentiment"] = (
    predictions["sentiment_aspect"]
    .astype(str).str.strip().str.lower()
)

# Ne garder que les avis sélectionnés
references = references[references["avis_id"].isin(ids)]
predictions = predictions[predictions["avis_id"].isin(ids)]

def ensembles(tableau, avec_sentiment=False):
    resultat = set()
    for _, ligne in tableau.iterrows():
        if not ligne["aspect"]:
            continue
        cle = (ligne["avis_id"], ligne["aspect"])
        if avec_sentiment:
            cle += (ligne["sentiment"],)
        resultat.add(cle)
    return resultat

def calculer_scores(vrais, predits):
    vp = len(vrais & predits)
    fp = len(predits - vrais)
    fn = len(vrais - predits)

    precision = vp / (vp + fp) if vp + fp else 0
    rappel = vp / (vp + fn) if vp + fn else 0
    f1 = (
        2 * precision * rappel / (precision + rappel)
        if precision + rappel else 0
    )

    return {
        "precision": round(precision, 3),
        "recall": round(rappel, 3),
        "f1_score": round(f1, 3),
        "VP": vp,
        "FP": fp,
        "FN": fn
    }

# Evaluation de la détection des aspects
vrais_aspects = ensembles(references)
predits_aspects = ensembles(predictions)

scores_detection = calculer_scores(
    vrais_aspects, predits_aspects
)

# Evaluation conjointe aspect + sentiment
vrais_couples = ensembles(references, True)
predits_couples = ensembles(predictions, True)

scores_complets = calculer_scores(
    vrais_couples, predits_couples
)

print("\n=== DETECTION DES ASPECTS ===")
print(scores_detection)

print("\n=== ASPECT + SENTIMENT ===")
print(scores_complets)

# Sauvegarder les résultats
rapport = pd.DataFrame([
    {"evaluation": "detection", **scores_detection},
    {"evaluation": "aspect_sentiment", **scores_complets}
])

rapport.to_csv(
    DOSSIER / "rapport_evaluation.csv",
    index=False,
    encoding="utf-8-sig"
)
