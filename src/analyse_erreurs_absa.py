
import pandas as pd
from pathlib import Path

# 1. Chemins
BASE_DIR = Path(__file__).resolve().parent.parent

DOSSIER = BASE_DIR / "results" / "evaluation_absa"

FICHIER_ANNOTATIONS = DOSSIER / "annotations_manuelles.csv"
FICHIER_PREDICTIONS = BASE_DIR / "results" / "aspects_detail.csv"
FICHIER_SELECTION = DOSSIER / "avis_a_annoter.csv"

CATEGORIES = [
    "design", "sizing", "fabric", "comfort",
    "quality", "price", "delivery", "other"
]

# 2. Charger les fichiers
annotations = pd.read_csv(
    FICHIER_ANNOTATIONS, dtype={"avis_id": str}
).fillna("")

predictions = pd.read_csv(
    FICHIER_PREDICTIONS, dtype={"avis_id": str}
).fillna("")

selection = pd.read_csv(
    FICHIER_SELECTION, dtype={"avis_id": str}
)

# 3. Vérifier les colonnes
for colonne in ["avis_id", "aspect", "sentiment"]:
    if colonne not in annotations.columns:
        raise ValueError(f"Colonne absente : {colonne}")

for colonne in ["avis_id", "aspect", "sentiment_aspect"]:
    if colonne not in predictions.columns:
        raise ValueError(f"Colonne absente : {colonne}")

# 4. Normaliser les valeurs
annotations["aspect"] = (
    annotations["aspect"].str.strip().str.lower()
)
annotations["sentiment"] = (
    annotations["sentiment"].str.strip().str.lower()
)

predictions["aspect"] = (
    predictions["aspect"].str.strip().str.lower()
)
predictions["sentiment_aspect"] = (
    predictions["sentiment_aspect"].str.strip().str.lower()
)

# 5. Conserver uniquement les avis sélectionnés
ids = set(selection["avis_id"])

annotations = annotations[
    annotations["avis_id"].isin(ids)
].copy()

predictions = predictions[
    predictions["avis_id"].isin(ids)
].copy()

# Vérifier les annotations incomplètes
invalides = annotations[
    (annotations["aspect"] == "") !=
    (annotations["sentiment"] == "")
]

if not invalides.empty:
    raise ValueError(
        "Certaines annotations ont un aspect "
        "ou un sentiment manquant."
    )

# Supprimer les lignes entièrement vides
annotations = annotations[
    annotations["aspect"] != ""
].copy()

# Vérifier les catégories et sentiments
sentiments_valides = {"positif", "negatif", "neutre"}

for df, colonne in [
    (annotations, "sentiment"),
    (predictions, "sentiment_aspect")
]:
    if not set(df["aspect"]).issubset(CATEGORIES):
        raise ValueError("Catégorie d'aspect inconnue")

    if not set(df[colonne]).issubset(sentiments_valides):
        raise ValueError("Sentiment invalide")

    # Une catégorie ne doit avoir qu'un sentiment
    # par avis dans cette évaluation.
    conflits = (
        df.groupby(["avis_id", "aspect"])[colonne]
        .nunique()
    )

    if (conflits > 1).any():
        raise ValueError(
            "Sentiments contradictoires pour "
            "un même aspect et un même avis."
        )

# Supprimer les doublons stricts
annotations = annotations.drop_duplicates(
    subset=["avis_id", "aspect"]
)

predictions = predictions.drop_duplicates(
    subset=["avis_id", "aspect"]
)

# 6. Comparer les annotations et les prédictions
comparaison = annotations[
    ["avis_id", "aspect", "sentiment"]
].merge(
    predictions[
        ["avis_id", "aspect", "sentiment_aspect"]
    ],
    on=["avis_id", "aspect"],
    how="outer",
    indicator=True
)

# 7. Identifier les types d'erreurs
def identifier_erreur(ligne):

    if ligne["_merge"] == "left_only":
        return "faux_negatif"

    if ligne["_merge"] == "right_only":
        return "faux_positif"

    if ligne["sentiment"] != ligne["sentiment_aspect"]:
        return "erreur_sentiment"

    return "correct"


comparaison["type_erreur"] = comparaison.apply(
    identifier_erreur, axis=1
)

# Ajouter les textes des avis
comparaison = comparaison.merge(
    selection[["avis_id", "avis"]],
    on="avis_id",
    how="left"
)

# 8. Extraire uniquement les erreurs
erreurs = comparaison[
    comparaison["type_erreur"] != "correct"
].copy()

# 9. Résumé global
print("\n===== ANALYSE DES ERREURS ABSA =====")

print("\nRépartition des résultats :")
print(comparaison["type_erreur"].value_counts())

# 10. Nombre d'erreurs par aspect
tableau_erreurs = pd.crosstab(
    erreurs["aspect"],
    erreurs["type_erreur"]
)

tableau_erreurs = tableau_erreurs.reindex(
    index=CATEGORIES,
    columns=[
        "faux_positif",
        "faux_negatif",
        "erreur_sentiment"
    ],
    fill_value=0
)

tableau_erreurs["total_erreurs"] = (
    tableau_erreurs.sum(axis=1)
)

tableau_erreurs = tableau_erreurs.sort_values(
    "total_erreurs",
    ascending=False
)

print("\nErreurs par aspect :")
print(tableau_erreurs)

# 11. Afficher des erreurs détaillées
print("\n===== EXEMPLES D'ERREURS =====")

for _, ligne in erreurs.head(10).iterrows():
    print("\n" + "=" * 60)
    print("Avis :", ligne["avis"])
    print("Aspect :", ligne["aspect"])
    print("Type :", ligne["type_erreur"])
    print("Sentiment attendu :", ligne["sentiment"])
    print("Sentiment Ollama :", ligne["sentiment_aspect"])

# 12. Exporter les résultats
DOSSIER.mkdir(parents=True, exist_ok=True)

erreurs.to_csv(
    DOSSIER / "erreurs_detail.csv",
    index=False,
    encoding="utf-8-sig"
)

tableau_erreurs.to_csv(
    DOSSIER / "erreurs_par_aspect.csv",
    encoding="utf-8-sig"
)

comparaison.to_csv(
    DOSSIER / "comparaison_complete.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nFichiers d'analyse enregistrés.")
