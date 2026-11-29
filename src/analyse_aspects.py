import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if __package__:
    from .aspect_analysis import exporter_aspects
else:
    from aspect_analysis import exporter_aspects

BASE_DIR = Path(__file__).resolve().parent.parent

fichier = BASE_DIR / "results" / "aspects_detail.csv"
print("Génération du détail des aspects avec Ollama...")
df = exporter_aspects(fichier)


# Examiner les aspects extraits pour 5 avis
for avis, groupe in list(df.groupby("avis"))[:5]:

    print("\n" + "=" * 70)
    print("AVIS :", avis)

    print("\nASPECTS DÉTECTÉS :")

    for _, ligne in groupe.iterrows():
        print(f"- {ligne['aspect']} : "f"{ligne['sentiment_aspect']}")


if df.empty:
    raise SystemExit("Aucun aspect à afficher.")

# Affichage des résultats
print("\nNombre d'occurrences par aspect :")
print(df["aspect"].value_counts())

print("\nRépartition des sentiments par aspect :")
tableau = pd.crosstab(df["aspect"], df["sentiment_aspect"])

print(tableau)

# Graphique
tableau.plot(kind="bar", stacked=True, figsize=(10, 6))

plt.title("Sentiments par aspect du produit")
plt.xlabel("Aspect")
plt.ylabel("Nombre d'occurrences")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
