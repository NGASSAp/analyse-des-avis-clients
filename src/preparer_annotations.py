
from pathlib import Path
import hashlib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DOSSIER = BASE_DIR / "results" / "evaluation_absa"
DOSSIER.mkdir(parents=True, exist_ok=True)

# Charger les avis analysés
df = pd.read_csv(
    BASE_DIR / "results" / "aspects_detail.csv",
    encoding="utf-8-sig"
)

# Garantir un identifiant pour chaque texte
if "avis_id" not in df.columns:
    df["avis_id"] = df["avis"].apply(
        lambda t: hashlib.sha256(
            str(t).encode("utf-8")
        ).hexdigest()
    )

# Sélectionner 30 avis distincts
avis_uniques = df[
    ["avis_id", "avis"]
].drop_duplicates(subset=["avis_id"])

echantillon = avis_uniques.sample(
    n=min(30, len(avis_uniques)),
    random_state=42
).sort_values("avis_id")

# Exporter les avis à annoter
echantillon.to_csv(
    DOSSIER / "avis_a_annoter.csv",
    index=False,
    encoding="utf-8-sig"
)

# Créer un modèle d'annotations vierge
annotations = echantillon.copy()
annotations["aspect"] = ""
annotations["sentiment"] = ""

annotations.to_csv(
    DOSSIER / "annotations_manuelles.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Avis sélectionnés :", len(echantillon))
print("Fichiers créés dans :", DOSSIER)
