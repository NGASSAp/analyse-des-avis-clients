import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from uuid import uuid4

import pandas as pd
from sklearn.model_selection import train_test_split


def charger_echantillon(
    fichier: Path, taille: int = 100, *,
    textes_exclus: set[str] | None = None, ids_exclus: set[str] | None = None,
) -> pd.DataFrame:
    avis = pd.read_csv(fichier)
    avis = avis.dropna(subset=["avis", "sentiment_reel"]).copy()
    avis["avis"] = avis["avis"].str.strip()
    avis = avis[avis["avis"].ne("")].copy()
    if avis.empty:
        raise ValueError("Le CSV de test ne contient aucun avis exploitable.")

    empreintes = avis["avis"].map(lambda texte: sha256(texte.encode("utf-8")).hexdigest())
    occurrences = empreintes.groupby(empreintes).cumcount().astype(str)
    avis.insert(0, "avis_id", empreintes + "-" + occurrences)
    if textes_exclus:
        exclus = {" ".join(texte.casefold().split()) for texte in textes_exclus}
        textes = avis["avis"].map(lambda texte: " ".join(texte.casefold().split()))
        avis = avis[~textes.isin(exclus)]
    if ids_exclus:
        avis = avis[~avis["avis_id"].isin(ids_exclus)]
    if avis.empty:
        raise ValueError("Aucun avis indépendant disponible après les exclusions.")
    if len(avis) <= taille:
        return avis.reset_index(drop=True)

    classes = avis["sentiment_reel"]
    effectifs = classes.value_counts()
    if effectifs.min() >= 2 and len(avis) - taille >= len(effectifs):
        echantillon, _ = train_test_split(
            avis, train_size=taille, stratify=classes, random_state=42
        )
    else:
        print("Stratification impossible pour ce CSV. Tirage aléatoire reproductible.")
        echantillon = avis.sample(n=taille, random_state=42)
    return echantillon.reset_index(drop=True)


def exporter_csv(tableau: pd.DataFrame, sortie: Path, encodage: str = "utf-8-sig"):
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=sortie.parent, delete=False) as fichier:
        temporaire = Path(fichier.name)

    try:
        tableau.to_csv(temporaire, index=False, encoding=encodage)
        if sortie.is_file():
            historique = sortie.parent / "historique"
            historique.mkdir(exist_ok=True)
            date = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            archive = historique / f"{sortie.stem}_{date}_{uuid4().hex[:8]}.csv"
            copyfile(sortie, archive)
        temporaire.replace(sortie)
    finally:
        temporaire.unlink(missing_ok=True)





def decoder_reponse_ollama(reponse):
    reponse.raise_for_status()
    try:
        contenu = reponse.json()["response"]
        if not isinstance(contenu, str):
            raise TypeError("Le champ response doit être du texte.")
        return json.loads(contenu)
    except (KeyError, TypeError, ValueError) as erreur:
        raise ValueError("Ollama a renvoyé un JSON illisible.") from erreur
