# Annotation des aspects

Utiliser le lot de développement pour examiner les anciens désaccords et ajuster le prompt.
Réserver le lot final à une lecture humaine indépendante, sans consulter les prédictions.
Les annotations historiques assistées par IA restent dans `results/evaluation_absa/`.

| Catégorie | Critère |
| --- | --- |
| design | Apparence, coupe visuelle, couleur, motif ou style. |
| sizing | Taille, longueur sur la personne, ajustement serré ou ample. |
| fabric | Composition, texture, épaisseur ou transparence du tissu. |
| comfort | Sensation au porté, gêne, chaleur ou liberté de mouvement. |
| quality | Finitions, défauts de fabrication ou durabilité. |
| price | Prix, remise ou rapport qualité-prix exprimé. |
| delivery | Expédition, délai, état du colis ou réception de la commande. |
| other | Autre caractéristique précise commentée. |

Attribuer `positif` à un éloge, `negatif` à une critique et `neutre` à une description
sans jugement clair ou à une opinion équilibrée sur la même catégorie.
Une mention d'achat ou de retour seule ne concerne pas la livraison.
Un tissu qui « fait bon marché » ne suffit pas pour annoter le prix.
Ajouter plusieurs catégories uniquement si le texte fournit des indices distincts.

Dans `annotations_manuelles.csv`, conserver le texte et l'identifiant. Ajouter une ligne
par catégorie et indiquer `verifie` sur chaque ligne relue. Si aucun aspect ne s'applique,
conserver une seule ligne avec les deux champs vides et le statut `sans_aspect`.
Le statut initial `a_verifier` marque un avis en attente.

Après vérification du lot final, lancer `python src/evaluer_absa.py`.
Le script calcule la précision, le rappel et le F1, puis indique les échecs Ollama.
Un échec de génération compte comme une absence de prédiction pour l'avis concerné.
