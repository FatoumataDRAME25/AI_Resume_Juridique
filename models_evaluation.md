# Évaluation des modèles candidats — Résumé de documents juridiques

## Modèle 1 : facebook/bart-large-cnn

- **Architecture** : BART (encoder-decoder symétrique)
- **Licence** : MIT — usage commercial autorisé
- **Fenêtre de contexte (entrée)** : 1024 tokens maximum (`max_position_embeddings`)
- **Cas d'usage recommandé** : textes courts à moyens (articles de presse, e-mails, synthèses d'une page)
- **Limite pour ce projet** : un contrat de plusieurs pages dépasse largement cette fenêtre — nécessite un chunking systématique avec risque de perte d'information si mal géré.

## Modèle 2 : pszemraj/led-base-book-summary

- **Architecture** : LED (Longformer Encoder-Decoder)
- **Licence** : à vérifier directement sur le tag structuré de la page Hugging Face avant usage commercial — le README mentionne une possible licence bsd-3-clause héritée du dataset d'entraînement (BookSum, Salesforce), à distinguer de la licence du code du modèle lui-même.
- **Fenêtre de contexte (entrée)** : jusqu'à 16384 tokens
- **Cas d'usage recommandé** : documents longs (livres, rapports, contrats juridiques)
- **Avantage pour ce projet** : couvre la quasi-totalité d'un contrat sans troncature significative.

## Modèle retenu

**LED-base-book-summary** est le modèle principal retenu pour ce projet, car sa fenêtre de 16384 tokens correspond au cas d'usage réel (contrats et appels d'offres longs). BART-large-cnn reste une option de repli pour des textes courts si besoin de rapidité.



