from transformers import pipeline, AutoTokenizer
from fastapi import HTTPException
from ..config import MODEL_NAME

# Nombre maximum de tokens que le modèle peut traiter en une seule fois
MAX_TOKENS = 16384

# Nombre minimum de tokens requis pour qu'un résumé ait un sens
# (pas la peine de résumer une phrase de 5 mots)
MIN_TOKENS = 20


# ============================================================
# CHARGEMENT DU MODELE (fait une seule fois au démarrage)
# ============================================================

# Le "tokenizer" transforme le texte en tokens (unités comprises par l'IA)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Le "pipeline" est l'outil tout prêt qui va générer les résumés
summarizer_pipeline = pipeline("summarization", model=MODEL_NAME)


# ============================================================
# FONCTION UTILITAIRE : compter les tokens d'un texte
# ============================================================
def count_tokens(text: str) -> int:
    """
    Compte le nombre de tokens d'un texte.
    Un token n'est pas forcément un mot entier : cela peut être un
    morceau de mot, une ponctuation, etc.
    """
    tokens = tokenizer.encode(text)
    return len(tokens)


# ============================================================
# FONCTION : découper un texte en morceaux (chunks)
# ============================================================
def chunk_text(text: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """
    Découpe un texte en plusieurs morceaux, chacun ne dépassant pas
    'max_tokens' tokens.

    Méthode simple : on découpe le texte phrase par phrase (en
    utilisant le point "." comme séparateur), puis on regroupe les
    phrases dans des morceaux tant que la limite n'est pas dépassée.
    """

    # Étape 1 : on sépare le texte en phrases grâce au point
    phrases = text.split(".")

    # Liste finale des morceaux de texte (chunks) qu'on va renvoyer
    chunks = []

    # Le morceau qu'on est en train de construire petit à petit
    morceau_en_cours = ""

    # On parcourt chaque phrase une par une
    for phrase in phrases:

        # On ignore les phrases vides (peut arriver après un split)
        phrase = phrase.strip()
        if not phrase:
            continue

        # On imagine le nouveau morceau si on ajoute cette phrase
        morceau_possible = morceau_en_cours + phrase + ". "

        # Si ce nouveau morceau ne dépasse pas la limite, on le garde
        if count_tokens(morceau_possible) <= max_tokens:
            morceau_en_cours = morceau_possible

        # Sinon, la phrase ne rentre plus dans le morceau actuel
        else:
            # On sauvegarde le morceau actuel (s'il contient quelque chose)
            if morceau_en_cours:
                chunks.append(morceau_en_cours)

            # On recommence un nouveau morceau avec la phrase actuelle
            morceau_en_cours = phrase + ". "

    # A la fin de la boucle, il reste peut-être un dernier morceau
    # non sauvegardé : on l'ajoute à la liste
    if morceau_en_cours:
        chunks.append(morceau_en_cours)

    return chunks


# ============================================================
# FONCTION PRINCIPALE : résumer un texte
# ============================================================
def summarize(text: str, max_length: int = 150) -> str:
    """
    Résume un texte.

    - Si le texte est trop court : erreur.
    - Si le texte est assez petit : on le résume directement.
    - Si le texte est trop long : on le découpe, on résume chaque
      morceau, puis on assemble les résumés.
    """

    # On compte le nombre de tokens du texte de départ
    nb_tokens = count_tokens(text)

    # Cas 1 : le texte est trop court pour être résumé
    if nb_tokens < MIN_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Le texte est trop court pour être résumé "
                f"({nb_tokens} tokens, minimum {MIN_TOKENS})."
            )
        )

    # Cas 2 : le texte tient dans la limite du modèle -> résumé direct
    if nb_tokens <= MAX_TOKENS:
        resultat = summarizer_pipeline(text, max_length=max_length)
        # Le pipeline renvoie une liste, on prend le premier élément
        # et on récupère le texte du résumé
        return resultat[0]["summary_text"]

    # Cas 3 : le texte est trop long -> on le découpe en morceaux
    morceaux = chunk_text(text)

    # On va stocker ici le résumé de chaque morceau
    resumes_partiels = []

    for morceau in morceaux:
        resultat = summarizer_pipeline(morceau, max_length=max_length)
        resumes_partiels.append(resultat[0]["summary_text"])

    # On assemble tous les résumés partiels en un seul texte final
    resume_final = " ".join(resumes_partiels)

    return resume_final
