from fastapi import FastAPI, HTTPException
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

from .schemas import SummarizeResponse, SummarizeRequest
from .services.summarizers import summarize
from .config import REQUEST_TIMEOUT


# ============================================================
# INITIALISATION DE L'APPLICATION
# ============================================================
app = FastAPI()

# Crée un "pool" de threads (fils d'exécution).
# Le résumé de texte (summarize) est une opération lente et bloquante
# (calcul IA). Si on l'exécutait directement dans la route, elle
# bloquerait tout le serveur pendant le calcul.
# En l'exécutant dans un thread séparé, le serveur reste réactif et
# peut, en plus, appliquer un timeout (délai maximum d'attente).
executor = ThreadPoolExecutor()


# ============================================================
# ROUTE : POST /summarize
# ============================================================

@app.post("/summarize")
def application(input: SummarizeRequest):
    """
    Route appelée quand un client envoie une requête POST vers /summarize.

    Paramètre :
    - input : un objet SummarizeRequest, automatiquement validé par
      FastAPI à partir du JSON envoyé par le client. Il doit contenir
      au minimum un texte ("text") et éventuellement une longueur
      maximale de résumé ("max_length").

    Retour :
    - Un objet SummarizeResponse contenant le résumé généré.
    """

    # On lance la fonction "summarize" dans un thread séparé (en arrière-plan).
    # executor.submit(...) ne bloque pas : il renvoie immédiatement un objet
    # "future", qui représente un résultat "pas encore disponible mais qui
    # le sera plus tard".
    future = executor.submit(summarize, input.text, input.max_length)

    try:
        # future.result(timeout=...) attend le résultat du calcul,
        # mais pas plus longtemps que REQUEST_TIMEOUT secondes.
        #
        # - Si le calcul se termine à temps : on récupère le résumé.
        # - Si le calcul dépasse le temps imparti : une exception
        #   FutureTimeoutError est levée .
        resultat = future.result(timeout=REQUEST_TIMEOUT)

    except FutureTimeoutError:
        # Le résumé a pris trop de temps (ex : texte énorme, modèle lent...).
        # On renvoie une erreur HTTP 504 (Gateway Timeout), qui est le code
        # standard pour "le serveur a mis trop de temps à répondre".
        raise HTTPException(
            status_code=504,
            detail=f"Le traitement a dépassé le délai autorisé ({REQUEST_TIMEOUT}s)."
        )

    # Si tout s'est bien passé, on renvoie le résumé au client,
    # encapsulé dans le schéma de réponse attendu (SummarizeResponse).
    # FastAPI se charge de le convertir automatiquement en JSON.
    return SummarizeResponse(summary=resultat)
