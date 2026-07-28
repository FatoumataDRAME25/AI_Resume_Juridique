
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
import asyncio

from app.schemas import SummarizeRequest, SummarizeResponse
from app.services.summarizers import load_model, count_tokens, summarize_document


# --- Lifespan : code exécuté au démarrage et à l'arrêt du serveur ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Démarrage : on charge le modèle et le tokenizer UNE SEULE FOIS,
    # puis on les stocke dans app.state pour qu'ils soient accessibles
    # depuis n'importe quelle route ensuite.
    tokenizer, model = load_model()
    app.state.tokenizer = tokenizer
    app.state.model = model

    yield  # <-- l'application tourne normalement à partir d'ici

    # Arrêt : rien à nettoyer explicitement ici pour notre cas,
    # mais c'est l'endroit où on le ferait (fermeture de connexions, etc.)


app = FastAPI(lifespan=lifespan)


# --- Route principale ---
@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(request: SummarizeRequest):
    """
    Reçoit un texte et retourne son résumé.
    Gère les cas limites : texte vide, texte trop court.
    Applique un timeout pour éviter qu'une requête ne bloque indéfiniment.
    """
    text = request.text.strip()

    # --- Cas limite 1 : texte vide ou uniquement des espaces ---
    if not text:
        raise HTTPException(status_code=400, detail="Le texte fourni est vide.")

    # --- Cas limite 2 : texte trop court pour être résumé utilement ---
    tokenizer = app.state.tokenizer
    model = app.state.model

    token_count = count_tokens(text, tokenizer)
    MIN_TOKENS = 20  # seuil choisi arbitrairement : en dessous, résumer n'a pas de sens

    if token_count < MIN_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=f"Le texte est trop court pour être résumé ({token_count} tokens, minimum {MIN_TOKENS})."
        )

    # --- Exécution avec timeout ---
    TIMEOUT_SECONDS = 60
    try:
        # summarize_document est une fonction synchrone (bloquante) ;
        # on l'exécute dans un thread séparé pour ne pas bloquer le serveur,
        # et on lui impose un délai maximal.
        summary = await asyncio.wait_for(
            asyncio.to_thread(summarize_document, text, tokenizer, model),
            timeout=TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Le traitement a dépassé le délai maximal autorisé."
        )

    return SummarizeResponse(summary=summary)