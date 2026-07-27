from fastapi import FastAPI, HTTPException
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from .schemas import SummarizeResponse, SummarizeRequest
from .services.summarizers import summarize
from .config import REQUEST_TIMEOUT

app = FastAPI()
executor = ThreadPoolExecutor()

@app.post("/summarize")
def application(input: SummarizeRequest):
    future = executor.submit(summarize, input.text, input.max_length)
    try:
        resultat = future.result(timeout=REQUEST_TIMEOUT)
    except FutureTimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Le traitement a dépassé le délai autorisé ({REQUEST_TIMEOUT}s)."
        )
    return SummarizeResponse(summary=resultat)
