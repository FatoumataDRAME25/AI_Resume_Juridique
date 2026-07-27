from transformers import pipeline, AutoTokenizer
from fastapi import HTTPException
from ..config import MODEL_NAME

MAX_TOKENS = 16384
MIN_TOKENS = 20

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
summarizer_pipeline = pipeline("summarization", model=MODEL_NAME)


def count_tokens(text: str) -> int:
    tokens = tokenizer.encode(text)
    return len(tokens)


def chunk_by_sentences(text: str, max_tokens: int) -> list[str]:
    sentences = text.split(".")
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        candidate = current_chunk + sentence + "."
        if count_tokens(candidate) <= max_tokens:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence + "."

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def chunk_text(text: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    paragraphs = text.split("\n")
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        if count_tokens(paragraph) > max_tokens:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""
            chunks.extend(chunk_by_sentences(paragraph, max_tokens))
            continue

        candidate = current_chunk + paragraph + "\n"
        if count_tokens(candidate) <= max_tokens:
            current_chunk = candidate
        else:
            chunks.append(current_chunk)
            current_chunk = paragraph + "\n"

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def summarize(text: str, max_length: int = 150) -> str:
    nb_tokens = count_tokens(text)

    if nb_tokens < MIN_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=f"Le texte est trop court pour être résumé ({nb_tokens} tokens, minimum {MIN_TOKENS})."
        )

    if nb_tokens <= MAX_TOKENS:
        result = summarizer_pipeline(text, max_length=max_length)
        return result[0]["summary_text"]

    chunks = chunk_text(text)
    partial_summaries = []

    for chunk in chunks:
        result = summarizer_pipeline(chunk, max_length=max_length)
        partial_summaries.append(result[0]["summary_text"])

    return " ".join(partial_summaries)

