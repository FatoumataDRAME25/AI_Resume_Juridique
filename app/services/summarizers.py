from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from app.config import settings



def load_model():
    tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(settings.model_name)
    return tokenizer, model


def count_tokens(text: str, tokenizer) -> int:
    tokens = tokenizer.encode(text, truncation=False)
    return len(tokens)


def split_into_paragraphs(text: str) -> list[str]:
    """
    Découpe un texte brut en une liste de paragraphes,
    en se basant sur les doubles retours à la ligne (\n\n)
    qui séparent généralement deux paragraphes dans un texte.
    """
    # On découpe le texte à chaque double saut de ligne
    paragraphs = text.split("\n\n")
    
    # On enlève les espaces superflus en début/fin de chaque paragraphe,
    # et on élimine les paragraphes vides (ex: doubles \n\n\n accidentels)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    return paragraphs

def group_paragraphs_into_chunks(paragraphs: list[str], tokenizer, max_tokens: int) -> list[str]:
    """
    Regroupe une liste de paragraphes en chunks, chacun restant
    sous la limite de tokens du modèle. Si un paragraphe seul dépasse
    déjà la limite, on le redécoupe par phrases.
    """
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        # On teste ce que donnerait le chunk actuel + ce nouveau paragraphe
        candidate = (current_chunk + "\n\n" + paragraph).strip()
        candidate_length = count_tokens(candidate, tokenizer)

        if candidate_length <= max_tokens:
            # Ça tient encore dans la limite : on ajoute le paragraphe au chunk en cours
            current_chunk = candidate
        else:
            # Ça dépasserait la limite : on clôt le chunk actuel (s'il n'est pas vide)
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            # Le paragraphe seul dépasse-t-il déjà la limite à lui seul ?
            paragraph_length = count_tokens(paragraph, tokenizer)
            if paragraph_length > max_tokens:
                # Cas limite : on redécoupe ce paragraphe par phrases
                chunks.extend(split_long_paragraph_by_sentences(paragraph, tokenizer, max_tokens))
            else:
                # Sinon, ce paragraphe devient le début du prochain chunk
                current_chunk = paragraph

    # Ne pas oublier le dernier chunk en cours de construction
    # (CETTE PARTIE EST MAINTENANT EN DEHORS DU FOR, C'EST LA CORRECTION)
    if current_chunk:
        chunks.append(current_chunk)

    return chunks



def split_long_paragraph_by_sentences(paragraph: str, tokenizer, max_tokens: int) -> list[str]:
    """
    Découpe un paragraphe trop long en chunks plus petits,
    en respectant les frontières de phrases (jamais couper une phrase en deux).
    """
    # Découpage simple par phrases : on coupe après chaque point suivi d'un espace
    sentences = paragraph.split(". ")
    
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        candidate = (current_chunk + ". " + sentence).strip()
        if count_tokens(candidate, tokenizer) <= max_tokens:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def summarize_chunk(text: str, tokenizer, model, max_summary_length: int = 200) -> str:
    """
    Génère le résumé d'un seul chunk de texte à l'aide du modèle chargé.
    """
    # On encode le texte en tenseurs, en tronquant si jamais (sécurité,
    # ne devrait pas arriver puisqu'on a déjà respecté la limite en amont)
    inputs = tokenizer(text, return_tensors="pt", truncation=True)

    # Génération du résumé par le modèle
    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_summary_length,
        min_length=10,
        do_sample=False
    )

    # Décodage des tokens générés en texte lisible
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary



def summarize_document(text: str, tokenizer, model) -> str:
    """
    Fonction principale : décide si le texte tient directement dans
    la fenêtre du modèle, ou s'il faut le découper (map-reduce),
    puis retourne le résumé final.
    """
    max_tokens = model.config.max_encoder_position_embeddings \
        if hasattr(model.config, "max_encoder_position_embeddings") \
        else model.config.max_position_embeddings

    total_tokens = count_tokens(text, tokenizer)

    # Cas simple : le texte tient dans la fenêtre du modèle
    if total_tokens <= max_tokens:
        return summarize_chunk(text, tokenizer, model)

    # Cas complexe : découpage en chunks + résumé de chaque chunk (map)
    paragraphs = split_into_paragraphs(text)
    chunks = group_paragraphs_into_chunks(paragraphs, tokenizer, max_tokens)
    chunk_summaries = [summarize_chunk(chunk, tokenizer, model) for chunk in chunks]

    # Agrégation des résumés de chunks (reduce)
    combined_summary_text = "\n\n".join(chunk_summaries)

    # Si le résumé combiné est encore trop long, on refait un résumé final
    if count_tokens(combined_summary_text, tokenizer) > max_tokens:
        return summarize_chunk(combined_summary_text, tokenizer, model)

    return combined_summary_text