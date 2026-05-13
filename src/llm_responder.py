"""
llm_responder.py — Genera la risposta finale usando Ollama (llama3.2).

Invece del template fisso, passa i risultati ABSA aggregati al modello
come contesto e lascia che generi una risposta in italiano naturale.

Il modello NON inventa niente: lavora solo sui dati che gli diamo noi
(percentuali, citazioni reali). È ancora RAG, ma con LLM in coda.
"""

import requests

OLLAMA_URL  = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:latest"

ASPECT_IT = {
    "cibo":      "cibo",
    "servizio":  "servizio",
    "atmosfera": "atmosfera",
    "prezzo":    "prezzo"
}

VERDICT_IT = {
    "mostly_positive": "per lo più positivo",
    "mixed_positive":  "misto (tendenza positiva)",
    "mixed_negative":  "misto (tendenza negativa)",
    "mostly_negative": "per lo più negativo"
}


def _detect_main_aspect(query: str) -> str | None:
    """Rileva l'aspetto principale dalla query usando il lessico."""
    from src.config import ASPECT_LEXICON
    query_lower = query.lower()
    for aspect, keywords in ASPECT_LEXICON.items():
        if any(kw in query_lower for kw in keywords):
            return aspect
    return None  # nessun aspetto specifico → risposta generale


def _build_prompt(restaurant_name: str, summary: dict, n_sentences: int, query: str = "") -> str:
    """
    Costruisce il prompt da passare a llama3.2.
    Gli diamo i dati aggregati e le citazioni reali — lui ci scrive sopra.
    """
    main_aspect = _detect_main_aspect(query)
    aspect_label = ASPECT_IT.get(main_aspect, None) if main_aspect else None

    lines = []
    lines.append(
        f"Sei un assistente che aiuta gli utenti a scegliere ristoranti. "
        f"Rispondi SEMPRE in italiano corretto. Zero parole inglesi. "
        f"Non inventare nulla: usa solo i dati qui sotto, che provengono da recensioni reali."
    )
    lines.append(f"\nRistorante: {restaurant_name}")
    lines.append(f"Domanda dell'utente: {query}\n")
    lines.append("Dati dal sistema ABSA (Aspect-Based Sentiment Analysis):\n")

    aspect_order = ["cibo", "servizio", "atmosfera", "prezzo"]
    for aspect in aspect_order:
        if aspect not in summary:
            continue
        data = summary[aspect]
        label = ASPECT_IT.get(aspect, aspect)
        verdict = VERDICT_IT.get(data["verdict"], data["verdict"])

        lines.append(f"— {label.upper()}: {verdict}")
        lines.append(f"  {data['positive_pct']}% positivo, {data['negative_pct']}% negativo ({data['total']} menzioni)")

        if data["top_positive"]:
            lines.append("  Citazioni positive:")
            for q in data["top_positive"]:
                lines.append(f'    • "{q}"')

        if data["top_negative"]:
            lines.append("  Citazioni negative:")
            for q in data["top_negative"]:
                lines.append(f'    • "{q}"')
        lines.append("")

    if aspect_label:
        altri = [ASPECT_IT[a] for a in ASPECT_IT if a != main_aspect and a in summary]
        altri_str = ", ".join(altri) if altri else ""
        lines.append(
            f"\nL'utente chiede principalmente del {aspect_label}. "
            f"Scrivi 5-6 frasi approfondite sul {aspect_label}, citando 2-3 frasi reali dalle recensioni, "
            f"sia positive che negative se presenti. "
            f"OBBLIGATORIO: aggiungi poi 1-3 frasi finali che accennano brevemente a {altri_str}. "
            f"Regole: solo italiano, niente elenchi o grassetti, testo scorrevole."
        )
    else:
        lines.append(
            "\nL'utente chiede una valutazione generale del ristorante. "
            "Scrivi un paragrafo di massimo 5 frasi che tocca tutti gli aspetti presenti, "
            "citando una o due frasi reali. "
            "Regole: solo italiano, niente elenchi o grassetti, testo scorrevole."
        )

    return "\n".join(lines)


def render(
    restaurant_name: str,
    summary: dict,
    n_sentences_retrieved: int,
    query: str = ""
) -> str:
    """
    Genera la risposta usando llama3.2 via Ollama.
    Se Ollama non è raggiungibile, cade back sul template classico.
    """
    if not summary:
        return (
            f"Mi dispiace, non ho trovato informazioni sufficienti "
            f"su **{restaurant_name}** per rispondere a questa domanda."
        )

    prompt = _build_prompt(restaurant_name, summary, n_sentences_retrieved, query)

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 600
                }
            },
            timeout=60
        )
        response.raise_for_status()
        text = response.json()["response"].strip()

        header = f"\n{'='*55}\n  {restaurant_name}\n  (analizzate {n_sentences_retrieved} frasi da recensioni reali)\n{'='*55}\n"
        footer = f"\n{'='*55}"
        return header + text + footer

    except Exception as e:
        # Fallback al template classico se Ollama non risponde
        print(f"[llm_responder] Ollama non raggiungibile ({e}), uso template classico.")
        from src import responder
        return responder.render(restaurant_name, summary, n_sentences_retrieved)
