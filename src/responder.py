"""
responder.py — Genera la risposta testuale finale.

Traduce il dizionario di aggregazione in una risposta leggibile.
Approccio deliberatamente template-based (no LLM nel critical path):
  - Ogni claim è ancorato a frasi reali estratte dalle recensioni
  - Zero allucinazioni: il sistema non inventa niente
  - Completamente trasparente e difendibile all'esame

Questa è una scelta progettuale forte: la "generazione" della risposta
è deterministica e tracciabile, non probabilistica.
"""

VERDICT_EMOJI = {
    "mostly_positive":  "✅",
    "mixed_positive":   "🟡",
    "mixed_negative":   "🟠",
    "mostly_negative":  "❌"
}

VERDICT_TEXT = {
    "mostly_positive":  "per lo più positivo",
    "mixed_positive":   "misto (più positivo)",
    "mixed_negative":   "misto (più negativo)",
    "mostly_negative":  "per lo più negativo"
}

ASPECT_LABELS = {
    "cibo":      "🍽️  Cibo",
    "servizio":  "👤  Servizio",
    "atmosfera": "🏠  Atmosfera",
    "prezzo":    "💰  Prezzo"
}


def render(
    restaurant_name: str,
    summary: dict,
    n_sentences_retrieved: int
) -> str:
    """
    Genera la risposta in formato testo leggibile.

    Parametri:
      restaurant_name:        nome del ristorante
      summary:                output di aggregator.aggregate()
      n_sentences_retrieved:  quante frasi sono state analizzate
    """
    if not summary:
        return (
            f"Mi dispiace, non ho trovato informazioni sufficienti "
            f"su **{restaurant_name}** per rispondere a questa domanda."
        )

    lines = []
    lines.append(f"\n{'='*55}")
    lines.append(f"  {restaurant_name}")
    lines.append(f"  (analizzate {n_sentences_retrieved} frasi da recensioni reali)")
    lines.append(f"{'='*55}\n")

    # Ordine di visualizzazione degli aspetti
    aspect_order = ["cibo", "servizio", "atmosfera", "prezzo"]
    aspects_to_show = [a for a in aspect_order if a in summary]
    # Aggiungi eventuali aspetti non in ordine standard
    aspects_to_show += [a for a in summary if a not in aspect_order]

    for aspect in aspects_to_show:
        data = summary[aspect]
        label = ASPECT_LABELS.get(aspect, aspect.capitalize())
        emoji = VERDICT_EMOJI[data["verdict"]]
        verdict = VERDICT_TEXT[data["verdict"]]

        lines.append(f"{label}")
        lines.append(
            f"  Sentiment: {emoji} {verdict} "
            f"({data['positive_pct']}% positivo, "
            f"{data['negative_pct']}% negativo, "
            f"su {data['total']} menzioni)"
        )

        if data["top_positive"]:
            lines.append("  Cosa dicono di buono:")
            for quote in data["top_positive"]:
                lines.append(f'    + "{quote}"')

        if data["top_negative"]:
            lines.append("  Critiche:")
            for quote in data["top_negative"]:
                lines.append(f'    - "{quote}"')

        lines.append("")

    lines.append(f"{'='*55}")
    lines.append(
        "ℹ️  Le citazioni sono frasi reali dalle recensioni. "
        "Nessuna risposta è generata o inventata."
    )

    return "\n".join(lines)
