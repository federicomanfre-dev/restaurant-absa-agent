"""
aggregator.py — Aggrega i risultati ABSA per aspetto.

Dato un insieme di frasi recuperate e i relativi risultati ABSA precalcolati,
calcola per ogni aspetto:
  - quante frasi sono positive, neutre, negative
  - le frasi più rappresentative da mostrare come citazioni

Questo è il modulo che trasforma un sacco di dati grezzi in un
riassunto strutturato e leggibile.
"""

import pandas as pd
from src.config import ABSA_CONFIDENCE_THRESHOLD


def aggregate(
    retrieved_sentences: pd.DataFrame,
    absa_results: pd.DataFrame,
    aspects: list[str] | None = None
) -> dict:
    """
    Aggrega i risultati ABSA per le frasi recuperate.

    Parametri:
      retrieved_sentences: DataFrame con le frasi top-k (output del Retriever)
      absa_results:        DataFrame con tutti i risultati ABSA precalcolati
      aspects:             lista di aspetti su cui aggregare (None = tutti)

    Restituisce un dizionario:
      {
        "cibo": {
          "positive": 8, "neutral": 2, "negative": 1,
          "positive_pct": 72.7,
          "top_positive": ["La pasta era deliziosa.", ...],
          "top_negative": ["Il cibo era freddo.", ...],
          "verdict": "mostly_positive"
        },
        "servizio": { ... },
        ...
      }
    """
    if len(retrieved_sentences) == 0:
        return {}

    sentence_ids = set(retrieved_sentences["sentence_id"].tolist())

    # Filtra i risultati ABSA solo per le frasi recuperate
    relevant_absa = absa_results[
        absa_results["sentence_id"].isin(sentence_ids) &
        (absa_results["confidence"] >= ABSA_CONFIDENCE_THRESHOLD)
    ]

    if aspects is not None:
        relevant_absa = relevant_absa[relevant_absa["aspect"].isin(aspects)]

    # Merge con il testo delle frasi per le citazioni
    merged = relevant_absa.merge(
        retrieved_sentences[["sentence_id", "sentence", "similarity"]],
        on="sentence_id",
        how="left"
    )

    summary = {}
    for aspect in merged["aspect"].unique():
        aspect_data = merged[merged["aspect"] == aspect]

        counts = aspect_data["polarity"].value_counts().to_dict()
        pos = counts.get("positive", 0)
        neu = counts.get("neutral",  0)
        neg = counts.get("negative", 0)
        total = pos + neu + neg

        if total == 0:
            continue

        # Frasi rappresentative: ordinate per confidence
        top_pos = (
            aspect_data[aspect_data["polarity"] == "positive"]
            .sort_values("confidence", ascending=False)
            .head(2)["sentence"]
            .tolist()
        )
        top_neg = (
            aspect_data[aspect_data["polarity"] == "negative"]
            .sort_values("confidence", ascending=False)
            .head(2)["sentence"]
            .tolist()
        )

        # Verdetto sintetico
        pos_pct = (pos / total) * 100
        neg_pct = (neg / total) * 100
        if pos_pct >= 70:
            verdict = "mostly_positive"
        elif neg_pct >= 70:
            verdict = "mostly_negative"
        elif pos_pct >= neg_pct:
            verdict = "mixed_positive"
        else:
            verdict = "mixed_negative"

        summary[aspect] = {
            "positive":     pos,
            "neutral":      neu,
            "negative":     neg,
            "total":        total,
            "positive_pct": round(pos_pct, 1),
            "negative_pct": round(neg_pct, 1),
            "top_positive": top_pos,
            "top_negative": top_neg,
            "verdict":      verdict
        }

    return summary
