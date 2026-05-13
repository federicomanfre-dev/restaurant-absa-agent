"""
run_absa.py — Pre-calcola ABSA su tutte le frasi del dataset.

Esegui questo script UNA SOLA VOLTA dopo build_index.py.
I risultati vengono salvati su disco e riutilizzati a ogni query
senza dover rieseguire il modello (che è lento).

Questa è la scelta chiave per avere una demo veloce all'esame:
il modello gira offline, i risultati sono già pronti.

Tempo stimato:
  - Dataset di esempio (~500 frasi):  2-5 minuti su CPU
  - Dataset Yelp (~120k frasi):       30-60 minuti su CPU

Output:
  data/processed/absa_results.parquet
  con colonne: sentence_id, business_id, aspect, polarity, confidence
"""

import os
import sys
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.absa   import ABSAAnalyzer
from src.config import (
    SENTENCES_FILE, ABSA_RESULTS_FILE, PROCESSED_DIR,
    ASPECT_LEXICON, ABSA_CONFIDENCE_THRESHOLD
)


def sentence_matches_aspect(sentence: str, aspect: str) -> bool:
    """
    Controlla se la frase contiene almeno una keyword dell'aspetto.

    Questo è il filtro lessicale: non eseguiamo il modello ABSA
    su tutte le combinazioni (troppo lento), ma solo sulle coppie
    (frase, aspetto) dove la frase è rilevante per l'aspetto.

    È anche il punto più "explainable" del sistema: posso mostrare
    esattamente quale keyword ha triggerato l'analisi.
    """
    sentence_lower = sentence.lower()
    keywords = ASPECT_LEXICON[aspect]
    return any(kw in sentence_lower for kw in keywords)


def run_absa():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print("\nCaricamento frasi segmentate...")
    sentences_df = pd.read_parquet(SENTENCES_FILE)
    print(f"  Frasi totali: {len(sentences_df)}")

    print("\nCaricamento modello ABSA...")
    analyzer = ABSAAnalyzer()

    # ── Costruiamo le coppie (frase, aspetto) da analizzare ──────────────────
    pairs_to_analyze = []
    for _, row in sentences_df.iterrows():
        for aspect in ASPECT_LEXICON.keys():
            if sentence_matches_aspect(row["sentence"], aspect):
                pairs_to_analyze.append({
                    "sentence_id": row["sentence_id"],
                    "business_id": row["business_id"],
                    "sentence":    row["sentence"],
                    "aspect":      aspect
                })

    print(f"\n  Coppie (frase, aspetto) da analizzare: {len(pairs_to_analyze)}")
    print("  (solo frasi che contengono keyword dell'aspetto)")

    # ── Esecuzione ABSA ───────────────────────────────────────────────────────
    results = []
    print("\nEsecuzione ABSA (potrebbe richiedere qualche minuto)...")

    for pair in tqdm(pairs_to_analyze, desc="ABSA"):
        pred = analyzer.predict(pair["sentence"], pair["aspect"])
        results.append({
            "sentence_id": pair["sentence_id"],
            "business_id": pair["business_id"],
            "aspect":      pair["aspect"],
            "polarity":    pred["polarity"],
            "confidence":  pred["confidence"]
        })

    # ── Salvataggio ───────────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    results_df.to_parquet(ABSA_RESULTS_FILE, index=False)

    print(f"\n✅ ABSA completato.")
    print(f"   Risultati salvati: {ABSA_RESULTS_FILE}")
    print(f"   Righe totali: {len(results_df)}")

    # Statistiche rapide
    print("\nDistribuzione polarità:")
    print(results_df["polarity"].value_counts().to_string())

    print("\nDistribuzione per aspetto:")
    print(results_df.groupby("aspect")["polarity"].value_counts().to_string())


if __name__ == "__main__":
    run_absa()
