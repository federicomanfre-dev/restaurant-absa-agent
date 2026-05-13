"""
preprocessing.py — Carica il dataset e divide le recensioni in frasi.

Perché lo facciamo:
- Il modello ABSA lavora a livello di frase, non di recensione intera.
  Una recensione può dire "il cibo era ottimo ma il servizio era lento":
  dividerla in frasi ci permette di catturare entrambi i sentimenti
  su aspetti diversi.
- Usiamo NLTK sent_tokenize, leggero e funzionale anche per l'italiano.
"""

import json
import os
import pandas as pd
import nltk
from src.config import REVIEWS_FILE, SENTENCES_FILE, PROCESSED_DIR

# Scarica il tokenizer di frasi di NLTK se non è già presente
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carica il JSON e restituisce due DataFrame: ristoranti e recensioni."""
    with open(REVIEWS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    restaurants = pd.DataFrame(data["restaurants"])
    reviews = pd.DataFrame(data["reviews"])
    return restaurants, reviews


def split_into_sentences(reviews: pd.DataFrame) -> pd.DataFrame:
    """
    Divide ogni recensione in frasi.

    Input:  DataFrame con colonne [review_id, business_id, stars, text]
    Output: DataFrame con colonne [sentence_id, review_id, business_id, stars, sentence]

    Ogni riga corrisponde a una singola frase, identificata da sentence_id
    (es. "rev_001_s0", "rev_001_s1", ...).
    """
    rows = []
    for _, row in reviews.iterrows():
        sentences = nltk.sent_tokenize(row["text"])
        for idx, sent in enumerate(sentences):
            sent = sent.strip()
            if len(sent) > 15:  # ignoriamo frasi troppo corte (rumore)
                rows.append({
                    "sentence_id": f"{row['review_id']}_s{idx}",
                    "review_id":   row["review_id"],
                    "business_id": row["business_id"],
                    "stars":       row["stars"],
                    "sentence":    sent
                })
    return pd.DataFrame(rows)


def run():
    """Entry point: carica dati, divide in frasi, salva su disco."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print("Caricamento dati...")
    restaurants, reviews = load_raw_data()
    print(f"  Ristoranti: {len(restaurants)}")
    print(f"  Recensioni: {len(reviews)}")

    print("Divisione in frasi...")
    sentences = split_into_sentences(reviews)
    print(f"  Frasi totali: {len(sentences)}")

    sentences.to_parquet(SENTENCES_FILE, index=False)
    print(f"  Salvato in: {SENTENCES_FILE}")

    return restaurants, reviews, sentences


if __name__ == "__main__":
    run()
