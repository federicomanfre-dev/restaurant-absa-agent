"""
retriever.py — Trova il ristorante e recupera le frasi più rilevanti.

Questo modulo implementa la parte RAG (Retrieval-Augmented Generation):
1. Fuzzy match del nome ristorante nella query dell'utente
2. Embedding della query con sentence-transformers
3. Ricerca cosine similarity su FAISS per trovare le frasi più pertinenti

Perché FAISS?
  È una libreria di Facebook per la ricerca vettoriale efficiente.
  Con 500 frasi gira istantaneamente su CPU. Con milioni di frasi
  (Yelp intero) sarebbe comunque veloce grazie agli indici approssimati.
"""

import numpy as np
import faiss
import pandas as pd
from rapidfuzz import process, fuzz
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL, EMBEDDINGS_FILE, FAISS_INDEX_FILE,
    SENTENCES_FILE, TOP_K
)


class Retriever:
    def __init__(self):
        print("Caricamento modello di embedding...")
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        print("Caricamento indice FAISS e frasi...")
        self.sentences_df = pd.read_parquet(SENTENCES_FILE)
        self.embeddings   = np.load(EMBEDDINGS_FILE).astype("float32")
        self.index        = faiss.read_index(FAISS_INDEX_FILE)

        # Lista nomi ristoranti per fuzzy matching
        self.restaurant_names = (
            self.sentences_df[["business_id"]]
            .drop_duplicates()
            .merge(
                self.sentences_df[["business_id"]].drop_duplicates(),
                on="business_id"
            )
        )
        # Dizionario business_id → nome (ricavato dalle frasi)
        # Carichiamo i nomi dal file JSON per semplicità
        import json, os
        from src.config import REVIEWS_FILE
        with open(REVIEWS_FILE, "r") as f:
            data = json.load(f)
        self.id_to_name = {r["business_id"]: r["name"] for r in data["restaurants"]}
        self.name_to_id = {v: k for k, v in self.id_to_name.items()}

    # ── 1. Fuzzy match del ristorante ─────────────────────────────────────────

    def find_restaurant(self, query: str) -> tuple[str | None, str | None]:
        """
        Cerca il nome di un ristorante nella query usando fuzzy matching.

        Restituisce (business_id, nome) oppure (None, None) se non trovato.

        Esempio:
            "Com'è il cibo da Trattoria da Mario?" → ("rest_001", "Trattoria da Mario")
            "Il servizio da Bella Napoli è buono?" → ("rest_002", "Pizzeria Bella Napoli")
        """
        names = list(self.name_to_id.keys())
        result = process.extractOne(
            query,
            names,
            scorer=fuzz.partial_ratio,
            score_cutoff=50   # sotto 50% di similarità ignoriamo
        )
        if result is None:
            return None, None
        matched_name, score, _ = result
        return self.name_to_id[matched_name], matched_name

    # ── 2. Retrieval vettoriale ───────────────────────────────────────────────

    def search(self, business_id: str, query: str, k: int = TOP_K) -> pd.DataFrame:
        """
        Recupera le k frasi più simili alla query, filtrate per ristorante.

        Flusso:
          1. Filtra l'indice sulle righe del ristorante richiesto
          2. Embedding della query
          3. Cosine similarity con le frasi del ristorante
          4. Ordina per score e prende le top-k

        Nota: filtriamo PRIMA per ristorante, poi facciamo similarity.
        È più semplice e corretto rispetto a fare retrieval globale
        e sperare che le frasi giuste finiscano in top-k.
        """
        # Frasi del ristorante
        mask = self.sentences_df["business_id"] == business_id
        resto_df = self.sentences_df[mask].reset_index(drop=True)
        resto_emb = self.embeddings[self.sentences_df[mask].index]

        if len(resto_df) == 0:
            return pd.DataFrame()

        # Embedding della query (normalizzato per cosine similarity)
        query_emb = self.model.encode([query], normalize_embeddings=True).astype("float32")
        resto_emb_norm = resto_emb / (np.linalg.norm(resto_emb, axis=1, keepdims=True) + 1e-9)

        # Cosine similarity = dot product di vettori normalizzati
        scores = (resto_emb_norm @ query_emb.T).flatten()

        # Top-k
        top_k = min(k, len(scores))
        top_idx = np.argsort(scores)[::-1][:top_k]

        result = resto_df.iloc[top_idx].copy()
        result["similarity"] = scores[top_idx]
        return result

    def list_restaurants(self) -> list[str]:
        """Restituisce la lista dei nomi dei ristoranti disponibili."""
        return list(self.name_to_id.keys())
